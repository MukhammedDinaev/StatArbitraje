"""Strictly Causal Delta-Neutral Majors Spot-Perp Cash-and-Carry Simulator (Spec 13, Sleeve 2).

Frozen configuration (`CARRY_MAJORS_V1`, locked strictly on DEV before viewing HIST/FWD):
  - Capital model: 1.0x unlevered Portfolio Margin ($1 equity -> up to $1 Long Spot + $1 Short Perp;
    ZERO USDT margin borrowing required; spot serves as collateral for short perp + CTA overlay).
  - Universe: causal Tier A (`>= $25M/d` perp) with high spot liquidity hysteresis:
      enter if 30d daily spot turnover >= $100M and `|basis_last| <= 1.5%` (excludes broken/delisted spot pairs),
      exit if 30d daily spot turnover < $50M or `|basis_last| > 1.5%`.
  - Signal: strictly causal 168h EMA of implied annualized 8h funding from `basis_mean` ONLY
    (ZERO `funding_rate` dependency in live signals).
  - Low-churn entry/exit hysteresis: enter >= +6%/yr (basis >= -5 bps), exit <= -2%/yr, checked weekly (168h).
    ZERO useless drift re-sizing on already-held delta-neutral positions (`qty_spot == -qty_perp`).
  - Execution: strictly at `h + 1 + entry_lag_h` (no lookahead).
  - Fees: 16 bps per side (10 bps spot + 6 bps perp = 32 bps RT standard taker); VIP 16 bps RT; stress 40 bps RT + 1h lag.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from statarb.cta_engine import _ema_2d
from statarb.data_loader import Panel1H
from statarb.validation import newey_west_sharpe, profit_factor


@dataclass(frozen=True)
class CarryConfig:
    tier: str = "A"                    # "A" (>= $25M/d perp)
    min_spot_qv_in: float = 100e6      # causal 30d daily spot turnover for entry
    min_spot_qv_out: float = 50e6      # liquidity hysteresis exit threshold
    max_abs_basis: float = 0.015       # sanity guard: exclude broken/delisted spot pairs (|perp/spot - 1| > 1.5%)
    max_coins: int = 10                # max simultaneous carry coins
    max_coin_weight: float = 0.20      # max capital fraction per coin
    max_gross: float = 1.00            # 1.00 = unlevered Portfolio Margin (ZERO USDT borrow cost)
    ema_hours: int = 168               # causal 7d EMA window on implied 8h funding
    entry_ann: float = 0.06            # enter when smoothed implied funding >= +6%/yr
    exit_ann: float = -0.02            # hysteresis exit when <= -2%/yr
    min_basis_entry: float = -0.0005   # avoid entering deep backwardation
    rebalance_h: int = 168             # weekly check (low turnover, ~15-20 trades/yr)
    fee_side_bps: float = 16.0         # 10 bps spot + 6 bps perp = 16 bps per side (32 bps RT!)
    delist_penalty_bps: float = 50.0
    entry_lag_h: int = 0               # 0 = next hour; 1 = +1h lag stress
    compounded: bool = True
    funding_start_ms: int = 1_672_531_200_000  # 2023-01-01 UTC
    funding_end_ms: int = 1_790_812_800_000    # 2026-10-01 UTC


def frozen_carry_majors_config(
    *,
    fee_side_bps: float = 16.0,
    entry_lag_h: int = 0,
    compounded: bool = True,
) -> CarryConfig:
    """Exact frozen `CARRY_MAJORS_V1` configuration (locked on DEV in Phase 11)."""
    return CarryConfig(
        fee_side_bps=fee_side_bps,
        entry_lag_h=entry_lag_h,
        compounded=compounded,
    )


def compute_causal_implied_carry_ann(panel_1h: Panel1H, ema_hours: int) -> np.ndarray:
    """Strictly causal annualized implied funding rate from `basis_mean` ONLY (ZERO `funding_rate`)."""
    b = panel_1h.basis_mean.astype(np.float64)
    b = np.where(np.isfinite(b), np.clip(b, -0.02, 0.02), np.nan)
    f8 = b + np.clip(0.0001 - b, -0.0005, 0.0005)
    f8_ema = _ema_2d(f8, ema_hours)
    return (f8_ema * 3.0 * 365.0).astype(np.float64)


def run_spot_perp_carry_1h_sim(
    panel_1h: Panel1H,
    funding_mat: np.ndarray | None,
    cfg: CarryConfig,
    *,
    eval_start_h: int | None = None,
    eval_end_h: int | None = None,
    log_trades: bool = False,
) -> dict[str, Any]:
    """Run strictly causal 1h MTM Delta-Neutral Spot-Perp Cash-and-Carry simulation."""
    n_1h, n_sym = panel_1h.close.shape
    start_h = panel_1h.dev_start_idx if eval_start_h is None else int(eval_start_h)
    end_h = (n_1h - 1) if eval_end_h is None else min(int(eval_end_h), n_1h - 1)

    carry_ann = compute_causal_implied_carry_ann(panel_1h, cfg.ema_hours)
    tier_mask = panel_1h.in_tier_a if cfg.tier == "A" else panel_1h.in_tier_b

    # Causal rolling 30d daily spot quote volume
    spot_qv = np.nan_to_num(panel_1h.spot_qv.astype(np.float64), nan=0.0)
    cs_sqv = np.cumsum(spot_qv, axis=0)
    w30 = 720
    roll_sqv_d = np.empty_like(spot_qv)
    roll_sqv_d[:w30] = cs_sqv[:w30] / np.maximum(np.arange(1, w30 + 1)[:, None], 1.0) * 24.0
    roll_sqv_d[w30:] = (cs_sqv[w30:] - cs_sqv[:-w30]) / float(w30) * 24.0

    perp_c = panel_1h.close.astype(np.float64)
    spot_c = panel_1h.spot_close.astype(np.float64)
    basis_last = panel_1h.basis_last.astype(np.float64)
    basis_mean = panel_1h.basis_mean.astype(np.float64)

    n_steps = end_h - start_h + 1
    eq_1h = np.full(n_steps, 1.0, dtype=np.float64)
    ts_1h = panel_1h.ts_ms[start_h : end_h + 1]

    equity = 1.0
    qty_spot = np.zeros(n_sym, dtype=np.float64)  # >= 0
    qty_perp = np.zeros(n_sym, dtype=np.float64)  # <= 0 (short perp)
    last_spot = np.zeros(n_sym, dtype=np.float64)
    last_perp = np.zeros(n_sym, dtype=np.float64)
    active = np.zeros(n_sym, dtype=bool)
    miss_streak = np.zeros(n_sym, dtype=np.int32)

    fee_rate = cfg.fee_side_bps * 1e-4
    delist_f = cfg.delist_penalty_bps * 1e-4

    tot_basis_pnl = 0.0
    tot_fund_pnl = 0.0
    tot_fee = 0.0
    tot_turn = 0.0
    n_trades = 0
    n_delists = 0
    gross_hist: list[float] = []
    trade_log: list[dict[str, Any]] = []

    pending_exec_h: int = -1
    pending_active: np.ndarray | None = None

    for h in range(start_h, end_h + 1):
        # 1. Mark existing Spot + Short Perp positions to hour `h` close (captures real basis MTM!)
        oi = np.flatnonzero(qty_spot > 0.0)
        if len(oi) > 0:
            ps = spot_c[h, oi]
            pp = perp_c[h, oi]
            valid = np.isfinite(ps) & (ps > 0.0) & np.isfinite(pp) & (pp > 0.0)
            if np.any(valid):
                vi = oi[valid]
                d_spot = qty_spot[vi] * (ps[valid] - last_spot[vi])
                d_perp = qty_perp[vi] * (pp[valid] - last_perp[vi])
                dp = float((d_spot + d_perp).sum())
                equity += dp
                tot_basis_pnl += dp
                last_spot[vi] = ps[valid]
                last_perp[vi] = pp[valid]
                miss_streak[vi] = 0

                ts_cur = int(panel_1h.ts_ms[h])
                if funding_mat is not None and cfg.funding_start_ms <= ts_cur < cfg.funding_end_ms:
                    fr = funding_mat[h, vi]
                else:
                    b_raw = basis_mean[h - 1, vi] if h > 0 else np.zeros(len(vi))
                    b_raw = np.where(np.isfinite(b_raw), np.clip(b_raw, -0.02, 0.02), 0.0)
                    fr = (b_raw + np.clip(0.0001 - b_raw, -0.0005, 0.0005)) / 8.0
                f_sum = float((-qty_perp[vi] * last_perp[vi] * fr).sum())
                equity += f_sum
                tot_fund_pnl += f_sum

            # Strictly causal halt/delist guard (2 consecutive missing 1h bars -> force exit)
            if np.any(~valid):
                for j in oi[~valid]:
                    miss_streak[j] += 1
                    if miss_streak[j] >= 2:
                        notl = abs(qty_perp[j] * last_perp[j])
                        f = notl * (fee_rate + delist_f)
                        equity -= f
                        tot_fee += f
                        tot_turn += notl
                        qty_spot[j] = 0.0
                        qty_perp[j] = 0.0
                        active[j] = False
                        miss_streak[j] = 0
                        n_delists += 1

        # 2. Execute pending ENTRIES & EXITS scheduled strictly for hour `h` (ZERO drift churn!)
        if pending_active is not None and h == pending_exec_h:
            base_eq = max(equity, 0.1) if cfg.compounded else 1.0
            n_on = int(pending_active.sum())
            w_new = min(cfg.max_gross / max(n_on, 1), cfg.max_coin_weight)
            # First process EXITS to free capital, then ENTRIES
            for j in np.flatnonzero(active & (~pending_active)):
                ps = float(spot_c[h, j])
                pp = float(perp_c[h, j])
                if not (math.isfinite(ps) and ps > 0.0 and math.isfinite(pp) and pp > 0.0):
                    continue
                notl = float(qty_spot[j] * last_spot[j])
                f = notl * fee_rate
                equity -= f
                tot_fee += f
                tot_turn += notl
                n_trades += 1
                if log_trades:
                    trade_log.append({
                        "ts_ms": int(panel_1h.ts_ms[h]), "symbol": panel_1h.symbols[j],
                        "action": "EXIT", "notional": round(notl, 6), "spot": ps, "perp": pp, "fee": round(f, 6),
                    })
                qty_spot[j] = 0.0
                qty_perp[j] = 0.0
                active[j] = False
                miss_streak[j] = 0

            for j in np.flatnonzero((~active) & pending_active):
                ps = float(spot_c[h, j])
                pp = float(perp_c[h, j])
                if not (math.isfinite(ps) and ps > 0.0 and math.isfinite(pp) and pp > 0.0):
                    continue
                cur_g = float((qty_spot * last_spot).sum())
                notl = min(w_new * base_eq, max(0.0, cfg.max_gross * base_eq - cur_g))
                if notl < 0.02 * base_eq:
                    continue
                f = notl * fee_rate
                equity -= f
                tot_fee += f
                tot_turn += notl
                n_trades += 1
                qty_spot[j] = notl / ps
                qty_perp[j] = -notl / pp
                last_spot[j] = ps
                last_perp[j] = pp
                active[j] = True
                miss_streak[j] = 0
                if log_trades:
                    trade_log.append({
                        "ts_ms": int(panel_1h.ts_ms[h]), "symbol": panel_1h.symbols[j],
                        "action": "ENTER", "notional": round(notl, 6), "spot": ps, "perp": pp, "fee": round(f, 6),
                    })
            pending_active = None
            pending_exec_h = -1

        eq_1h[h - start_h] = equity
        gross_hist.append(float((qty_spot * last_spot).sum()) / max(equity if cfg.compounded else 1.0, 0.1))

        # 3. Schedule next check strictly from data available up to hour `h`
        exec_h = h + 1 + cfg.entry_lag_h
        if exec_h > end_h or (h - start_h) % cfg.rebalance_h != 0:
            continue

        ok_price = (
            np.isfinite(spot_c[h]) & (spot_c[h] > 0.0)
            & np.isfinite(perp_c[h]) & (perp_c[h] > 0.0)
            & np.isfinite(basis_last[h]) & (np.abs(basis_last[h]) <= cfg.max_abs_basis)
        )
        next_active = active.copy()
        for j in np.flatnonzero(next_active):
            if (
                (not ok_price[j])
                or (roll_sqv_d[h, j] < cfg.min_spot_qv_out)
                or (not np.isfinite(carry_ann[h, j]))
                or (carry_ann[h, j] <= cfg.exit_ann)
            ):
                next_active[j] = False

        cand_mask = (
            (~next_active)
            & ok_price
            & tier_mask[h]
            & (roll_sqv_d[h] >= cfg.min_spot_qv_in)
            & np.isfinite(carry_ann[h])
            & (carry_ann[h] >= cfg.entry_ann)
            & (basis_last[h] >= cfg.min_basis_entry)
        )
        cands = np.flatnonzero(cand_mask)
        if len(cands) > 0:
            for j in cands[np.argsort(carry_ann[h, cands])[::-1]]:
                if int(next_active.sum()) >= cfg.max_coins:
                    break
                next_active[j] = True

        pending_active = next_active
        pending_exec_h = exec_h

    # Close residual positions at end for exact accounting conservation
    oi = np.flatnonzero(qty_spot > 0.0)
    if len(oi) > 0:
        notl = float((qty_spot[oi] * last_spot[oi]).sum())
        f = notl * fee_rate
        equity -= f
        tot_fee += f
        tot_turn += notl
        eq_1h[-1] = equity

    # Evaluate daily metrics INCLUDING Day 0 relative to 1.0
    s_eq = pd.Series(eq_1h, index=pd.to_datetime(ts_1h, unit="ms", utc=True))
    d_eq = s_eq.resample("1D").last().dropna()
    d_prev = d_eq.shift(1).fillna(1.0)
    d_ret = (d_eq / d_prev - 1.0) if cfg.compounded else (d_eq - d_prev)
    arr = d_ret.to_numpy(dtype=np.float64)
    n_days = max(len(arr), 1)

    rm = np.maximum.accumulate(eq_1h)
    dd_1h = float(np.min(eq_1h / np.maximum(rm, 1e-12) - 1.0) * 100.0) if cfg.compounded else float(np.min(eq_1h - rm) * 100.0)
    net_pct = float((equity - 1.0) * 100.0)
    ann_pct = float((max(equity, 1e-6) ** (365.0 / n_days) - 1.0) * 100.0) if cfg.compounded else (net_pct * 365.0 / n_days)
    calmar = ann_pct / max(abs(dd_1h), 0.1)

    h2_ts = pd.Timestamp(int(panel_1h.ts_ms[panel_1h.h2_start_idx]), unit="ms", tz="UTC")
    d_h1 = d_ret[d_ret.index < h2_ts].to_numpy(dtype=np.float64)
    d_h2 = d_ret[d_ret.index >= h2_ts].to_numpy(dtype=np.float64)

    m_ends = d_eq.resample("ME").last().dropna()
    m_prev = m_ends.shift(1).fillna(1.0)
    m_r = (m_ends / m_prev - 1.0) if cfg.compounded else (m_ends - m_prev)
    m_pos = int((m_r > 0).sum())

    return {
        "eq_1h": eq_1h,
        "ts_1h": ts_1h,
        "daily_ret": d_ret,
        "trade_log": trade_log,
        "metrics": {
            "days": int(n_days),
            "net_pct": round(net_pct, 2),
            "ann_pct": round(ann_pct, 2),
            "basis_pnl_pct": round(tot_basis_pnl * 100.0, 2),
            "fund_pnl_pct": round(tot_fund_pnl * 100.0, 2),
            "fee_pct": round(-tot_fee * 100.0, 2),
            "dPF": round(profit_factor(arr), 3),
            "SR_NW": round(newey_west_sharpe(arr), 2),
            "sH1": round(newey_west_sharpe(d_h1), 2) if len(d_h1) > 10 else 0.0,
            "sH2": round(newey_west_sharpe(d_h2), 2) if len(d_h2) > 10 else 0.0,
            "DD1h": round(dd_1h, 2),
            "calmar": round(calmar, 2),
            "M_pos": f"{m_pos}/{len(m_r)}",
            "avg_gross": round(float(np.mean(gross_hist)), 2),
            "n_trades": int(n_trades),
            "n_delists": int(n_delists),
        },
    }
