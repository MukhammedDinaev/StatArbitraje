"""Cross-Sectional Market-Neutral Statistical Arbitrage Engine & Causal Factor Library.

Implements institutional-grade Dollar- and BTC-Beta-Neutral Long/Short basket portfolios
with:
  - Strictly causal 1h alpha matrices computed ONLY from `binance.futures_klines`,
    `binance.spot_klines`, and `binance.futures_metrics` (zero `funding_rate` signal dependency).
  - Exact 5-minute perpetual-futures execution (`open[(h+1)*12 + entry_lag_5m]`) and exact
    5-minute continuous mark-to-market equity & drawdown (`eq_5m`).
  - Turnover-minimizing hysteresis/buffer band (enter top-K / bottom-K, hold up to K_hold,
    plus `min_trade_delta` no-trade zone) so unchanged positions pay 0 bps fees.
  - Exact `fee_side_bps` on every dollar traded (`6 bps/side` = `24 bps` per full Long+Short
    pair round-trip; `9-10 bps/side` = `36-40 bps` stress).
  - Exact hourly historical `binance.funding_rate` audit (with calibrated causal basis proxy
    fallback strictly outside `funding_rate` coverage).
  - Strict delisting guard (`50 bps` penalty on last valid 5m bar, zero survivorship bias).
  - Both portfolio-level daily/monthly metrics AND round-trip position-level trade ledger.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd
from numba import njit

from statarb.data_loader import Panel1H, Panel5M
from statarb.microstructure import MicroFeatures1H, _rolling_mean_std_2d, _rolling_sum_2d
from statarb.simulator import _build_funding_lookup
from statarb.validation import evaluate_backtest, newey_west_sharpe, profit_factor


@dataclass
class XSPortfolioConfig:
    tier: str = "B"                    # "A" ($25M+) or "B" ($10M+)
    k_side: int = 8                    # target number of coins per side (Long K / Short K)
    buffer_mult: float = 1.75          # hysteresis hold rank = int(round(k_side * buffer_mult))
    rebalance_h: int = 24              # rebalance cadence in hours (4, 8, 12, 24, 48, 72)
    weight_mode: str = "inv_vol"       # "equal" | "inv_vol" | "alpha_inv_vol"
    beta_neutral: bool = True          # scale Long/Short legs so ex-ante portfolio BTC beta = 0
    max_beta_ratio: float = 1.45       # cap g_L / g_S ratio in [1/max, max]
    target_gross_leverage: float = 1.0 # total gross notional (e.g. 1.0 = ~0.5L + 0.5S, 2.0 = ~1.0L + 1.0S)
    vol_target_annual: float = 0.0     # >0 (e.g. 0.15 = 15% ann vol): causally scale gross leverage
    max_gross_leverage: float = 2.0    # hard cap on gross leverage when vol_target_annual > 0
    max_coin_weight: float = 0.25      # max fraction of side notional in any single coin
    min_trade_delta: float = 0.015     # skip rebalance on coin if |target - current| < thr (in equity frac)
    vol_window_h: int = 168            # 7d realized vol window for inv_vol weighting
    beta_window_h: int = 504           # 21d causal BTC beta window
    exclude_btc_as_leg: bool = True
    # Optional portfolio-level causal funding/squeeze shield (strictly from basis_last / funding_proxy_8h)
    max_short_adverse_basis_bps: float = 0.0   # >0 (e.g. 40): do not enter new SHORT if basis_last < -thr bps
    max_long_adverse_basis_bps: float = 0.0    # >0: do not enter new LONG if basis_last > +thr bps
    # Execution & Costs
    fee_side_bps: float = 6.0          # 6 bps/side -> 24 bps full L+S round-trip; 9/10 bps -> 36/40 bps stress
    delist_penalty_bps: float = 50.0
    entry_lag_5m: int = 0              # 0 = next 5m open; 1 = +5m delay stress
    use_exact_funding: bool = True
    # Optional funding_rate cutoff (default covers 2023-01-01 .. 2026-09-30 UTC)
    funding_start_ms: int = 1_672_531_200_000  # 2023-01-01 00:00 UTC
    funding_end_ms: int = 1_790_812_800_000    # 2026-10-01 00:00 UTC


def compute_causal_btc_betas_1h(
    panel_1h: Panel1H,
    micro: MicroFeatures1H,
    beta_window_h: int = 504,
) -> np.ndarray:
    """Strictly causal rolling BTC beta for every coin at every hour `h` using ONLY `[h-W+1, h]`."""
    r1 = micro.ret_1h.astype(np.float64)
    n_h, n_sym = r1.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    rb = np.nan_to_num(r1[:, btc_idx], nan=0.0)
    ok_b = np.isfinite(r1[:, btc_idx]).astype(np.float64)

    # Vectorized cumulative sums for Cov(r_i, r_b) / Var(r_b)
    ok_i = np.isfinite(r1) & (ok_b[:, None] > 0.5)
    ri_0 = np.where(ok_i, r1, 0.0)
    rb_m = np.where(ok_i, rb[:, None], 0.0)

    cs_cnt = np.vstack([np.zeros((1, n_sym)), np.cumsum(ok_i.astype(np.float64), axis=0)])
    cs_x = np.vstack([np.zeros((1, n_sym)), np.cumsum(rb_m, axis=0)])
    cs_y = np.vstack([np.zeros((1, n_sym)), np.cumsum(ri_0, axis=0)])
    cs_xx = np.vstack([np.zeros((1, n_sym)), np.cumsum(rb_m * rb_m, axis=0)])
    cs_xy = np.vstack([np.zeros((1, n_sym)), np.cumsum(rb_m * ri_0, axis=0)])

    idx = np.arange(n_h)
    lo = np.maximum(0, idx - beta_window_h + 1)
    cnt = cs_cnt[idx + 1] - cs_cnt[lo]
    sx = cs_x[idx + 1] - cs_x[lo]
    sy = cs_y[idx + 1] - cs_y[lo]
    sxx = cs_xx[idx + 1] - cs_xx[lo]
    sxy = cs_xy[idx + 1] - cs_xy[lo]

    with np.errstate(divide="ignore", invalid="ignore"):
        mx = sx / cnt
        my = sy / cnt
        var_x = sxx / cnt - mx * mx
        cov_xy = sxy / cnt - mx * my
        beta = np.where((cnt >= beta_window_h // 2) & (var_x > 1e-10), cov_xy / var_x, 1.0)
    return np.clip(beta, 0.20, 3.00).astype(np.float32)


def _cs_rank_z(mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Strictly cross-sectional (row-by-row at single hour `h`) rank-normalized z-score in [-1, +1]."""
    n_h, n_sym = mat.shape
    out = np.full((n_h, n_sym), np.nan, dtype=np.float32)
    for h in range(n_h):
        ok = mask[h] & np.isfinite(mat[h])
        cnt = int(ok.sum())
        if cnt < 10:
            continue
        vals = mat[h, ok]
        order = np.argsort(vals)
        ranks = np.empty(cnt, dtype=np.float64)
        ranks[order] = np.linspace(-1.0, 1.0, cnt)
        out[h, ok] = ranks.astype(np.float32)
    return out


def compute_xs_factor_library(
    panel_1h: Panel1H,
    micro: MicroFeatures1H,
    betas_btc: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute comprehensive library of strictly causal 1h cross-sectional alpha factors [T_1h, N_sym].

    Every factor at row `h` depends STRICTLY on observations `<= h` from our 3 sanctioned tables
    (`futures_klines`, `spot_klines`, `futures_metrics`). Positive values indicate LONG preference.
    """
    n_h, n_sym = panel_1h.close.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    log_c = micro.log_close.astype(np.float64)
    r1 = micro.ret_1h.astype(np.float64)
    if betas_btc is None:
        betas_btc = compute_causal_btc_betas_1h(panel_1h, micro, 504)
    bb = betas_btc.astype(np.float64)

    # Strictly causal 1h BTC-residualized return series: resid_1h[h, j] = r1[h, j] - beta[h-1, j]*r1[h, btc]
    bb_lag = np.vstack([np.ones((1, n_sym)), bb[:-1]])
    rb1 = np.nan_to_num(r1[:, btc_idx], nan=0.0)[:, None]
    resid_1h = r1 - bb_lag * rb1
    cs_res = np.vstack([np.zeros((1, n_sym)), np.cumsum(np.nan_to_num(resid_1h, nan=0.0), axis=0)])

    def _ret_L(L: int, skip: int = 0) -> np.ndarray:
        out = np.full((n_h, n_sym), np.nan, dtype=np.float64)
        if L + skip < n_h:
            end_i = n_h - skip
            out[L + skip:] = log_c[L:end_i] - log_c[:end_i - L]
        return out

    def _resid_L(L: int, skip: int = 0) -> np.ndarray:
        out = np.full((n_h, n_sym), np.nan, dtype=np.float64)
        idx = np.arange(L + skip, n_h)
        out[idx] = cs_res[idx + 1 - skip] - cs_res[idx + 1 - skip - L]
        return out

    # Rolling 1h volatility over 7d (168h) & 14d (336h)
    _, std_168 = _rolling_mean_std_2d(micro.ret_1h, 168, 72)
    _, std_336 = _rolling_mean_std_2d(micro.ret_1h, 336, 120)
    _, rstd_168 = _rolling_mean_std_2d(resid_1h.astype(np.float32), 168, 72)
    _, rstd_336 = _rolling_mean_std_2d(resid_1h.astype(np.float32), 336, 120)
    s168 = np.maximum(std_168.astype(np.float64), 1e-4)
    s336 = np.maximum(std_336.astype(np.float64), 1e-4)
    rs168 = np.maximum(rstd_168.astype(np.float64), 1e-4)
    rs336 = np.maximum(rstd_336.astype(np.float64), 1e-4)

    factors: dict[str, np.ndarray] = {}

    # 1. Cross-Sectional Raw & BTC-Residualized Momentum (3d, 7d, 14d, 21d, 30d) + skip-24h
    for days in (3, 7, 14, 21, 30):
        L = days * 24
        factors[f"mom_raw_{days}d"] = _ret_L(L).astype(np.float32)
        factors[f"mom_res_{days}d"] = _resid_L(L).astype(np.float32)
        factors[f"mom_ir_{days}d"] = (_resid_L(L) / (rs336 * math.sqrt(L))).astype(np.float32)
        if days >= 7:
            factors[f"mom_res_{days}d_sk1d"] = _resid_L(L - 24, skip=24).astype(np.float32)
            factors[f"mom_ir_{days}d_sk1d"] = (_resid_L(L - 24, skip=24) / (rs336 * math.sqrt(L - 24))).astype(np.float32)

    # Trend consistency (% positive 1h residual bars over 7d & 14d)
    pos_res = (resid_1h > 0).astype(np.float32)
    pos_res = np.where(np.isfinite(resid_1h), pos_res, np.nan).astype(np.float32)
    factors["trend_cons_7d"] = (_rolling_sum_2d(pos_res, 168) / 168.0).astype(np.float32)
    factors["trend_cons_14d"] = (_rolling_sum_2d(pos_res, 336) / 336.0).astype(np.float32)

    # 2. Short-Horizon Residual Reversal (negative return = Long oversold, Short overbought)
    for L in (4, 12, 24, 48, 72):
        factors[f"rev_res_{L}h"] = (-_resid_L(L) / (rs168 * math.sqrt(L))).astype(np.float32)
        factors[f"rev_raw_{L}h"] = (-_ret_L(L) / (s168 * math.sqrt(L))).astype(np.float32)

    # 3. Spot vs Perp Orderflow Leadership (4h, 24h, 72h, 168h)
    perp_delta = (2.0 * panel_1h.tb_qv.astype(np.float64) - panel_1h.qv.astype(np.float64)).astype(np.float32)
    spot_delta = (2.0 * panel_1h.spot_tb_qv.astype(np.float64) - panel_1h.spot_qv.astype(np.float64)).astype(np.float32)
    for L in (4, 24, 72, 168):
        pdL = _rolling_sum_2d(perp_delta, L)
        pqL = _rolling_sum_2d(panel_1h.qv, L)
        sdL = _rolling_sum_2d(spot_delta, L)
        sqL = _rolling_sum_2d(panel_1h.spot_qv, L)
        with np.errstate(divide="ignore", invalid="ignore"):
            p_imb = np.where(pqL > 1e3, pdL / pqL, np.nan)
            s_imb = np.where(sqL > 1e3, sdL / sqL, np.nan)
            s_shr = np.where((pqL + sqL) > 1e3, sqL / (pqL + sqL), np.nan)
        factors[f"spot_imb_{L}h"] = s_imb.astype(np.float32)
        factors[f"perp_imb_{L}h"] = p_imb.astype(np.float32)
        factors[f"spot_minus_perp_{L}h"] = (s_imb - p_imb).astype(np.float32)
        factors[f"spot_share_{L}h"] = s_shr.astype(np.float32)

    # 4. Smart Money vs Retail Positioning (futures_metrics)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ls_top = np.where(panel_1h.ls_top_pos > 0, np.log(panel_1h.ls_top_pos.astype(np.float64)), np.nan)
        log_ls_ret = np.where(panel_1h.ls_global_cnt > 0, np.log(panel_1h.ls_global_cnt.astype(np.float64)), np.nan)
        log_ls_tak = np.where(panel_1h.ls_taker > 0, np.log(panel_1h.ls_taker.astype(np.float64)), np.nan)
    factors["ls_top_level"] = log_ls_top.astype(np.float32)
    factors["ls_retail_contrarian"] = (-log_ls_ret).astype(np.float32)
    factors["ls_whale_minus_retail_lvl"] = (log_ls_top - log_ls_ret).astype(np.float32)
    factors["ls_whale_minus_retail_z"] = micro.whale_minus_retail_z.astype(np.float32)
    factors["ls_top_z_7d"] = micro.ls_top_z_168h.astype(np.float32)
    factors["ls_retail_z_contrarian"] = (-micro.ls_retail_z_168h).astype(np.float32)
    # 72h & 168h changes in whale & retail L/S
    for L in (24, 72, 168):
        dt = np.full((n_h, n_sym), np.nan, dtype=np.float32)
        dr = np.full((n_h, n_sym), np.nan, dtype=np.float32)
        dt[L:] = (log_ls_top[L:] - log_ls_top[:-L]).astype(np.float32)
        dr[L:] = (log_ls_ret[L:] - log_ls_ret[:-L]).astype(np.float32)
        factors[f"ls_top_chg_{L}h"] = dt
        factors[f"ls_ret_chg_contra_{L}h"] = -dr
        factors[f"ls_taker_mean_{L}h"] = (_rolling_sum_2d(log_ls_tak.astype(np.float32), L) / L).astype(np.float32)

    # 5. Open Interest Dynamics & OI-to-Volume Crowding
    with np.errstate(divide="ignore", invalid="ignore"):
        log_oi = np.where(panel_1h.oi_contracts > 0, np.log(panel_1h.oi_contracts.astype(np.float64)), np.nan)
    for L in (24, 72, 168):
        doi = np.full((n_h, n_sym), np.nan, dtype=np.float32)
        doi[L:] = (log_oi[L:] - log_oi[:-L]).astype(np.float32)
        factors[f"oi_chg_{L}h"] = doi
        factors[f"oi_chg_neg_{L}h"] = -doi
    q24 = _rolling_sum_2d(panel_1h.qv, 24)
    with np.errstate(divide="ignore", invalid="ignore"):
        oi_to_vol = np.where(q24 > 1e4, np.log(np.maximum(panel_1h.oi_value.astype(np.float64), 1.0) / q24), np.nan)
    factors["oi_to_vol_low"] = (-oi_to_vol).astype(np.float32)

    # 6. Basis / Funding Carry Term-Structure (strictly causal from futures+spot klines)
    for L in (8, 24, 72, 168):
        bmL = (_rolling_sum_2d(panel_1h.basis_mean, L) / L).astype(np.float32)
        factors[f"basis_carry_long_backw_{L}h"] = (-bmL).astype(np.float32)  # Long low/neg basis (collect funding!)
        factors[f"basis_mom_high_{L}h"] = bmL.astype(np.float32)             # Long high basis (demand pressure)
    factors["basis_z_neg"] = (-micro.basis_z_168h).astype(np.float32)

    # 7. Volatility, Low-Idio-Vol, MAX-Effect & Skewness
    factors["low_vol_14d"] = (-np.log(s336)).astype(np.float32)
    factors["low_idio_vol_14d"] = (-np.log(rs336)).astype(np.float32)
    factors["low_vol_shock"] = (-micro.vol_shock_ratio).astype(np.float32)

    # Rolling 7d MAX 1h return (negative = short lottery/spike altcoins, Long steady coins!)
    r1_clean = np.nan_to_num(r1, nan=-1.0)
    max_7d = pd.DataFrame(r1_clean).rolling(168, min_periods=72).max().to_numpy(dtype=np.float32)
    factors["low_max_1h_7d"] = (-max_7d).astype(np.float32)

    # Rolling 14d return skewness (negative = short positively skewed lottery coins!)
    skew_14d = pd.DataFrame(r1).rolling(336, min_periods=120).skew().to_numpy(dtype=np.float32)
    factors["neg_skew_14d"] = (-skew_14d).astype(np.float32)

    # 8. Volume & Liquidity Trend (rising relative dollar volume)
    q168 = _rolling_sum_2d(panel_1h.qv, 168)
    q336 = _rolling_sum_2d(panel_1h.qv, 336)
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_trend = np.where((q336 - q168) > 1e4, np.log(np.maximum(q168, 1.0) / np.maximum(q336 - q168, 1.0)), np.nan)
    factors["vol_trend_7d"] = vol_trend.astype(np.float32)
    factors["high_liq_30d"] = np.log(np.maximum(panel_1h.rolling_30d_daily_qv.astype(np.float64), 1.0)).astype(np.float32)

    # 9. BTC Lead-Lag / Slow-Diffusion (Long high-beta coins lagging recent BTC move)
    for L in (2, 4, 12):
        rL_btc = np.full(n_h, np.nan, dtype=np.float64)
        rL_btc[L:] = log_c[L:, btc_idx] - log_c[:-L, btc_idx]
        rL_coin = _ret_L(L)
        factors[f"btc_leadlag_{L}h"] = ((bb * rL_btc[:, None] - rL_coin) / (s168 * math.sqrt(L))).astype(np.float32)

    return factors


def run_xs_portfolio_sim(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    micro: MicroFeatures1H,
    alpha_1h: np.ndarray,
    cfg: XSPortfolioConfig,
    *,
    betas_btc: np.ndarray | None = None,
    eval_start_h: int | None = None,
    eval_end_h: int | None = None,
    funding_df: Any | None = None,
    funding_mat: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run strictly causal 5-minute executed Cross-Sectional Market-Neutral Stat-Arb simulation.

    Returns dict with:
      - `ts_5m`, `eq_5m`: exact 5-minute MTM equity curve (additive from 1.0)
      - `trades_df`: round-trip position ledger (each coin entry -> full exit/flip)
      - `metrics`: standardized full metrics (PF on daily & trade level, wo2, H1/H2, 5m DD, BTCr, SR_NW, monthly)
      - `pnl_decomp`: exact breakdown (`gross_pct`, `fee_pct`, `funding_pct`, `net_pct`, `avg_daily_turnover`)
    """
    n_1h, n_sym = panel_1h.close.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]

    start_h = panel_1h.dev_start_idx if eval_start_h is None else eval_start_h
    end_h = n_1h - 1 if eval_end_h is None else min(eval_end_h, n_1h - 1)
    assert start_h >= cfg.beta_window_h, f"start_h={start_h} < beta_window_h={cfg.beta_window_h}"

    tier_mask = panel_1h.in_tier_a if cfg.tier.upper() == "A" else panel_1h.in_tier_b
    if betas_btc is None:
        betas_btc = compute_causal_btc_betas_1h(panel_1h, micro, cfg.beta_window_h)

    # Strictly causal 1h volatility for inverse-vol weighting
    _, vol_1h = _rolling_mean_std_2d(micro.ret_1h, cfg.vol_window_h, max(24, cfg.vol_window_h // 2))

    if cfg.use_exact_funding and funding_mat is None and funding_df is not None:
        funding_mat = _build_funding_lookup(funding_df, panel_1h.symbols, panel_1h.ts_ms)

    start_t5 = start_h * 12
    end_t5 = min(len(panel_5m.ts_ms), (end_h + 1) * 12)
    eq_5m = np.full(end_t5 - start_t5, 1.0, dtype=np.float64)

    equity = 1.0
    qty = np.zeros(n_sym, dtype=np.float64)
    last_mark = np.zeros(n_sym, dtype=np.float64)

    # Track per-coin open leg stats for exact round-trip trade ledger
    leg_side = np.zeros(n_sym, dtype=np.int8)
    leg_entry_t5 = np.zeros(n_sym, dtype=np.int64)
    leg_gross_acc = np.zeros(n_sym, dtype=np.float64)
    leg_fee_acc = np.zeros(n_sym, dtype=np.float64)
    leg_fund_acc = np.zeros(n_sym, dtype=np.float64)
    leg_max_notional = np.zeros(n_sym, dtype=np.float64)
    trades: list[dict[str, Any]] = []

    total_gross_eq = 0.0
    total_fee_eq = 0.0
    total_fund_eq = 0.0
    total_turnover = 0.0
    n_delists = 0

    # Trailing realized daily equity PnL buffer for optional causal vol-targeting
    recent_eq_24h: list[float] = [1.0]
    fee_rate = cfg.fee_side_bps * 1e-4
    delist_pen = cfg.delist_penalty_bps * 1e-4
    k_hold = max(cfg.k_side, int(round(cfg.k_side * cfg.buffer_mult)))

    # Track scheduled rebalance if entry_lag_5m > 0
    pending_target_w: np.ndarray | None = None
    pending_exec_t5: int = -1

    def _mark_to_prices(price_row: np.ndarray) -> None:
        nonlocal equity, total_gross_eq
        open_idx = np.flatnonzero(qty != 0.0)
        if len(open_idx) == 0:
            return
        p = price_row[open_idx].astype(np.float64)
        valid = np.isfinite(p) & (p > 0.0)
        if not np.any(valid):
            return
        vi = open_idx[valid]
        pv = p[valid]
        dp = qty[vi] * (pv - last_mark[vi])
        pnl_sum = float(dp.sum())
        equity += pnl_sum
        total_gross_eq += pnl_sum
        leg_gross_acc[vi] += dp
        last_mark[vi] = pv

    def _finalize_leg(j: int, exit_t5: int, reason: str) -> None:
        denom = max(leg_max_notional[j], 1e-9)
        net_j = leg_gross_acc[j] - leg_fee_acc[j] + leg_fund_acc[j]
        trades.append({
            "symbol": panel_1h.symbols[j],
            "side": int(leg_side[j]),
            "entry_ts_ms": int(panel_5m.ts_ms[leg_entry_t5[j]]),
            "exit_ts_ms": int(panel_5m.ts_ms[exit_t5]),
            "hold_h": (exit_t5 - leg_entry_t5[j]) / 12.0,
            "notional": round(float(denom), 5),
            "gross_bps": round(float(leg_gross_acc[j] / denom) * 1e4, 2),
            "cost_bps": round(float(leg_fee_acc[j] / denom) * 1e4, 2),
            "funding_bps": round(float(leg_fund_acc[j] / denom) * 1e4, 2),
            "net_bps": round(float(net_j / denom) * 1e4, 2),
            "pnl_eq_pct": float(net_j * 100.0),
            "exit_reason": reason,
        })
        leg_side[j] = 0
        leg_entry_t5[j] = 0
        leg_gross_acc[j] = 0.0
        leg_fee_acc[j] = 0.0
        leg_fund_acc[j] = 0.0
        leg_max_notional[j] = 0.0

    def _execute_rebalance(trade_t5: int, target_w: np.ndarray) -> None:
        nonlocal equity, total_fee_eq, total_turnover
        open_row = panel_5m.open[trade_t5]
        _mark_to_prices(open_row)

        cur_val = qty * last_mark
        for j in range(n_sym):
            tw = float(target_w[j])
            cv = float(cur_val[j])
            if tw == 0.0 and cv == 0.0:
                continue
            p = float(open_row[j])
            if not (math.isfinite(p) and p > 0.0):
                # Cannot trade on missing bar; hold existing position
                continue

            dv = tw - cv
            # No-trade hysteresis zone (never blocks full exits or direction flips!)
            if tw != 0.0 and cv != 0.0 and (tw * cv > 0.0) and abs(dv) < cfg.min_trade_delta:
                continue

            # Handle leg transitions for exact round-trip trade ledger
            new_side = 1 if tw > 0.0 else (-1 if tw < 0.0 else 0)
            old_side = int(leg_side[j])

            if old_side != 0 and new_side != old_side:
                # Close existing leg completely first
                close_fee = abs(cv) * fee_rate
                equity -= close_fee
                total_fee_eq += close_fee
                total_turnover += abs(cv)
                leg_fee_acc[j] += close_fee
                qty[j] = 0.0
                _finalize_leg(j, trade_t5, "rebalance_exit" if new_side == 0 else "rebalance_flip")
                if new_side != 0:
                    open_fee = abs(tw) * fee_rate
                    equity -= open_fee
                    total_fee_eq += open_fee
                    total_turnover += abs(tw)
                    qty[j] = tw / p
                    last_mark[j] = p
                    leg_side[j] = new_side
                    leg_entry_t5[j] = trade_t5
                    leg_fee_acc[j] = open_fee
                    leg_max_notional[j] = abs(tw)
            elif old_side == 0 and new_side != 0:
                open_fee = abs(tw) * fee_rate
                equity -= open_fee
                total_fee_eq += open_fee
                total_turnover += abs(tw)
                qty[j] = tw / p
                last_mark[j] = p
                leg_side[j] = new_side
                leg_entry_t5[j] = trade_t5
                leg_fee_acc[j] = open_fee
                leg_max_notional[j] = abs(tw)
            else:
                # Resize same-direction open leg
                tr_fee = abs(dv) * fee_rate
                equity -= tr_fee
                total_fee_eq += tr_fee
                total_turnover += abs(dv)
                qty[j] += dv / p
                last_mark[j] = p
                leg_fee_acc[j] += tr_fee
                leg_max_notional[j] = max(leg_max_notional[j], abs(tw))

    for h in range(start_h, end_h + 1):
        # --- Step A: Exact 5m MTM & delisting loop for hour `h`: t5 in [h*12, h*12 + 11] ---
        for sub in range(12):
            t5 = h * 12 + sub
            if t5 >= end_t5:
                break

            # Execute scheduled lagged rebalance at open[t5] if entry_lag_5m > 0
            if pending_target_w is not None and t5 == pending_exec_t5:
                _execute_rebalance(t5, pending_target_w)
                pending_target_w = None
                pending_exec_t5 = -1

            close_row = panel_5m.close[t5]
            _mark_to_prices(close_row)

            # Strict causal delisting guard: force-close any coin hitting its last valid 5m bar before end
            open_idx = np.flatnonzero(qty != 0.0)
            for j in open_idx:
                lv = int(panel_5m.last_valid_5m[j])
                if lv < end_t5 - 1 and t5 >= lv:
                    notional = abs(qty[j] * last_mark[j])
                    pen_fee = notional * (fee_rate + delist_pen)
                    equity -= pen_fee
                    total_fee_eq += pen_fee
                    total_turnover += notional
                    leg_fee_acc[j] += pen_fee
                    qty[j] = 0.0
                    n_delists += 1
                    _finalize_leg(j, t5, "delist")

            eq_5m[t5 - start_t5] = equity

        # --- Step B: Hour `h` closed; boundary exec_t5 = (h + 1) * 12 ---
        exec_t5 = (h + 1) * 12
        trade_t5 = exec_t5 + cfg.entry_lag_5m
        if exec_t5 >= end_t5:
            break

        # Mark to boundary open[exec_t5] & apply exact hourly funding
        if cfg.use_exact_funding and np.any(qty != 0.0):
            open_b = panel_5m.open[exec_t5]
            _mark_to_prices(open_b)
            ts_next = int(panel_1h.ts_ms[h + 1]) if (h + 1) < n_1h else int(panel_1h.ts_ms[h] + 3_600_000)
            open_idx = np.flatnonzero(qty != 0.0)
            if funding_mat is not None and cfg.funding_start_ms <= ts_next < cfg.funding_end_ms and (h + 1) < n_1h:
                rates = funding_mat[h + 1, open_idx].astype(np.float64)
                f_vec = -qty[open_idx] * last_mark[open_idx] * rates
                f_sum = float(f_vec.sum())
                equity += f_sum
                total_fund_eq += f_sum
                leg_fund_acc[open_idx] += f_vec
            else:
                hour_utc = (ts_next // 3_600_000) % 24
                if hour_utc in (0, 8, 16):
                    rates = micro.funding_proxy_8h[h, open_idx].astype(np.float64)
                    rates = np.where(np.isfinite(rates), rates, 0.0001)
                    f_vec = -qty[open_idx] * last_mark[open_idx] * rates
                    f_sum = float(f_vec.sum())
                    equity += f_sum
                    total_fund_eq += f_sum
                    leg_fund_acc[open_idx] += f_vec

        # Record 24h equity snapshot for causal vol-targeting
        if (h - start_h) % 24 == 0:
            recent_eq_24h.append(equity)

        # Rebalance decision strictly using data <= `h`
        if (h - start_h) % cfg.rebalance_h != 0 or trade_t5 >= end_t5:
            continue

        a_row = alpha_1h[h]
        v_row = vol_1h[h]
        b_row = betas_btc[h]
        bas_row = panel_1h.basis_last[h] * 1e4  # in bps
        # Eligibility strictly causal at `h` (do NOT peek at open[trade_t5] for selection; check close[h] > 0!)
        elig_mask = tier_mask[h] & np.isfinite(a_row) & np.isfinite(v_row) & (v_row > 1e-5) & np.isfinite(panel_1h.close[h]) & (panel_1h.close[h] > 0)
        if cfg.exclude_btc_as_leg:
            elig_mask = elig_mask.copy()
            elig_mask[btc_idx] = False

        elig_idx = np.flatnonzero(elig_mask)
        if len(elig_idx) < max(6, 2 * cfg.k_side):
            continue

        # Sort eligible coins by alpha descending
        order = elig_idx[np.argsort(a_row[elig_idx])[::-1]]
        top_hold_set = set(int(x) for x in order[:k_hold])
        bot_hold_set = set(int(x) for x in order[-k_hold:])

        # Hysteresis selection for Longs & Shorts
        cur_longs = [int(j) for j in np.flatnonzero(qty > 0.0) if int(j) in top_hold_set]
        cur_shorts = [int(j) for j in np.flatnonzero(qty < 0.0) if int(j) in bot_hold_set]

        longs = list(cur_longs[:cfg.k_side])
        long_set = set(longs)
        for j in order:
            if len(longs) >= cfg.k_side:
                break
            ji = int(j)
            if ji in long_set or ji in bot_hold_set:
                continue
            if cfg.max_long_adverse_basis_bps > 0 and math.isfinite(bas_row[ji]) and bas_row[ji] > cfg.max_long_adverse_basis_bps:
                continue
            longs.append(ji)
            long_set.add(ji)

        shorts = list(cur_shorts[:cfg.k_side])
        short_set = set(shorts)
        for j in order[::-1]:
            if len(shorts) >= cfg.k_side:
                break
            ji = int(j)
            if ji in short_set or ji in long_set:
                continue
            if cfg.max_short_adverse_basis_bps > 0 and math.isfinite(bas_row[ji]) and bas_row[ji] < -cfg.max_short_adverse_basis_bps:
                continue
            shorts.append(ji)
            short_set.add(ji)

        if not longs or not shorts:
            continue

        def _side_weights(idxs: list[int], sign: float) -> np.ndarray:
            arr_i = np.array(idxs, dtype=np.int64)
            if cfg.weight_mode == "equal":
                w = np.ones(len(arr_i), dtype=np.float64)
            elif cfg.weight_mode == "inv_vol":
                w = 1.0 / np.maximum(v_row[arr_i].astype(np.float64), 1e-4)
            else:  # alpha_inv_vol
                a_mag = np.maximum(0.1, sign * a_row[arr_i].astype(np.float64))
                w = a_mag / np.maximum(v_row[arr_i].astype(np.float64), 1e-4)
            w = w / max(w.sum(), 1e-12)
            # Iterative cap at max_coin_weight
            for _ in range(3):
                w = np.minimum(w, cfg.max_coin_weight)
                w = w / max(w.sum(), 1e-12)
            return w

        wL = _side_weights(longs, +1.0)
        wS = _side_weights(shorts, -1.0)

        # Causal gross leverage (fixed or vol-targeted)
        gross_lev = cfg.target_gross_leverage
        if cfg.vol_target_annual > 0 and len(recent_eq_24h) >= 16:
            d_rets = np.diff(recent_eq_24h[-31:])
            r_vol = float(np.std(d_rets, ddof=1)) * math.sqrt(365.0)
            if r_vol > 1e-4:
                scale = cfg.vol_target_annual / r_vol
                gross_lev = float(np.clip(cfg.target_gross_leverage * scale, 0.25, cfg.max_gross_leverage))

        # Dollar-neutral vs BTC-Beta-neutral leg split
        if cfg.beta_neutral:
            bL = float(np.dot(wL, b_row[longs]))
            bS = float(np.dot(wS, b_row[shorts]))
            ratio = float(np.clip(bS / max(bL, 0.15), 1.0 / cfg.max_beta_ratio, cfg.max_beta_ratio))
            gS = gross_lev / (1.0 + ratio)
            gL = gross_lev - gS
        else:
            gL = 0.5 * gross_lev
            gS = 0.5 * gross_lev

        target_w = np.zeros(n_sym, dtype=np.float64)
        for ji, wi in zip(longs, wL):
            target_w[ji] = +gL * wi
        for ji, wi in zip(shorts, wS):
            target_w[ji] = -gS * wi

        if cfg.entry_lag_5m == 0:
            _execute_rebalance(exec_t5, target_w)
        else:
            pending_target_w = target_w
            pending_exec_t5 = trade_t5

    # Close any positions still open at end of evaluation window at last_close
    last_t5 = end_t5 - 1
    last_close = panel_5m.close[last_t5]
    _mark_to_prices(last_close)
    for j in np.flatnonzero(qty != 0.0):
        notional = abs(qty[j] * last_mark[j])
        exit_fee = notional * fee_rate
        equity -= exit_fee
        total_fee_eq += exit_fee
        total_turnover += notional
        leg_fee_acc[j] += exit_fee
        qty[j] = 0.0
        _finalize_leg(j, last_t5, "end_of_period")
    eq_5m[-1] = equity

    ts_slice = panel_5m.ts_ms[start_t5:end_t5]
    trades_df = pd.DataFrame(trades)
    days = max(1.0, (int(ts_slice[-1]) - int(ts_slice[0])) / 86_400_000.0)
    btc_5m = panel_5m.close[:, btc_idx]
    eval_start_ms = int(ts_slice[0])
    eval_end_ms = int(ts_slice[-1]) + 300_000
    h2_ms = int(panel_1h.ts_ms[panel_1h.h2_start_idx]) if (start_h <= panel_1h.h2_start_idx < end_h) else None

    # Compute standardized portfolio & daily metrics (independent of trade-chunking!)
    m_base = evaluate_backtest(trades_df, ts_slice, eq_5m, panel_5m.ts_ms, btc_5m, eval_start_ms, eval_end_ms, h2_ms)

    # Also compute exact daily-PnL PF, H1/H2 daily PF, wo2 daily PF, and monthly MTM metrics
    s_eq = pd.Series(eq_5m, index=pd.to_datetime(ts_slice, unit="ms", utc=True))
    d_eq = s_eq.resample("1D").last().dropna()
    d_pnl = d_eq.diff().dropna()
    d_arr = d_pnl.to_numpy(dtype=np.float64)
    daily_pf = profit_factor(d_arr)
    daily_wr = float((d_arr > 0).mean() * 100.0) if len(d_arr) else 0.0

    if h2_ms is not None:
        h2_dt = pd.to_datetime(h2_ms, unit="ms", utc=True)
        d_h1 = d_pnl[d_pnl.index < h2_dt].to_numpy(dtype=np.float64)
        d_h2 = d_pnl[d_pnl.index >= h2_dt].to_numpy(dtype=np.float64)
        daily_pf_h1 = profit_factor(d_h1)
        daily_pf_h2 = profit_factor(d_h2)
        sr_h1 = newey_west_sharpe(d_h1)
        sr_h2 = newey_west_sharpe(d_h2)
    else:
        daily_pf_h1 = daily_pf
        daily_pf_h2 = 0.0
        sr_h1 = m_base["sharpe_nw"]
        sr_h2 = 0.0

    # Monthly MTM equity table (exact even for continuous holdings!)
    m_eq = s_eq.resample("ME").last().dropna()
    s_btc = pd.Series(
        btc_5m[(panel_5m.ts_ms >= eval_start_ms) & (panel_5m.ts_ms < eval_end_ms)].astype(np.float64),
        index=pd.to_datetime(panel_5m.ts_ms[(panel_5m.ts_ms >= eval_start_ms) & (panel_5m.ts_ms < eval_end_ms)], unit="ms", utc=True),
    )
    monthly_mtm = []
    prev_e = float(eq_5m[0])
    month_rets = []
    for m_end_dt, cur_e in m_eq.items():
        m_str = m_end_dt.strftime("%Y-%m")
        m_sub_eq = s_eq[s_eq.index.strftime("%Y-%m") == m_str]
        m_sub_d = d_pnl[d_pnl.index.strftime("%Y-%m") == m_str].to_numpy(dtype=np.float64)
        m_sub_btc = s_btc[s_btc.index.strftime("%Y-%m") == m_str]
        net_m = float((cur_e - prev_e) * 100.0)
        prev_e = float(cur_e)
        rm = np.maximum.accumulate(m_sub_eq.to_numpy())
        dd_m = float(np.min((m_sub_eq.to_numpy() - rm) / np.maximum(rm, 1e-9)) * 100.0) if len(m_sub_eq) else 0.0
        btc_m = float((m_sub_btc.iloc[-1] / m_sub_btc.iloc[0] - 1.0) * 100.0) if len(m_sub_btc) >= 2 else 0.0
        n_tr_m = int((pd.to_datetime(trades_df["exit_ts_ms"], unit="ms", utc=True).dt.strftime("%Y-%m") == m_str).sum()) if len(trades_df) else 0
        monthly_mtm.append({
            "month": m_str,
            "n_legs": n_tr_m,
            "days": len(m_sub_d),
            "daily_wr_pct": round(float((m_sub_d > 0).mean() * 100.0), 1) if len(m_sub_d) else 0.0,
            "daily_pf": round(profit_factor(m_sub_d), 2) if len(m_sub_d) else 0.0,
            "mtm_net_pct": round(net_m, 2),
            "dd_5m_pct": round(dd_m, 2),
            "btc_ret_pct": round(btc_m, 1),
        })
        month_rets.append((m_str, net_m))

    # Daily PF without top 2 best calendar months
    top2_months = {ms for ms, _ in sorted(month_rets, key=lambda x: x[1], reverse=True)[:2]}
    d_wo2 = d_pnl[~d_pnl.index.strftime("%Y-%m").isin(top2_months)].to_numpy(dtype=np.float64)
    daily_pf_wo2 = profit_factor(d_wo2)
    mtm_months_pos = sum(1 for r in monthly_mtm if r["mtm_net_pct"] > 0)

    metrics = {
        **m_base,
        "net_mtm_pct": round(float((eq_5m[-1] - 1.0) * 100.0), 2),
        "daily_wr_pct": round(daily_wr, 1),
        "daily_pf": round(daily_pf, 3),
        "daily_pf_wo2": round(daily_pf_wo2, 3),
        "daily_pf_h1": round(daily_pf_h1, 3),
        "daily_pf_h2": round(daily_pf_h2, 3),
        "sharpe_nw_h1": round(sr_h1, 2),
        "sharpe_nw_h2": round(sr_h2, 2),
        "mtm_months_pos": mtm_months_pos,
        "mtm_months_total": len(monthly_mtm),
        "monthly_mtm": monthly_mtm,
    }
    pnl_decomp = {
        "gross_pct": round(total_gross_eq * 100.0, 2),
        "fee_pct": round(-total_fee_eq * 100.0, 2),
        "funding_pct": round(total_fund_eq * 100.0, 2),
        "net_pct": round((eq_5m[-1] - 1.0) * 100.0, 2),
        "avg_daily_turnover": round(total_turnover / days, 3),
        "n_delists": n_delists,
    }
    return {
        "ts_5m": ts_slice,
        "eq_5m": eq_5m,
        "trades_df": trades_df,
        "metrics": metrics,
        "pnl_decomp": pnl_decomp,
    }
