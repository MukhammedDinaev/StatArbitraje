"""Honest 5-Minute Passive Limit (Maker / Post-Only) & Adverse Selection Simulator.

Evaluates market-neutral statistical arbitrage strategies under three strictly comparable
execution models on exact 5-minute OHLCV bars (`open, high, low, close`):
  1. `ideal`: Instant fill at `open[exec_t5]` paying `fee_maker_bps` per side (theoretical
     frictionless upper bound BEFORE queue/adverse-selection penalties).
  2. `passive_cancel`: Submits Post-Only limit at `open[exec_t5] * (1 - side * offset_bps*1e-4)`.
     Strict queue-clearance rule: BUY fills ONLY when `low[t5] < p_lim`; SELL fills ONLY when
     `high[t5] > p_lim`. Immediately marks filled position to `close[t5]` (capturing exact 5m
     adverse selection!). Unfilled ENTRIES cancel after `fill_window_bars` (capturing missed
     winners); unfilled EXITS sweep as TAKER (`fee_taker_bps = 6.0`) so risk is never stranded.
  3. `passive_then_taker`: Same strict Post-Only limit for `fill_window_bars` (e.g. 6 bars = 30m),
     then ALL unfilled remainders (entries and exits) sweep as TAKER (`6.0 bps/side`) at close.

Strictly enforces:
  - Causal signals (`<= h`) -> orders submitted at `exec_t5 = (h + 1) * 12`.
  - Exact continuous 5-minute mark-to-market equity & drawdown (`eq_5m`).
  - Exact hourly historical `binance.funding_rate` audit (with calibrated basis fallback outside
    funding coverage, NEVER used in signals).
  - Delisting guard (`50 bps` penalty on `last_valid_5m`, zero survivorship bias).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from statarb.data_loader import Panel1H, Panel5M
from statarb.microstructure import MicroFeatures1H, _rolling_mean_std_2d
from statarb.validation import newey_west_sharpe, profit_factor
from statarb.xs_engine import compute_causal_btc_betas_1h


@dataclass
class MakerExecConfig:
    exec_mode: str = "passive_cancel"  # "ideal" | "passive_cancel" | "passive_then_taker"
    fee_maker_bps: float = 2.0         # Binance Futures VIP0 maker = 2.0 bps/side; VIP4+/rebate = 0.0
    fee_taker_bps: float = 6.0         # Binance Futures taker = 6.0 bps/side (for sweeps/stops)
    offset_bps: float = 2.0            # Passive offset behind open (models ~1-2 bps L1 half-spread)
    fill_window_bars: int = 6          # 6 x 5m = 30 min passive resting window
    min_trade_delta: float = 0.015     # No-trade deadband (fraction of equity)
    delist_penalty_bps: float = 50.0
    use_exact_funding: bool = True
    funding_start_ms: int = 1_672_531_200_000  # 2023-01-01 00:00 UTC
    funding_end_ms: int = 1_790_812_800_000    # 2026-10-01 00:00 UTC


def compute_avellaneda_lee_target_weights(
    panel_1h: Panel1H,
    micro: MicroFeatures1H,
    betas_btc: np.ndarray,
    *,
    tier: str = "B",
    n_pca: int = 3,
    win_h: int = 336,
    rebal_h: int = 4,
    max_hl_h: float = 48.0,
    s_entry: float = 2.0,
    s_exit: float = 0.25,
    s_stop: float = 4.5,
    max_per_side: int = 12,
    target_gross: float = 1.0,
    eval_start_h: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal Avellaneda-Lee (2010) PCA OU s-score -> target dollar weight schedule.

    Returns:
      rebal_mask: bool[n_h] indicating rebalance hours
      target_w_sched: float32[n_h, n_sym] target dollar weights computed strictly from data <= h
    """
    n_h, n_sym = panel_1h.close.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    tier_mask = panel_1h.in_tier_a if tier.upper() == "A" else panel_1h.in_tier_b
    r1 = micro.ret_1h.astype(np.float64)
    start_h = panel_1h.dev_start_idx if eval_start_h is None else eval_start_h

    rebal_mask = np.zeros(n_h, dtype=bool)
    target_w_sched = np.zeros((n_h, n_sym), dtype=np.float32)
    side_state = np.zeros(n_sym, dtype=np.int8)
    b_max = math.exp(-math.log(2.0) / max_hl_h)

    for h in range(start_h, n_h, rebal_h):
        if h < win_h + 2:
            continue
        rebal_mask[h] = True
        act = np.flatnonzero(tier_mask[h])
        act = act[act != btc_idx]
        s_row = np.full(n_sym, np.nan, dtype=np.float64)

        if len(act) >= max(20, n_pca + 10):
            R = r1[h - win_h + 1:h + 1, act]
            ok_col = np.isfinite(R).mean(axis=0) >= 0.96
            act = act[ok_col]
            R = R[:, ok_col]
            if len(act) >= max(20, n_pca + 10):
                R_clean = np.nan_to_num(R, nan=0.0)
                R_clip = np.clip(R_clean, -0.35, 0.35)
                mu_c = R_clip.mean(axis=0)
                sd_c = np.maximum(R_clip.std(axis=0), 1e-5)
                Z = (R_clip - mu_c) / sd_c
                try:
                    U, S, _ = np.linalg.svd(Z, full_matrices=False)
                    K = min(n_pca, U.shape[1])
                    F = U[:, :K] * S[:K]
                    X_reg = np.column_stack([np.ones(win_h), F])
                    coef, _, _, _ = np.linalg.lstsq(X_reg, R_clean, rcond=None)
                    eps = R_clean - X_reg @ coef
                    X_cum = np.cumsum(eps, axis=0)
                    X_lag = X_cum[:-1]
                    X_cur = X_cum[1:]
                    mx = X_lag.mean(axis=0)
                    my = X_cur.mean(axis=0)
                    dx = X_lag - mx
                    dy = X_cur - my
                    var_x = (dx * dx).mean(axis=0)
                    cov_xy = (dx * dy).mean(axis=0)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        b = np.where(var_x > 1e-12, cov_xy / var_x, 1.0)
                    a = my - b * mx
                    eta = X_cur - (a + b * X_lag)
                    var_eta = np.var(eta, axis=0)
                    valid_ou = (b > 0.05) & (b < b_max) & (var_eta > 1e-10)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        m_eq = np.where(valid_ou, a / (1.0 - b), 0.0)
                        sig_eq = np.where(valid_ou, np.sqrt(var_eta / np.maximum(1.0 - b * b, 1e-6)), np.nan)
                        s_val = np.where(valid_ou & (sig_eq > 1e-4), (X_cum[-1] - m_eq) / sig_eq, np.nan)
                    s_row[act] = s_val
                except np.linalg.LinAlgError:
                    pass

        for j in np.flatnonzero(side_state != 0):
            sv = float(s_row[j])
            if not math.isfinite(sv) or not tier_mask[h, j]:
                side_state[j] = 0
            elif side_state[j] == 1 and (sv >= -s_exit or sv <= -s_stop):
                side_state[j] = 0
            elif side_state[j] == -1 and (sv <= s_exit or sv >= s_stop):
                side_state[j] = 0

        elig = tier_mask[h] & np.isfinite(s_row) & (side_state == 0)
        elig = elig.copy()
        elig[btc_idx] = False
        long_cands = np.flatnonzero(elig & (s_row <= -s_entry))
        short_cands = np.flatnonzero(elig & (s_row >= s_entry))

        cur_L = list(np.flatnonzero(side_state == 1))
        cur_S = list(np.flatnonzero(side_state == -1))

        if len(long_cands) and len(cur_L) < max_per_side:
            for j in long_cands[np.argsort(s_row[long_cands])]:
                if len(cur_L) >= max_per_side:
                    break
                side_state[int(j)] = 1
                cur_L.append(int(j))
        if len(short_cands) and len(cur_S) < max_per_side:
            for j in short_cands[np.argsort(s_row[short_cands])[::-1]]:
                if len(cur_S) >= max_per_side:
                    break
                side_state[int(j)] = -1
                cur_S.append(int(j))

        if len(cur_L) >= 2 and len(cur_S) >= 2:
            fill = min(1.0, min(len(cur_L), len(cur_S)) / 6.0)
            g_use = target_gross * fill
            bL = float(np.mean(betas_btc[h, cur_L]))
            bS = float(np.mean(betas_btc[h, cur_S]))
            ratio = float(np.clip(bS / max(bL, 0.2), 0.70, 1.43))
            gS = g_use / (1.0 + ratio)
            gL = g_use - gS
            for j in cur_L:
                target_w_sched[h, j] = np.float32(+gL / len(cur_L))
            for j in cur_S:
                target_w_sched[h, j] = np.float32(-gS / len(cur_S))

    return rebal_mask, target_w_sched


def compute_xs_reversal_target_weights(
    panel_1h: Panel1H,
    micro: MicroFeatures1H,
    betas_btc: np.ndarray,
    *,
    tier: str = "B",
    lookback_h: int = 4,
    rebal_h: int = 4,
    k_side: int = 10,
    buffer_mult: float = 1.5,
    z_gate: float = 0.0,
    vol_scaled: bool = True,
    target_gross: float = 1.0,
    eval_start_h: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal Cross-Sectional Short-Horizon Residual Mean-Reversion target weights.

    Signals computed strictly from causal BTC-beta residuals over `[h - lookback_h + 1 .. h]`.
    """
    n_h, n_sym = panel_1h.close.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    tier_mask = panel_1h.in_tier_a if tier.upper() == "A" else panel_1h.in_tier_b
    start_h = panel_1h.dev_start_idx if eval_start_h is None else eval_start_h

    log_c = np.where(panel_1h.close > 0, np.log(panel_1h.close.astype(np.float64)), np.nan)
    rL = np.full((n_h, n_sym), np.nan, dtype=np.float64)
    rL[lookback_h:] = log_c[lookback_h:] - log_c[:-lookback_h]
    rL_btc = rL[:, btc_idx]
    resid_L = rL - betas_btc.astype(np.float64) * rL_btc[:, None]

    _, vol_1h = _rolling_mean_std_2d(micro.ret_1h, 168, 72)
    vol_s = np.maximum(vol_1h.astype(np.float64), 1e-4)
    if vol_scaled:
        alpha = -resid_L / (vol_s * math.sqrt(lookback_h))
    else:
        alpha = -resid_L

    rebal_mask = np.zeros(n_h, dtype=bool)
    target_w_sched = np.zeros((n_h, n_sym), dtype=np.float32)
    cur_L: set[int] = set()
    cur_S: set[int] = set()
    k_hold = max(k_side, int(round(k_side * buffer_mult)))

    for h in range(start_h, n_h, rebal_h):
        rebal_mask[h] = True
        a_row = alpha[h]
        elig_mask = tier_mask[h] & np.isfinite(a_row) & np.isfinite(vol_1h[h]) & (vol_1h[h] > 1e-5)
        elig_mask = elig_mask.copy()
        elig_mask[btc_idx] = False
        elig = np.flatnonzero(elig_mask)
        if len(elig) < 2 * k_side + 4:
            cur_L.clear()
            cur_S.clear()
            continue

        order_desc = elig[np.argsort(a_row[elig])[::-1]]
        rank_desc = {int(s): idx for idx, s in enumerate(order_desc)}
        order_asc = order_desc[::-1]
        rank_asc = {int(s): idx for idx, s in enumerate(order_asc)}

        # Hysteresis hold + top/bottom entry (optional z_gate for event-gated mean reversion)
        new_L = [s for s in cur_L if s in rank_desc and rank_desc[s] < k_hold and (z_gate <= 0.0 or a_row[s] > 0.0)]
        for s in order_desc:
            if len(new_L) >= k_side:
                break
            si = int(s)
            if si not in new_L and (z_gate <= 0.0 or a_row[si] >= z_gate):
                new_L.append(si)

        new_S = [s for s in cur_S if s in rank_asc and rank_asc[s] < k_hold and s not in new_L and (z_gate <= 0.0 or a_row[s] < 0.0)]
        for s in order_asc:
            if len(new_S) >= k_side:
                break
            si = int(s)
            if si not in new_S and si not in new_L and (z_gate <= 0.0 or a_row[si] <= -z_gate):
                new_S.append(si)

        cur_L = set(new_L)
        cur_S = set(new_S)
        if len(new_L) < 2 or len(new_S) < 2:
            continue

        fill = min(1.0, min(len(new_L), len(new_S)) / max(k_side, 1))
        g_use = target_gross * fill

        inv_vL = 1.0 / np.maximum(vol_1h[h, new_L].astype(np.float64), 1e-4)
        wL = np.minimum(inv_vL / inv_vL.sum(), 0.25)
        wL /= wL.sum()

        inv_vS = 1.0 / np.maximum(vol_1h[h, new_S].astype(np.float64), 1e-4)
        wS = np.minimum(inv_vS / inv_vS.sum(), 0.25)
        wS /= wS.sum()

        bL = float(np.dot(wL, betas_btc[h, new_L]))
        bS = float(np.dot(wS, betas_btc[h, new_S]))
        ratio = float(np.clip(bS / max(bL, 0.2), 0.70, 1.43))
        gS = g_use / (1.0 + ratio)
        gL = g_use - gS

        for idx_i, s in enumerate(new_L):
            target_w_sched[h, s] = np.float32(+gL * wL[idx_i])
        for idx_i, s in enumerate(new_S):
            target_w_sched[h, s] = np.float32(-gS * wS[idx_i])

    return rebal_mask, target_w_sched


def run_maker_5m_sim(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    rebal_mask: np.ndarray,
    target_w_sched: np.ndarray,
    funding_mat: np.ndarray | None,
    cfg: MakerExecConfig,
    *,
    eval_start_h: int | None = None,
    eval_end_h: int | None = None,
) -> dict[str, Any]:
    """Execute target weight schedule on 5m bars under ideal or realistic Post-Only maker model."""
    n_1h, n_sym = panel_1h.close.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    start_h = panel_1h.dev_start_idx if eval_start_h is None else eval_start_h
    end_h = n_1h - 1 if eval_end_h is None else min(eval_end_h, n_1h - 1)

    start_t5 = start_h * 12
    end_t5 = min(len(panel_5m.ts_ms), (end_h + 1) * 12)
    eq_5m = np.full(end_t5 - start_t5, 1.0, dtype=np.float64)

    equity = 1.0
    qty = np.zeros(n_sym, dtype=np.float64)
    last_mark = np.zeros(n_sym, dtype=np.float64)

    # Active resting limit orders per coin
    ord_active = np.zeros(n_sym, dtype=bool)
    ord_side = np.zeros(n_sym, dtype=np.int8)       # +1 BUY, -1 SELL
    ord_notl = np.zeros(n_sym, dtype=np.float64)    # desired dollar trade magnitude
    ord_plim = np.zeros(n_sym, dtype=np.float64)    # resting limit price
    ord_is_exit = np.zeros(n_sym, dtype=bool)       # True if closing / reducing position
    ord_close_zero = np.zeros(n_sym, dtype=bool)    # True if target_w == 0
    ord_expire_t5 = np.zeros(n_sym, dtype=np.int64)

    fee_m = cfg.fee_maker_bps * 1e-4
    fee_t = cfg.fee_taker_bps * 1e-4
    delist_f = cfg.delist_penalty_bps * 1e-4
    off = cfg.offset_bps * 1e-4

    tot_gr = 0.0
    tot_fee = 0.0
    tot_fnd = 0.0
    tot_turn_maker = 0.0
    tot_turn_taker = 0.0
    n_orders_submitted = 0
    n_orders_maker_filled = 0
    n_orders_taker_swept = 0
    n_orders_cancelled = 0
    adv_sel_bps_sum = 0.0

    def _mark_coin(j: int, p: float) -> None:
        nonlocal equity, tot_gr
        if qty[j] != 0.0 and math.isfinite(p) and p > 0.0:
            dp = qty[j] * (p - last_mark[j])
            equity += dp
            tot_gr += dp
            last_mark[j] = p

    def _mark_all(p_row: np.ndarray) -> None:
        nonlocal equity, tot_gr
        oi = np.flatnonzero(qty != 0.0)
        if len(oi) == 0:
            return
        p = p_row[oi].astype(np.float64)
        v = np.isfinite(p) & (p > 0.0)
        if not np.any(v):
            return
        vi = oi[v]
        pv = p[v]
        dp = float((qty[vi] * (pv - last_mark[vi])).sum())
        equity += dp
        tot_gr += dp
        last_mark[vi] = pv

    for h in range(start_h, end_h + 1):
        for sub in range(12):
            t5 = h * 12 + sub
            if t5 >= end_t5:
                break

            # 1. Process resting passive limit orders on this 5m bar [open, high, low, close]
            if np.any(ord_active):
                o_row = panel_5m.open[t5]
                hi_row = panel_5m.high[t5]
                lo_row = panel_5m.low[t5]
                cl_row = panel_5m.close[t5]
                for j in np.flatnonzero(ord_active):
                    hi = float(hi_row[j])
                    lo = float(lo_row[j])
                    cl = float(cl_row[j])
                    if not (math.isfinite(hi) and math.isfinite(lo) and math.isfinite(cl) and cl > 0.0):
                        if t5 >= ord_expire_t5[j]:
                            ord_active[j] = False
                            n_orders_cancelled += 1
                        continue

                    sd = int(ord_side[j])
                    plim = float(ord_plim[j])
                    # STRICT queue clearance: price must trade STRICTLY through limit price!
                    filled = (lo < plim) if sd == 1 else (hi > plim)

                    if filled:
                        _mark_coin(j, plim)
                        if ord_close_zero[j]:
                            notl_exec = abs(qty[j] * plim)
                            qty[j] = 0.0
                        else:
                            notl_exec = float(ord_notl[j])
                            qty[j] += (sd * notl_exec) / plim
                        last_mark[j] = plim
                        f = notl_exec * fee_m
                        equity -= f
                        tot_fee += f
                        tot_turn_maker += notl_exec
                        n_orders_maker_filled += 1
                        # Exact immediate 5-minute adverse selection markout in bps
                        adv_sel_bps_sum += sd * ((cl - plim) / plim) * 1e4
                        ord_active[j] = False
                    elif t5 >= ord_expire_t5[j]:
                        # Order expired unfilled!
                        must_sweep = (cfg.exec_mode == "passive_then_taker") or bool(ord_is_exit[j])
                        if must_sweep:
                            _mark_coin(j, cl)
                            if ord_close_zero[j]:
                                notl_exec = abs(qty[j] * cl)
                                qty[j] = 0.0
                            else:
                                notl_exec = float(ord_notl[j])
                                qty[j] += (sd * notl_exec) / cl
                            last_mark[j] = cl
                            f = notl_exec * fee_t
                            equity -= f
                            tot_fee += f
                            tot_turn_taker += notl_exec
                            n_orders_taker_swept += 1
                        else:
                            n_orders_cancelled += 1
                        ord_active[j] = False

            # 2. Mark all open positions to 5m close (captures immediate adverse selection on fills!)
            _mark_all(panel_5m.close[t5])

            # 3. Delisting guard (strictly causal: exit on last valid 5m bar with 50 bps penalty)
            for j in np.flatnonzero(qty != 0.0):
                lv = int(panel_5m.last_valid_5m[j])
                if lv < end_t5 - 1 and t5 >= lv:
                    notl = abs(qty[j] * last_mark[j])
                    f = notl * (fee_t + delist_f)
                    equity -= f
                    tot_fee += f
                    tot_turn_taker += notl
                    qty[j] = 0.0
                    ord_active[j] = False

            eq_5m[t5 - start_t5] = equity

        # End of hour `h` -> funding & new rebalance submission at `exec_t5 = (h + 1) * 12`
        exec_t5 = (h + 1) * 12
        if exec_t5 >= end_t5:
            break

        # Exact historical funding (with calibrated basis fallback outside funding_rate window)
        if cfg.use_exact_funding and np.any(qty != 0.0) and (h + 1) < n_1h:
            _mark_all(panel_5m.open[exec_t5])
            oi = np.flatnonzero(qty != 0.0)
            ts_next = int(panel_1h.ts_ms[h + 1])
            if funding_mat is not None and cfg.funding_start_ms <= ts_next < cfg.funding_end_ms:
                fr = funding_mat[h + 1, oi]
            else:
                b_raw = panel_1h.basis_mean[h, oi].astype(np.float64)
                b_raw = np.where(np.isfinite(b_raw), np.clip(b_raw, -0.005, 0.005), 0.0)
                fr = (0.0001 + np.clip(b_raw - 0.0001, -0.0005, 0.0005)) / 8.0
            f_sum = float((-qty[oi] * last_mark[oi] * fr).sum())
            equity += f_sum
            tot_fnd += f_sum

        if not rebal_mask[h]:
            continue

        # Cancel any stale orders from prior rebalance before submitting new rebalance orders
        ord_active[:] = False
        open_row = panel_5m.open[exec_t5]
        _mark_all(open_row)
        cur_val = qty * last_mark
        tw_row = target_w_sched[h].astype(np.float64)

        if cfg.exec_mode == "ideal":
            for j in range(n_sym):
                tw = float(tw_row[j])
                cv = float(cur_val[j])
                if tw == 0.0 and cv == 0.0:
                    continue
                p = float(open_row[j])
                if not (math.isfinite(p) and p > 0.0):
                    continue
                dv = tw - cv
                if tw != 0.0 and cv != 0.0 and (tw * cv > 0.0) and abs(dv) < cfg.min_trade_delta:
                    continue
                notl = abs(dv)
                f = notl * fee_m
                equity -= f
                tot_fee += f
                tot_turn_maker += notl
                qty[j] = 0.0 if tw == 0.0 else (qty[j] + dv / p)
                last_mark[j] = p
                n_orders_submitted += 1
                n_orders_maker_filled += 1
        else:
            # Submit Post-Only passive limit orders resting from `exec_t5` to `exec_t5 + fill_window_bars - 1`
            exp_t5 = min(end_t5 - 1, exec_t5 + max(1, cfg.fill_window_bars) - 1)
            for j in range(n_sym):
                tw = float(tw_row[j])
                cv = float(cur_val[j])
                if tw == 0.0 and cv == 0.0:
                    continue
                p = float(open_row[j])
                if not (math.isfinite(p) and p > 0.0):
                    continue
                dv = tw - cv
                if tw != 0.0 and cv != 0.0 and (tw * cv > 0.0) and abs(dv) < cfg.min_trade_delta:
                    continue
                sd = 1 if dv > 0.0 else -1
                ord_active[j] = True
                ord_side[j] = sd
                ord_notl[j] = abs(dv)
                ord_plim[j] = p * (1.0 - sd * off)
                ord_is_exit[j] = (tw == 0.0) or (abs(tw) < abs(cv)) or (tw * cv < 0.0)
                ord_close_zero[j] = (tw == 0.0)
                ord_expire_t5[j] = exp_t5
                n_orders_submitted += 1

    # Close remaining positions at end of evaluation slice
    _mark_all(panel_5m.close[end_t5 - 1])
    for j in np.flatnonzero(qty != 0.0):
        notl = abs(qty[j] * last_mark[j])
        f = notl * (fee_m if cfg.exec_mode == "ideal" else fee_t)
        equity -= f
        tot_fee += f
        if cfg.exec_mode == "ideal":
            tot_turn_maker += notl
        else:
            tot_turn_taker += notl
        qty[j] = 0.0
    eq_5m[-1] = equity

    # Evaluate exact metrics
    ts_slice = panel_5m.ts_ms[start_t5:end_t5]
    days = max((int(ts_slice[-1]) - int(ts_slice[0])) / 86_400_000.0, 1.0)
    s_eq = pd.Series(eq_5m, index=pd.to_datetime(ts_slice, unit="ms", utc=True))
    d_eq = s_eq.resample("1D").last().dropna()
    d_pnl = d_eq.diff().dropna()
    d_arr = d_pnl.to_numpy(dtype=np.float64)

    if 0 <= panel_1h.h2_start_idx < len(panel_1h.ts_ms):
        h2_dt = pd.to_datetime(int(panel_1h.ts_ms[panel_1h.h2_start_idx]), unit="ms", utc=True)
        d_h1 = d_pnl[d_pnl.index < h2_dt].to_numpy(dtype=np.float64)
        d_h2 = d_pnl[d_pnl.index >= h2_dt].to_numpy(dtype=np.float64)
    else:
        d_h1 = d_arr
        d_h2 = np.array([], dtype=np.float64)

    rm = np.maximum.accumulate(eq_5m)
    dd_5m = float(np.min((eq_5m - rm) / rm) * 100.0)

    s_btc = pd.Series(panel_5m.close[start_t5:end_t5, btc_idx].astype(np.float64), index=s_eq.index)
    d_btc = s_btc.resample("1D").last().pct_change().dropna()
    jdf = pd.concat([d_pnl.rename("p"), d_btc.rename("b")], axis=1).dropna()
    btc_corr = float(jdf["p"].corr(jdf["b"])) if len(jdf) > 5 and jdf["p"].std() > 1e-12 else 0.0

    # wo2 (drop 2 best months)
    m_eq = s_eq.resample("ME").last().dropna()
    m_ret = m_eq.diff().fillna(m_eq.iloc[0] - 1.0)
    m_pos = int((m_ret > 0).sum())
    if len(m_ret) > 4:
        top2_m = set(m_ret.nlargest(2).index.strftime("%Y-%m"))
        d_wo2 = d_pnl[~d_pnl.index.strftime("%Y-%m").isin(top2_m)].to_numpy(dtype=np.float64)
        pf_wo2 = profit_factor(d_wo2)
    else:
        pf_wo2 = profit_factor(d_arr)

    tot_turn = tot_turn_maker + tot_turn_taker
    fill_rate = (n_orders_maker_filled / n_orders_submitted * 100.0) if n_orders_submitted > 0 else 0.0
    maker_vol_pct = (tot_turn_maker / tot_turn * 100.0) if tot_turn > 0 else 0.0
    avg_adv_bps = (adv_sel_bps_sum / n_orders_maker_filled) if n_orders_maker_filled > 0 else 0.0

    # Monthly breakdown
    monthly_mtm = []
    btc_m = s_btc.resample("ME").last().dropna()
    btc_m_prev = s_btc.resample("ME").first().dropna()
    prev_eq = 1.0
    for dt_m, end_val in m_eq.items():
        ym = dt_m.strftime("%Y-%m")
        sub_d = d_pnl[d_pnl.index.strftime("%Y-%m") == ym].to_numpy(dtype=np.float64)
        sub_5m = s_eq[s_eq.index.strftime("%Y-%m") == ym].to_numpy(dtype=np.float64)
        if len(sub_5m) > 1:
            r_sub = np.maximum.accumulate(sub_5m)
            dd_m = float(np.min((sub_5m - r_sub) / r_sub) * 100.0)
        else:
            dd_m = 0.0
        b_ret = ((float(btc_m.loc[dt_m]) / float(btc_m_prev.loc[dt_m])) - 1.0) * 100.0 if dt_m in btc_m.index else 0.0
        monthly_mtm.append({
            "month": ym,
            "days": int(len(sub_d)),
            "daily_wr_pct": round(float((sub_d > 0).mean() * 100.0), 1) if len(sub_d) else 0.0,
            "daily_pf": round(profit_factor(sub_d), 2) if len(sub_d) else 0.0,
            "mtm_net_pct": round((float(end_val) - prev_eq) * 100.0, 2),
            "dd_5m_pct": round(dd_m, 2),
            "btc_ret_pct": round(b_ret, 1),
        })
        prev_eq = float(end_val)

    return {
        "eq_5m": eq_5m,
        "ts_5m": ts_slice,
        "metrics": {
            "net_pct": round((equity - 1.0) * 100.0, 1),
            "gross_pct": round(tot_gr * 100.0, 1),
            "fee_pct": round(-tot_fee * 100.0, 1),
            "fund_pct": round(tot_fnd * 100.0, 1),
            "turn_d": round(tot_turn / days, 2),
            "dPF": round(profit_factor(d_arr), 2),
            "wo2": round(pf_wo2, 2),
            "H1": round(profit_factor(d_h1), 2) if len(d_h1) else 0.0,
            "H2": round(profit_factor(d_h2), 2) if len(d_h2) else 0.0,
            "SR": round(newey_west_sharpe(d_arr), 2),
            "sH1": round(newey_west_sharpe(d_h1), 2) if len(d_h1) else 0.0,
            "sH2": round(newey_west_sharpe(d_h2), 2) if len(d_h2) else 0.0,
            "DD5m": round(dd_5m, 2),
            "M_pos": f"{m_pos}/{len(m_ret)}",
            "BTCr": round(btc_corr, 3),
            "fill_pct": round(fill_rate, 1),
            "mkr_vol_pct": round(maker_vol_pct, 1),
            "adv_bps": round(avg_adv_bps, 1),
            "n_sub": n_orders_submitted,
            "n_mkr": n_orders_maker_filled,
            "n_tkr": n_orders_taker_swept,
            "n_cxl": n_orders_cancelled,
            "monthly_mtm": monthly_mtm,
        },
    }
