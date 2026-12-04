"""Phase 9A — Systematic Pairwise Ablations to Upgrade `PATHB_S1_EWMAC_Slow` (STRICTLY DEV ONLY `2024-09..2026-06`).

ZERO peeking at HIST (`2022-05..2023-05`) or FWD (`2026-07..2026-12`).
Tests 6 institutional CTA upgrade axes independently against the exact frozen `v1` baseline:
  - Axis 1 (Risk/Vol/Cov): Dual-speed vol `max(fast, slow)`, correlation-aware weighting (shrinkage cov /
    inverse-avg-corr), causal drawdown brake.
  - Axis 2 (Anti-Whipsaw): Fast-reversal trim (fast EMA vs slow EMA), Kaufman Efficiency Ratio (ER),
    Carver non-linear overextension response, signal conviction deadband.
  - Axis 3 (Multi-Style CTA): Continuous channel breakout (Carver), slow multi-horizon TSMOM (7d-30d),
    Time-Series + Cross-Sectional Relative Trend decomposition, trend acceleration.
  - Axis 4 (Universe Breadth): Causal Top-N sweep (`N = 8, 10, 15, 20, 30, All`) on Tier A & Tier B.
  - Axis 5 (Carry & Spot Confirmation): Causal `basis_mean` carry tilt / adverse-funding shield &
    spot-vs-perp orderflow confirmation (STRICTLY zero `funding_rate` in signals!).
  - Axis 6 (Execution Cadence & Deadband): `rebal_h = 4, 8, 12, 24`, `min_trade_delta = 0.02..0.05`.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from statarb.ch import DATA_DIR
from statarb.cta_engine import _ema_2d
from statarb.data_loader import Panel1H, Panel5M, load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import MicroFeatures1H, _rolling_mean_std_2d, _rolling_sum_2d, compute_micro_features
from statarb.path_ab_strategies import eval_5m_equity
from statarb.simulator import _build_funding_lookup


def run_flex_cta_sim(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    micro: MicroFeatures1H,
    signal_1h: np.ndarray,
    funding_mat: np.ndarray | None,
    *,
    tier: str = "A",
    top_n: int = 10,
    rebalance_h: int = 4,
    short_scale: float = 1.0,
    target_vol_ann: float = 0.15,
    max_gross: float = 1.50,
    max_coin_w: float = 0.35,
    vol_window_h: int = 336,
    fast_vol_h: int = 0,               # >0: use max(vol_fast, vol_slow) for crash-reactive risk sizing!
    cov_mode: str = "inv_vol",         # "inv_vol" | "inv_corr" | "shrink_mv"
    cov_shrink: float = 0.50,
    dd_brake_start: float = 0.0,       # e.g. 0.04 -> linearly taper vol from 1.0x to 0.45x between 4% and 9% DD
    min_trade_delta: float = 0.02,
    sig_deadband: float = 0.0,         # zero out |s| < sig_deadband
    adverse_basis_shield_bps: float = 0.0,  # >0: halve short if basis_24h < -thr, halve long if > +thr
    fee_side_bps: float = 6.0,
    entry_lag_5m: int = 0,
    eval_start_h: int | None = None,
    eval_end_h: int | None = None,
) -> dict:
    """Flexible strictly causal 5m MTM CTA simulator supporting all Phase 9A institutional ablations."""
    n_1h, n_sym = panel_1h.close.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    start_h = panel_1h.dev_start_idx if eval_start_h is None else eval_start_h
    end_h = n_1h - 1 if eval_end_h is None else min(eval_end_h, n_1h - 1)

    tier_mask = panel_1h.in_tier_a if tier.upper() == "A" else panel_1h.in_tier_b
    r1 = micro.ret_1h.astype(np.float64)
    _, vol_slow = _rolling_mean_std_2d(micro.ret_1h, vol_window_h, max(48, vol_window_h // 2))
    vol_eff = vol_slow.astype(np.float64)
    if fast_vol_h > 0:
        _, vol_fast = _rolling_mean_std_2d(micro.ret_1h, fast_vol_h, max(12, fast_vol_h // 2))
        vol_eff = np.where(np.isfinite(vol_fast), np.maximum(vol_eff, vol_fast.astype(np.float64)), vol_eff)
    vol_ann_coin = np.maximum(vol_eff * math.sqrt(8760.0), 0.20)

    basis_24h_bps = None
    if adverse_basis_shield_bps > 0.0:
        basis_24h_bps = (_rolling_sum_2d(panel_1h.basis_mean, 24) / 24.0) * 1e4

    start_t5 = start_h * 12
    end_t5 = min(len(panel_5m.ts_ms), (end_h + 1) * 12)
    eq_5m = np.full(end_t5 - start_t5, 1.0, dtype=np.float64)

    equity = 1.0
    peak_eq = 1.0
    qty = np.zeros(n_sym, dtype=np.float64)
    last_mark = np.zeros(n_sym, dtype=np.float64)
    fee_rate = fee_side_bps * 1e-4
    delist_f = 50e-4

    tot_gr = 0.0; tot_fee = 0.0; tot_fnd = 0.0; tot_turn = 0.0
    gross_hist = []

    def _mark(p_row: np.ndarray) -> None:
        nonlocal equity, peak_eq, tot_gr
        oi = np.flatnonzero(qty != 0.0)
        if len(oi) == 0:
            return
        p = p_row[oi].astype(np.float64)
        v = np.isfinite(p) & (p > 0.0)
        if not np.any(v):
            return
        vi = oi[v]; pv = p[v]
        dp = float((qty[vi] * (pv - last_mark[vi])).sum())
        equity += dp; tot_gr += dp
        if equity > peak_eq:
            peak_eq = equity
        last_mark[vi] = pv

    for h in range(start_h, end_h + 1):
        for sub in range(12):
            t5 = h * 12 + sub
            if t5 >= end_t5:
                break
            _mark(panel_5m.close[t5])
            for j in np.flatnonzero(qty != 0.0):
                lv = int(panel_5m.last_valid_5m[j])
                if lv < end_t5 - 1 and t5 >= lv:
                    notl = abs(qty[j] * last_mark[j])
                    f = notl * (fee_rate + delist_f)
                    equity -= f; tot_fee += f; tot_turn += notl
                    qty[j] = 0.0
            eq_5m[t5 - start_t5] = equity

        exec_t5 = (h + 1) * 12
        trade_t5 = exec_t5 + entry_lag_5m
        if exec_t5 >= end_t5:
            break

        if funding_mat is not None and np.any(qty != 0.0) and (h + 1) < n_1h:
            _mark(panel_5m.open[exec_t5])
            oi = np.flatnonzero(qty != 0.0)
            ts_next = int(panel_1h.ts_ms[h + 1])
            if 1_672_531_200_000 <= ts_next < 1_790_812_800_000:
                fr = funding_mat[h + 1, oi]
            else:
                b_raw = panel_1h.basis_mean[h, oi].astype(np.float64)
                b_raw = np.where(np.isfinite(b_raw), np.clip(b_raw, -0.005, 0.005), 0.0)
                fr = (0.0001 + np.clip(b_raw - 0.0001, -0.0005, 0.0005)) / 8.0
            f_sum = float((-qty[oi] * last_mark[oi] * fr).sum())
            equity += f_sum; tot_fnd += f_sum
            if equity > peak_eq:
                peak_eq = equity

        if (h - start_h) % rebalance_h != 0 or trade_t5 >= end_t5:
            continue

        # Causal Top-N liquidity selection
        elig = np.flatnonzero(tier_mask[h] & np.isfinite(signal_1h[h]) & np.isfinite(vol_slow[h]))
        if top_n > 0 and len(elig) > top_n:
            qv30 = np.nan_to_num(panel_1h.rolling_30d_daily_qv[h, elig], nan=0.0)
            univ = elig[np.argsort(qv30)[::-1][:top_n]]
        else:
            univ = elig

        target_w = np.zeros(n_sym, dtype=np.float64)
        if len(univ) > 0:
            s_vec = np.nan_to_num(signal_1h[h, univ].astype(np.float64), nan=0.0)
            if sig_deadband > 0.0:
                s_vec = np.where(np.abs(s_vec) >= sig_deadband, s_vec, 0.0)
            s_vec = np.where(s_vec < 0.0, s_vec * short_scale, s_vec)

            if basis_24h_bps is not None:
                b_v = np.nan_to_num(basis_24h_bps[h, univ], nan=0.0)
                bad_short = (s_vec < 0.0) & (b_v < -adverse_basis_shield_bps)
                bad_long = (s_vec > 0.0) & (b_v > adverse_basis_shield_bps)
                s_vec = np.where(bad_short | bad_long, s_vec * 0.35, s_vec)

            lo_h = max(0, h - vol_window_h + 1)
            R_win = np.nan_to_num(r1[lo_h:h + 1, univ], nan=0.0)
            v_coin = vol_ann_coin[h, univ]

            if cov_mode == "inv_vol" or len(univ) < 3:
                w_raw = s_vec / (v_coin * max(len(univ), 1))
            else:
                # Standardized returns for causal correlation matrix
                sd = np.maximum(np.std(R_win, axis=0), 1e-5)
                Z = (R_win - np.mean(R_win, axis=0)) / sd
                C = (Z.T @ Z) / max(len(Z), 1)
                C = np.clip(C, -0.95, 0.95)
                np.fill_diagonal(C, 1.0)
                if cov_mode == "inv_corr":
                    # Upweight less-correlated coins (e.g. BNB/XRP/TRX vs clustered ETH/SOL/ADA)
                    avg_c = np.maximum(np.mean(np.abs(C), axis=1), 0.15)
                    w_raw = (s_vec / (v_coin * avg_c)) / max(len(univ), 1)
                else:  # shrink_mv: solve ((1-lam)*C + lam*I) x = s_vec
                    lam = cov_shrink
                    C_sh = (1.0 - lam) * C + lam * np.eye(len(univ))
                    try:
                        x = np.linalg.solve(C_sh, s_vec)
                        # Prevent sign-flipping a strong signal via noisy off-diagonals: blend 50/50 or clip!
                        x = np.where(x * s_vec > 0, x, 0.25 * s_vec)
                    except np.linalg.LinAlgError:
                        x = s_vec
                    w_raw = (x / v_coin) / max(len(univ), 1)

            if float(np.abs(w_raw).sum()) > 1e-9:
                port_r = R_win @ w_raw
                p_vol_slow = float(np.std(port_r) * math.sqrt(8760.0))
                if fast_vol_h > 0 and len(port_r) >= fast_vol_h:
                    p_vol_fast = float(np.std(port_r[-fast_vol_h:]) * math.sqrt(8760.0))
                    p_vol_ann = max(p_vol_slow, p_vol_fast)
                else:
                    p_vol_ann = p_vol_slow

                if p_vol_ann > 1e-4:
                    u_full = np.where(np.abs(s_vec) > 1e-6, np.sign(s_vec), 1.0) / (v_coin * max(len(univ), 1))
                    full_r = R_win @ u_full
                    full_vol_ann = float(np.std(full_r) * math.sqrt(8760.0))
                    if fast_vol_h > 0 and len(full_r) >= fast_vol_h:
                        full_vol_ann = max(full_vol_ann, float(np.std(full_r[-fast_vol_h:]) * math.sqrt(8760.0)))

                    t_vol = target_vol_ann
                    if dd_brake_start > 0.0:
                        cur_dd = max(0.0, (peak_eq - equity) / max(peak_eq, 1e-6))
                        if cur_dd > dd_brake_start:
                            # Smooth linear brake: 1.0x at dd_brake_start -> 0.45x at dd_brake_start + 5%
                            frac = min(1.0, (cur_dd - dd_brake_start) / 0.05)
                            t_vol = target_vol_ann * (1.0 - 0.55 * frac)

                    denom_vol = max(p_vol_ann, full_vol_ann * max(float(np.mean(np.abs(s_vec))), 0.15), 0.08)
                    w_scaled = w_raw * (t_vol / denom_vol)
                    if len(univ) > 2:
                        w_scaled = np.clip(w_scaled, -max_coin_w, max_coin_w)
                    g_tot = float(np.abs(w_scaled).sum())
                    if g_tot > max_gross:
                        w_scaled *= (max_gross / g_tot)
                    target_w[univ] = w_scaled

        gross_hist.append(float(np.abs(target_w).sum()))

        open_row = panel_5m.open[trade_t5]
        _mark(open_row)
        cur_val = qty * last_mark
        for j in range(n_sym):
            tw = float(target_w[j]); cv = float(cur_val[j])
            if tw == 0.0 and cv == 0.0:
                continue
            p = float(open_row[j])
            if not (math.isfinite(p) and p > 0.0):
                continue
            dv = tw - cv
            if tw != 0.0 and cv != 0.0 and (tw * cv > 0.0) and abs(dv) < min_trade_delta:
                continue
            f = abs(dv) * fee_rate
            equity -= f; tot_fee += f; tot_turn += abs(dv)
            qty[j] = 0.0 if tw == 0.0 else (qty[j] + dv / p)
            last_mark[j] = p

    _mark(panel_5m.close[end_t5 - 1])
    for j in np.flatnonzero(qty != 0.0):
        notl = abs(qty[j] * last_mark[j])
        f = notl * fee_rate
        equity -= f; tot_fee += f; tot_turn += notl
        qty[j] = 0.0
    eq_5m[-1] = equity

    ts_slice = panel_5m.ts_ms[start_t5:end_t5]
    days = max((int(ts_slice[-1]) - int(ts_slice[0])) / 86_400_000.0, 1.0)
    btc_5m = panel_5m.close[start_t5:end_t5, btc_idx].astype(np.float64)
    h2_ms = int(panel_1h.ts_ms[panel_1h.h2_start_idx]) if 0 <= panel_1h.h2_start_idx < len(panel_1h.ts_ms) else None
    ev = eval_5m_equity(eq_5m, ts_slice, btc_5m, h2_ms=h2_ms)
    ev["gross_pct"] = round(tot_gr * 100.0, 1)
    ev["fee_pct"] = round(-tot_fee * 100.0, 1)
    ev["fund_pct"] = round(tot_fnd * 100.0, 1)
    ev["turn_d"] = round(tot_turn / days, 2)
    ev["avg_gross"] = round(float(np.mean(gross_hist)) if gross_hist else 0.0, 2)
    return {"eq_5m": eq_5m, "ts_5m": ts_slice, "metrics": ev}


def build_phase9_signals(p1: Panel1H, micro: MicroFeatures1H) -> dict[str, np.ndarray]:
    """Build strictly causal candidate upgrade signals (ONLY futures_klines + spot_klines)."""
    close = p1.close.astype(np.float64)
    high = p1.high.astype(np.float64)
    low = p1.low.astype(np.float64)
    n_h, n_sym = close.shape
    log_c = np.where(close > 0.0, np.log(close), np.nan)
    _, vol_14d = _rolling_mean_std_2d(micro.ret_1h, 336, 72)
    vol_14d = np.maximum(vol_14d.astype(np.float64), 1e-4)

    spans = (8, 16, 32, 64, 128, 192, 256, 512, 768)
    emas = {s: _ema_2d(log_c, s) for s in spans}

    def _ew(f: int, s: int) -> np.ndarray:
        raw = (emas[f] - emas[s]) / (vol_14d * math.sqrt(s * 0.25))
        return np.clip(np.tanh(raw * 0.8), -1.0, 1.0)

    def _ew_hump(f: int, s: int, c_damp: float = 0.08) -> np.ndarray:
        """Carver non-linear hump response: fades extreme >3-sigma parabolic overextension!"""
        z = (emas[f] - emas[s]) / (vol_14d * math.sqrt(s * 0.25))
        # Peak around |z| ~ 2.5, smoothly tapers at extreme blow-offs
        raw = z * np.exp(-c_damp * np.minimum(z * z, 25.0))
        return np.clip(np.tanh(raw * 0.9), -1.0, 1.0)

    ew_8_32 = _ew(8, 32)
    ew_16_64 = _ew(16, 64)
    ew_32_128 = _ew(32, 128)
    ew_64_256 = _ew(64, 256)
    ew_128_512 = _ew(128, 512)
    ew_192_768 = _ew(192, 768)

    base = (ew_32_128 + ew_64_256 + ew_128_512) / 3.0
    sigs: dict[str, np.ndarray] = {"v1_base": base.astype(np.float32)}

    # --- Axis 2: Anti-Whipsaw & Reversal Protection ---
    # Fast-reversal trim: when fast (16/64 or 8/32) disagrees with slow base, cut size in half!
    disagree_16 = (base * ew_16_64) < 0.0
    sigs["a2_fast_trim_16_50"] = np.where(disagree_16, base * 0.50, base).astype(np.float32)
    sigs["a2_fast_trim_16_25"] = np.where(disagree_16, base * 0.25, base).astype(np.float32)
    disagree_8 = (base * ew_8_32) < 0.0
    sigs["a2_fast_trim_8_50"] = np.where(disagree_8, base * 0.50, base).astype(np.float32)
    # Asymmetric fast-exit: only trim when fast flips sharply (|ew_16_64| > 0.35 against base)
    sharp_rev = (base * ew_16_64) < -0.15
    sigs["a2_sharp_rev_trim"] = np.where(sharp_rev, base * 0.20, base).astype(np.float32)

    # Kaufman Efficiency Ratio (ER over 168h & 336h)
    abs_r = np.abs(np.nan_to_num(micro.ret_1h.astype(np.float64), nan=0.0))
    for L in (168, 336):
        net_d = np.zeros_like(log_c)
        net_d[L:] = np.abs(np.nan_to_num(log_c[L:] - log_c[:-L], nan=0.0))
        path_d = _rolling_sum_2d(abs_r, L)
        with np.errstate(divide="ignore", invalid="ignore"):
            er = np.where(path_d > 1e-6, net_d / path_d, 0.0)
        # Normalize ER smoothly around median crypto ER (~0.08)
        er_mult = np.clip(er / 0.10, 0.25, 1.35)
        sigs[f"a2_kaufman_er_{L}h"] = (base * er_mult).astype(np.float32)

    # Carver non-linear hump response (anti-blowoff)
    hump_slow = (_ew_hump(32, 128, 0.08) + _ew_hump(64, 256, 0.08) + _ew_hump(128, 512, 0.08)) / 3.0
    sigs["a2_carver_hump_008"] = hump_slow.astype(np.float32)
    hump_strong = (_ew_hump(32, 128, 0.15) + _ew_hump(64, 256, 0.15) + _ew_hump(128, 512, 0.15)) / 3.0
    sigs["a2_carver_hump_015"] = hump_strong.astype(np.float32)

    # Even slower 4-horizon EWMAC (add 192/768 = 8d/32d)
    sigs["a2_ewmac_4hor"] = ((ew_32_128 + ew_64_256 + ew_128_512 + ew_192_768) / 4.0).astype(np.float32)

    # --- Axis 3: Orthogonal Institutional CTA Signal Styles ---
    # Continuous Carver Breakout: (close - mid(H_N, L_N)) / (0.5*(H_N - L_N)) in [-1, +1], EMA-smoothed
    df_hi = pd.DataFrame(high)
    df_lo = pd.DataFrame(low)
    brk_parts = []
    for N in (168, 336, 672):
        hN = df_hi.rolling(N, min_periods=N // 2).max().to_numpy(dtype=np.float64)
        lN = df_lo.rolling(N, min_periods=N // 2).min().to_numpy(dtype=np.float64)
        mid = 0.5 * (hN + lN)
        rng = np.maximum(0.5 * (hN - lN), 1e-6)
        raw_b = np.clip((close - mid) / rng, -1.0, 1.0)
        sm_b = _ema_2d(raw_b, max(12, N // 16))
        brk_parts.append(sm_b)
    cont_brk = sum(brk_parts) / len(brk_parts)
    sigs["a3_cont_breakout_only"] = cont_brk.astype(np.float32)
    sigs["a3_blend_ew_contbrk"] = (0.5 * base + 0.5 * cont_brk).astype(np.float32)

    # Slow Multi-Horizon TSMOM (7d, 14d, 21d, 30d = 168, 336, 504, 720h) — smooth & equal-weighted!
    ts_slow = []
    for L in (168, 336, 504, 720):
        rL = np.full((n_h, n_sym), np.nan, dtype=np.float64)
        rL[L:] = log_c[L:] - log_c[:-L]
        zL = rL / (vol_14d * math.sqrt(L))
        ts_slow.append(np.clip(np.tanh(zL * 0.75), -1.0, 1.0))
    tsmom_slow4 = sum(ts_slow) / len(ts_slow)
    sigs["a3_tsmom_slow4_only"] = tsmom_slow4.astype(np.float32)
    sigs["a3_blend_ew_tsmom4"] = (0.5 * base + 0.5 * tsmom_slow4).astype(np.float32)
    sigs["a3_blend_all3_slow"] = ((base + cont_brk + tsmom_slow4) / 3.0).astype(np.float32)

    # Cross-Sectional Relative Trend Decomposition (within Tier A): s_xs = demeaned(base)
    xs_trend = np.full((n_h, n_sym), np.nan, dtype=np.float64)
    for h in range(n_h):
        ok = p1.in_tier_a[h] & np.isfinite(base[h])
        if ok.sum() >= 10:
            v = base[h, ok]
            sd = max(float(np.std(v)), 0.10)
            xs_trend[h, ok] = np.clip((v - float(np.mean(v))) / sd * 0.5, -1.0, 1.0)
    sigs["a3_xs_rel_trend_only"] = xs_trend.astype(np.float32)
    sigs["a3_ts70_xs30"] = (0.70 * base + 0.30 * np.nan_to_num(xs_trend, nan=0.0)).astype(np.float32)
    sigs["a3_ts50_xs50"] = (0.50 * base + 0.50 * np.nan_to_num(xs_trend, nan=0.0)).astype(np.float32)

    # --- Axis 5: Causal Basis Carry Tilt & Spot-vs-Perp Confirmation (ZERO funding_rate!) ---
    bm72 = _rolling_sum_2d(panel_1h_b := np.nan_to_num(p1.basis_mean.astype(np.float64), nan=0.0), 72) / 72.0
    carry_sig = np.clip(np.tanh(-bm72 / 0.0005), -1.0, 1.0)  # Long negative basis / Short high positive basis
    sigs["a5_carry_only"] = carry_sig.astype(np.float32)
    sigs["a5_ew80_carry20"] = (0.80 * base + 0.20 * carry_sig).astype(np.float32)
    sigs["a5_ew70_carry30"] = (0.70 * base + 0.30 * carry_sig).astype(np.float32)

    # Spot-vs-Perp Orderflow Confirmation (168h spot taker imbalance)
    sdq168 = _rolling_sum_2d(2.0 * p1.spot_tb_qv - p1.spot_qv, 168)
    sq168 = _rolling_sum_2d(p1.spot_qv, 168)
    with np.errstate(divide="ignore", invalid="ignore"):
        spot_imb168 = np.where(sq168 > 1e4, sdq168 / sq168, 0.0)
    spot_sig = np.clip(np.tanh(spot_imb168 / 0.05), -1.0, 1.0)
    sigs["a5_ew75_spot25"] = (0.75 * base + 0.25 * spot_sig).astype(np.float32)
    # Soft confirmation: boost when spot flow agrees with slow trend, reduce when diverging
    sigs["a5_spot_soft_conf"] = (base * np.where(base * spot_sig >= 0, 1.0, 0.45)).astype(np.float32)

    # Perp Orderflow Confirmation (168h perp taker imbalance)
    pdq168 = _rolling_sum_2d(2.0 * p1.tb_qv - p1.qv, 168)
    pq168 = _rolling_sum_2d(p1.qv, 168)
    with np.errstate(divide="ignore", invalid="ignore"):
        perp_imb168 = np.where(pq168 > 1e4, pdq168 / pq168, 0.0)
    perp_sig = np.clip(np.tanh(perp_imb168 / 0.05), -1.0, 1.0)
    sigs["a5_ew75_perp25"] = (0.75 * base + 0.25 * perp_sig).astype(np.float32)

    return sigs


def main() -> None:
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)
    sigs = build_phase9_signals(p1, micro)

    hdr = (
        f"{'Phase 9A Ablation (DEV 22m 12bps+F)':38s} | {'Net%':>6s} | {'Fee%':>5s} | {'Fnd%':>5s} | {'T/d':>4s} "
        f"| {'dPF':>4s} | {'wo2':>4s} | {'H1  /H2  ':>9s} | {'SR':>5s} | {'sH1 /sH2 ':>11s} | {'DD5m%':>6s} | {'Calm':>5s} | {'M+':>5s} | {'BTCr':>5s}"
    )
    print("\n=== PHASE 9A: SYSTEMATIC PAIRWISE ABLATIONS vs v1 BASELINE (DEV ONLY, 12bps TAKER + EXACT FUNDING) ===")
    print(hdr)
    print("-" * len(hdr))

    # Each entry: (name, sig_key, kwargs)
    tests = [
        # Exact v1 Baseline
        ("00_V1_BASELINE (EWMAC_Slow Top10A)", "v1_base", {}),

        # Axis 1: Risk / Vol / Covariance Upgrades
        ("A1_FastVol_72h (max 3d/14d)",        "v1_base", {"fast_vol_h": 72}),
        ("A1_FastVol_48h (max 2d/14d)",        "v1_base", {"fast_vol_h": 48}),
        ("A1_FastVol_24h (max 1d/14d)",        "v1_base", {"fast_vol_h": 24}),
        ("A1_Cov_InvAvgCorr",                  "v1_base", {"cov_mode": "inv_corr"}),
        ("A1_Cov_ShrinkMV_050",                "v1_base", {"cov_mode": "shrink_mv", "cov_shrink": 0.50}),
        ("A1_Cov_ShrinkMV_030",                "v1_base", {"cov_mode": "shrink_mv", "cov_shrink": 0.30}),
        ("A1_DDBrake_4pct",                    "v1_base", {"dd_brake_start": 0.04}),
        ("A1_DDBrake_3pct",                    "v1_base", {"dd_brake_start": 0.03}),

        # Axis 2: Anti-Whipsaw & Reversal Protection
        ("A2_FastTrim_16_50",                  "a2_fast_trim_16_50", {}),
        ("A2_FastTrim_16_25",                  "a2_fast_trim_16_25", {}),
        ("A2_FastTrim_8_50",                   "a2_fast_trim_8_50", {}),
        ("A2_SharpRevTrim",                    "a2_sharp_rev_trim", {}),
        ("A2_KaufmanER_168h",                  "a2_kaufman_er_168h", {}),
        ("A2_KaufmanER_336h",                  "a2_kaufman_er_336h", {}),
        ("A2_CarverHump_008",                  "a2_carver_hump_008", {}),
        ("A2_CarverHump_015",                  "a2_carver_hump_015", {}),
        ("A2_EWMAC_4Hor_768h",                 "a2_ewmac_4hor", {}),
        ("A2_SigDeadband_020",                 "v1_base", {"sig_deadband": 0.20}),
        ("A2_SigDeadband_035",                 "v1_base", {"sig_deadband": 0.35}),

        # Axis 3: Orthogonal CTA Signal Styles
        ("A3_ContBreakout_Only",               "a3_cont_breakout_only", {}),
        ("A3_Blend_EW_ContBrk",                "a3_blend_ew_contbrk", {}),
        ("A3_TSMOM_Slow4_Only",                "a3_tsmom_slow4_only", {}),
        ("A3_Blend_EW_TSMOM4",                 "a3_blend_ew_tsmom4", {}),
        ("A3_Blend_All3_Slow",                 "a3_blend_all3_slow", {}),
        ("A3_XS_RelTrend_Only",                "a3_xs_rel_trend_only", {}),
        ("A3_TS70_XS30",                       "a3_ts70_xs30", {}),
        ("A3_TS50_XS50",                       "a3_ts50_xs50", {}),

        # Axis 4: Universe Breadth (Causal Top-N)
        ("A4_Top05_TierA",                     "v1_base", {"tier": "A", "top_n": 5}),
        ("A4_Top08_TierA",                     "v1_base", {"tier": "A", "top_n": 8}),
        ("A4_Top15_TierA",                     "v1_base", {"tier": "A", "top_n": 15}),
        ("A4_Top20_TierA",                     "v1_base", {"tier": "A", "top_n": 20}),
        ("A4_Top30_TierA",                     "v1_base", {"tier": "A", "top_n": 30}),
        ("A4_All_TierA",                       "v1_base", {"tier": "A", "top_n": 0}),
        ("A4_Top20_TierB",                     "v1_base", {"tier": "B", "top_n": 20}),
        ("A4_All_TierB",                       "v1_base", {"tier": "B", "top_n": 0}),

        # Axis 5: Causal Basis Carry & Spot Confirmation
        ("A5_BasisShield_10bps",               "v1_base", {"adverse_basis_shield_bps": 10.0}),
        ("A5_BasisShield_20bps",               "v1_base", {"adverse_basis_shield_bps": 20.0}),
        ("A5_Carry_Only",                      "a5_carry_only", {}),
        ("A5_EW80_Carry20",                    "a5_ew80_carry20", {}),
        ("A5_EW70_Carry30",                    "a5_ew70_carry30", {}),
        ("A5_EW75_Spot25",                     "a5_ew75_spot25", {}),
        ("A5_SpotSoftConf",                    "a5_spot_soft_conf", {}),
        ("A5_EW75_Perp25",                     "a5_ew75_perp25", {}),

        # Axis 6: Execution Cadence & Deadband
        ("A6_Rebal_8h",                        "v1_base", {"rebalance_h": 8}),
        ("A6_Rebal_12h",                       "v1_base", {"rebalance_h": 12}),
        ("A6_Rebal_24h",                       "v1_base", {"rebalance_h": 24}),
        ("A6_Deadband_3pct",                   "v1_base", {"min_trade_delta": 0.03}),
        ("A6_Deadband_4pct",                   "v1_base", {"min_trade_delta": 0.04}),
        ("A6_ShortScale_075",                  "v1_base", {"short_scale": 0.75}),
        ("A6_ShortScale_125",                  "v1_base", {"short_scale": 1.25}),
    ]

    out = []
    for nm, sk, kw in tests:
        res = run_flex_cta_sim(p1, p5, micro, sigs[sk], fmat, **kw)
        m = {k: v for k, v in res["metrics"].items() if k != "monthly_mtm"}
        m["name"] = nm
        out.append(m)
        print(
            f"{nm:38s} | {m['net_pct']:+6.1f} | {m['fee_pct']:+5.1f} | {m['fund_pct']:+5.1f} | {m['turn_d']:4.2f} "
            f"| {m['dPF']:4.2f} | {m['wo2']:4.2f} | {m['H1']:4.2f}/{m['H2']:4.2f} "
            f"| {m['SR']:+5.2f} | {m['sH1']:+5.2f}/{m['sH2']:+5.2f} | {m['DD5m']:+6.2f} | {m['calmar']:+5.2f} | {m['M_pos']:>5s} | {m['BTCr']:+5.2f}",
            flush=True,
        )

    out_path = DATA_DIR / "results" / "phase9a_cta_upgrade_ablations_dev.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[Phase 9A] Saved {len(out)} DEV ablations to {out_path}", flush=True)


if __name__ == "__main__":
    main()
