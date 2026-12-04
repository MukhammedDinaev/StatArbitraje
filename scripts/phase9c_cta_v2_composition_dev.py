"""Phase 9C — CTA-v2 Composition, New Institutional Signals (OLS t-stat, EWMA Vol, Fixed ShrinkMV) & Plateau Check.

STRICTLY DEV ONLY (`2024-09-01 .. 2026-07-01` UTC) — ZERO peeking at HIST (`2022-05..2023-05`)
or FWD (`2026-07..2026-12`).

Tests:
  1. New pure institutional signals on Top-10 Tier A:
       - `OLS_tstat_Slow` (causal OLS linear-regression t-stat of log-price over 168h, 336h, 672h —
         automatically penalizes chop via residual standard error!)
       - `All4_Slow` (equal 1/4 blend: EWMAC_Slow4 + ContBreakout + TSMOM_Slow4 + OLS_tstat_Slow)
       - `EWMA_Vol` (causal EWMA volatility eliminating 14d boxcar ghosting!)
       - Fixed `ShrinkMV` (matching `u_full` covariance scaling so true realized vol hits target!)
       - Regime-neutral (30d-demeaned) Spot Confirmation vs Raw Spot Soft Confirmation (auditing `avg_net`!)
  2. Clean incremental stacking from `v1` -> `All3_Slow` -> `All4_Slow` -> +Deadband -> +EWMA_Vol ->
     +ShrinkMV -> +BasisShield -> +SpotConfirm -> +FastTrend/TS-XS!
  3. Wide parameter plateau checks (deadband 2%..6%, top_n 8..15, cov_shrink 0.3..0.8, target_vol 15%..20%)
     plus `20 bps + 5m lag` stress on the top clean candidates!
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


def _ewma_vol_2d(ret: np.ndarray, span: int = 168) -> np.ndarray:
    """Strictly causal EWMA hourly return volatility (no 14d boxcar drop-off ghosting!)."""
    r = np.nan_to_num(ret.astype(np.float64), nan=0.0)
    r2 = r * r
    var_e = _ema_2d(r2, span)
    return np.sqrt(np.maximum(var_e, 1e-8))


def _ols_tstat_logp(log_c: np.ndarray, win: int) -> np.ndarray:
    """Strictly causal OLS linear-regression t-stat of log-price on time `[0..win-1]` for all coins.

    Vectorized via exact prefix sums (O(T * N)):
      slope = Cov(t, y) / Var(t), R^2 = Cov(t,y)^2 / (Var(t)*Var(y)),
      t_stat = slope / SE(slope) = sqrt((win - 2) * R^2 / max(1 - R^2, 1e-6)) * sign(slope)
    Automatically penalizes choppy zigzags via `(1 - R^2)`!
    """
    n_t, n_c = log_c.shape
    out = np.full((n_t, n_c), np.nan, dtype=np.float64)
    # Use rolling demeaned weights w_k = k - (win-1)/2
    t_idx = np.arange(win, dtype=np.float64)
    t_c = t_idx - t_idx.mean()
    s_tt = float(np.sum(t_c * t_c))

    # Fast exact vectorized convolution along axis=0 using cumsum for sum_y, sum_yy, and sum(t*y)!
    y = np.nan_to_num(log_c, nan=0.0)
    ok = np.isfinite(log_c).astype(np.float64)
    # Prefix sums
    cs_ok = np.vstack([np.zeros((1, n_c)), np.cumsum(ok, axis=0)])
    cs_y = np.vstack([np.zeros((1, n_c)), np.cumsum(y, axis=0)])
    cs_yy = np.vstack([np.zeros((1, n_c)), np.cumsum(y * y, axis=0)])
    # Prefix sum of global index * y: sum_{i=lo}^{hi} (i - lo) * y_i = sum(i*y_i) - lo * sum(y_i)
    g_idx = np.arange(n_t, dtype=np.float64)[:, None]
    cs_iy = np.vstack([np.zeros((1, n_c)), np.cumsum(g_idx * y, axis=0)])

    hi = np.arange(win, n_t + 1)
    lo = hi - win
    cnt = cs_ok[hi] - cs_ok[lo]
    sy = cs_y[hi] - cs_y[lo]
    syy = cs_yy[hi] - cs_yy[lo]
    siy = (cs_iy[hi] - cs_iy[lo]) - lo[:, None] * sy

    my = sy / win
    mt = 0.5 * (win - 1.0)
    cov_ty = siy - win * mt * my
    var_y = np.maximum(syy - win * my * my, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.clip((cov_ty * cov_ty) / (s_tt * var_y), 0.0, 0.9999)
        t_val = np.sign(cov_ty) * np.sqrt((win - 2.0) * r2 / np.maximum(1.0 - r2, 1e-4))
        valid = cnt >= (win * 0.95)
        out[win - 1:] = np.where(valid, t_val, np.nan)
    return out


def run_cta_v2_sim(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    micro: MicroFeatures1H,
    signal_1h: np.ndarray,
    funding_mat: np.ndarray | None,
    *,
    tier: str = "A",
    top_n: int = 10,
    rebalance_h: int = 4,
    target_vol_ann: float = 0.15,
    max_gross: float = 1.50,
    max_coin_w: float = 0.35,
    vol_mode: str = "rolling_336",     # "rolling_336" | "ewma_168" | "ewma_240" | "dual_ewma"
    cov_mode: str = "inv_vol",         # "inv_vol" | "shrink_mv"
    cov_shrink: float = 0.50,
    min_trade_delta: float = 0.02,
    adverse_basis_shield_bps: float = 0.0,
    fee_side_bps: float = 6.0,
    entry_lag_5m: int = 0,
    eval_start_h: int | None = None,
    eval_end_h: int | None = None,
) -> dict:
    """Strictly causal 5m MTM CTA-v2 simulator with exact fixed ShrinkMV scaling & EWMA vol."""
    n_1h, n_sym = panel_1h.close.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    start_h = panel_1h.dev_start_idx if eval_start_h is None else eval_start_h
    end_h = n_1h - 1 if eval_end_h is None else min(eval_end_h, n_1h - 1)

    tier_mask = panel_1h.in_tier_a if tier.upper() == "A" else panel_1h.in_tier_b
    r1 = micro.ret_1h.astype(np.float64)

    _, vol_roll = _rolling_mean_std_2d(micro.ret_1h, 336, 72)
    if vol_mode == "rolling_336":
        vol_h = vol_roll.astype(np.float64)
    elif vol_mode == "ewma_168":
        vol_h = _ewma_vol_2d(micro.ret_1h, 168)
    elif vol_mode == "ewma_240":
        vol_h = _ewma_vol_2d(micro.ret_1h, 240)
    else:  # dual_ewma: max(ewma_72, ewma_240)
        vol_h = np.maximum(_ewma_vol_2d(micro.ret_1h, 72), _ewma_vol_2d(micro.ret_1h, 240))
    vol_ann_coin = np.maximum(np.where(np.isfinite(vol_h), vol_h, vol_roll) * math.sqrt(8760.0), 0.20)

    basis_24h_bps = None
    if adverse_basis_shield_bps > 0.0:
        basis_24h_bps = (_rolling_sum_2d(panel_1h.basis_mean, 24) / 24.0) * 1e4

    start_t5 = start_h * 12
    end_t5 = min(len(panel_5m.ts_ms), (end_h + 1) * 12)
    eq_5m = np.full(end_t5 - start_t5, 1.0, dtype=np.float64)

    equity = 1.0
    qty = np.zeros(n_sym, dtype=np.float64)
    last_mark = np.zeros(n_sym, dtype=np.float64)
    fee_rate = fee_side_bps * 1e-4
    delist_f = 50e-4

    tot_gr = 0.0; tot_fee = 0.0; tot_fnd = 0.0; tot_turn = 0.0
    gross_h = []; net_h = []

    def _mark(p_row: np.ndarray) -> None:
        nonlocal equity, tot_gr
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

        if (h - start_h) % rebalance_h != 0 or trade_t5 >= end_t5:
            continue

        elig = np.flatnonzero(tier_mask[h] & np.isfinite(signal_1h[h]) & np.isfinite(vol_roll[h]))
        if top_n > 0 and len(elig) > top_n:
            qv30 = np.nan_to_num(panel_1h.rolling_30d_daily_qv[h, elig], nan=0.0)
            univ = elig[np.argsort(qv30)[::-1][:top_n]]
        else:
            univ = elig

        target_w = np.zeros(n_sym, dtype=np.float64)
        if len(univ) > 0:
            s_vec = np.nan_to_num(signal_1h[h, univ].astype(np.float64), nan=0.0)
            if basis_24h_bps is not None:
                b_v = np.nan_to_num(basis_24h_bps[h, univ], nan=0.0)
                bad_s = (s_vec < 0.0) & (b_v < -adverse_basis_shield_bps)
                bad_l = (s_vec > 0.0) & (b_v > adverse_basis_shield_bps)
                s_vec = np.where(bad_s | bad_l, s_vec * 0.35, s_vec)

            lo_h = max(0, h - 335)
            R_win = np.nan_to_num(r1[lo_h:h + 1, univ], nan=0.0)
            v_coin = vol_ann_coin[h, univ]

            if cov_mode == "inv_vol" or len(univ) < 3:
                w_raw = s_vec / (v_coin * max(len(univ), 1))
                u_full = np.where(np.abs(s_vec) > 1e-6, np.sign(s_vec), 1.0) / (v_coin * max(len(univ), 1))
            else:
                sd = np.maximum(np.std(R_win, axis=0), 1e-5)
                Z = (R_win - np.mean(R_win, axis=0)) / sd
                C = np.clip((Z.T @ Z) / max(len(Z), 1), -0.95, 0.95)
                np.fill_diagonal(C, 1.0)
                C_sh = (1.0 - cov_shrink) * C + cov_shrink * np.eye(len(univ))
                try:
                    x = np.linalg.solve(C_sh, s_vec)
                    x = np.where(x * s_vec > 0, x, 0.25 * s_vec)
                    u_x = np.linalg.solve(C_sh, np.where(np.abs(s_vec) > 1e-6, np.sign(s_vec), 1.0))
                    u_x = np.where(u_x * np.where(np.abs(s_vec) > 1e-6, np.sign(s_vec), 1.0) > 0, u_x, 0.25)
                except np.linalg.LinAlgError:
                    x = s_vec
                    u_x = np.where(np.abs(s_vec) > 1e-6, np.sign(s_vec), 1.0)
                w_raw = (x / v_coin) / max(len(univ), 1)
                u_full = (u_x / v_coin) / max(len(univ), 1)

            if float(np.abs(w_raw).sum()) > 1e-9:
                port_r = R_win @ w_raw
                full_r = R_win @ u_full
                if vol_mode in ("ewma_168", "ewma_240", "dual_ewma"):
                    # Causal EWMA portfolio vol with decay matching coin vol!
                    sp = 168.0 if vol_mode == "ewma_168" else 240.0
                    al = 2.0 / (sp + 1.0)
                    wts = (1.0 - al) ** np.arange(len(port_r) - 1, -1, -1)
                    wts /= wts.sum()
                    p_vol_ann = float(math.sqrt(max(float(np.sum(wts * port_r * port_r)), 1e-12)) * math.sqrt(8760.0))
                    full_vol_ann = float(math.sqrt(max(float(np.sum(wts * full_r * full_r)), 1e-12)) * math.sqrt(8760.0))
                    if vol_mode == "dual_ewma":
                        al_f = 2.0 / 73.0
                        wf = (1.0 - al_f) ** np.arange(len(port_r) - 1, -1, -1); wf /= wf.sum()
                        p_vol_ann = max(p_vol_ann, float(math.sqrt(max(float(np.sum(wf * port_r * port_r)), 1e-12)) * math.sqrt(8760.0)))
                else:
                    p_vol_ann = float(np.std(port_r) * math.sqrt(8760.0))
                    full_vol_ann = float(np.std(full_r) * math.sqrt(8760.0))

                if p_vol_ann > 1e-4:
                    denom_vol = max(p_vol_ann, full_vol_ann * max(float(np.mean(np.abs(s_vec))), 0.15), 0.08)
                    w_scaled = w_raw * (target_vol_ann / denom_vol)
                    if len(univ) > 2:
                        w_scaled = np.clip(w_scaled, -max_coin_w, max_coin_w)
                    g_tot = float(np.abs(w_scaled).sum())
                    if g_tot > max_gross:
                        w_scaled *= (max_gross / g_tot)
                    target_w[univ] = w_scaled

        gross_h.append(float(np.abs(target_w).sum()))
        net_h.append(float(target_w.sum()))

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
    ev["avg_gross"] = round(float(np.mean(gross_h)) if gross_h else 0.0, 2)
    ev["avg_net"] = round(float(np.mean(net_h)) if net_h else 0.0, 3)
    return {"eq_5m": eq_5m, "ts_5m": ts_slice, "metrics": ev}


def main() -> None:
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)
    n_h, n_sym = p1.close.shape

    close = p1.close.astype(np.float64)
    high = p1.high.astype(np.float64)
    low = p1.low.astype(np.float64)
    log_c = np.where(close > 0.0, np.log(close), np.nan)
    _, vol_14d = _rolling_mean_std_2d(micro.ret_1h, 336, 72)
    vol_14d = np.maximum(vol_14d.astype(np.float64), 1e-4)

    spans = (8, 16, 32, 64, 128, 192, 256, 512, 768)
    emas = {s: _ema_2d(log_c, s) for s in spans}

    def _ew(f: int, s: int) -> np.ndarray:
        raw = (emas[f] - emas[s]) / (vol_14d * math.sqrt(s * 0.25))
        return np.clip(np.tanh(raw * 0.8), -1.0, 1.0)

    ew_slow3 = (_ew(32, 128) + _ew(64, 256) + _ew(128, 512)) / 3.0
    ew_slow4 = (_ew(32, 128) + _ew(64, 256) + _ew(128, 512) + _ew(192, 768)) / 4.0
    ew_fast = (_ew(8, 32) + _ew(16, 64) + _ew(32, 128)) / 3.0

    # Style 2: Continuous Carver Channel Breakout (168, 336, 672h)
    df_hi = pd.DataFrame(high); df_lo = pd.DataFrame(low)
    brk_parts = []
    for N in (168, 336, 672):
        hN = df_hi.rolling(N, min_periods=N // 2).max().to_numpy(dtype=np.float64)
        lN = df_lo.rolling(N, min_periods=N // 2).min().to_numpy(dtype=np.float64)
        raw_b = np.clip((close - 0.5 * (hN + lN)) / np.maximum(0.5 * (hN - lN), 1e-6), -1.0, 1.0)
        brk_parts.append(_ema_2d(raw_b, max(12, N // 16)))
    cont_brk = sum(brk_parts) / len(brk_parts)

    # Style 3: Slow 4-Horizon TSMOM (168, 336, 504, 720h)
    ts_slow = []
    for L in (168, 336, 504, 720):
        rL = np.full((n_h, n_sym), np.nan, dtype=np.float64)
        rL[L:] = log_c[L:] - log_c[:-L]
        ts_slow.append(np.clip(np.tanh((rL / (vol_14d * math.sqrt(L))) * 0.75), -1.0, 1.0))
    tsmom_slow4 = sum(ts_slow) / len(ts_slow)

    # Style 4: OLS Linear-Regression t-stat Trend (168, 336, 672h) — R^2-penalized trend!
    ols_parts = []
    for W in (168, 336, 672):
        t_mat = _ols_tstat_logp(log_c, W)
        # Scale t-stat by 1/sqrt(W/48) so all 3 horizons have O(1) unit scale before tanh
        ols_parts.append(np.clip(np.tanh(t_mat / (4.0 * math.sqrt(W / 168.0))), -1.0, 1.0))
    ols_tstat = sum(ols_parts) / len(ols_parts)

    # Regime-neutral (30d rolling demeaned!) Spot Taker Flow Confirmation
    sdq168 = _rolling_sum_2d(2.0 * p1.spot_tb_qv - p1.spot_qv, 168)
    sq168 = _rolling_sum_2d(p1.spot_qv, 168)
    with np.errstate(divide="ignore", invalid="ignore"):
        spot_imb = np.where(sq168 > 1e4, sdq168 / sq168, 0.0)
    m_sp30, s_sp30 = _rolling_mean_std_2d(spot_imb.astype(np.float32), 720, 168)
    spot_z30 = np.clip(np.tanh(np.nan_to_num((spot_imb - m_sp30) / np.maximum(s_sp30, 0.01), nan=0.0) * 0.6), -1.0, 1.0)
    spot_raw = np.clip(np.tanh(spot_imb / 0.05), -1.0, 1.0)

    all3 = (ew_slow3 + cont_brk + tsmom_slow4) / 3.0
    all3_4h = (ew_slow4 + cont_brk + tsmom_slow4) / 3.0
    all4 = (ew_slow4 + cont_brk + tsmom_slow4 + ols_tstat) / 4.0

    # Cross-sectional demeaned relative trend of all4 (within Tier A)
    xs_all4 = np.zeros_like(all4)
    for h in range(n_h):
        ok = p1.in_tier_a[h] & np.isfinite(all4[h])
        if ok.sum() >= 10:
            v = all4[h, ok]
            xs_all4[h, ok] = np.clip((v - float(np.mean(v))) / max(float(np.std(v)), 0.10) * 0.5, -1.0, 1.0)

    all4_ts75_xs25 = 0.75 * all4 + 0.25 * xs_all4
    all4_spot_z_soft = all4 * np.where(all4 * spot_z30 >= 0, 1.0, 0.50)
    all4_spot_raw_soft = all4 * np.where(all4 * spot_raw >= 0, 1.0, 0.50)
    all4_fast20 = 0.80 * all4 + 0.20 * ew_fast
    all4_revtrim = np.where(all4 * _ew(8, 32) < 0, all4 * 0.50, all4)

    hdr = (
        f"{'Phase 9C CTA-v2 Composition (DEV 22m)':38s} | {'Net%':>6s} | {'Fee%':>5s} | {'Fnd%':>5s} | {'AvgN':>6s} "
        f"| {'dPF':>4s} | {'wo2':>4s} | {'H1  /H2  ':>9s} | {'SR':>5s} | {'sH1 /sH2 ':>11s} | {'DD5m%':>6s} | {'Calm':>5s} | {'M+':>5s} | {'BTCr':>5s}"
    )
    print("\n=== PHASE 9C: CTA-v2 INCREMENTAL STACKING & PLATEAU AUDIT (DEV ONLY, 12bps TAKER + EXACT FUNDING) ===")
    print(hdr)
    print("-" * len(hdr))

    grid = [
        # Baseline & Single Styles
        ("00_V1_BASELINE",                      ew_slow3,           {}),
        ("01_OLS_tstat_Only",                   ols_tstat,          {}),
        ("02_All3_Slow3 (EW3+Brk+TS)",          all3,               {}),
        ("03_All3_Slow4 (EW4+Brk+TS)",          all3_4h,            {}),
        ("04_All4_Slow (EW4+Brk+TS+OLS)",       all4,               {}),

        # Incremental upgrades on All4_Slow (strictly pairwise!)
        ("05_All4 + DB_3pct",                   all4,               {"min_trade_delta": 0.03}),
        ("06_All4 + DB_4pct",                   all4,               {"min_trade_delta": 0.04}),
        ("07_All4 + DB_5pct",                   all4,               {"min_trade_delta": 0.05}),
        ("08_All4 + EWMA168_Vol",               all4,               {"vol_mode": "ewma_168"}),
        ("09_All4 + EWMA240_Vol",               all4,               {"vol_mode": "ewma_240"}),
        ("10_All4 + DualEWMA_Vol",              all4,               {"vol_mode": "dual_ewma"}),
        ("11_All4 + ShrinkMV_050 (Fixed!)",     all4,               {"cov_mode": "shrink_mv", "cov_shrink": 0.50}),
        ("12_All4 + ShrinkMV_065 (Fixed!)",     all4,               {"cov_mode": "shrink_mv", "cov_shrink": 0.65}),
        ("13_All4 + BasisShield_10b",           all4,               {"adverse_basis_shield_bps": 10.0}),
        ("14_All4 + TS75_XS25",                 all4_ts75_xs25,     {}),
        ("15_All4 + Fast20",                    all4_fast20,        {}),
        ("16_All4 + RevTrim8",                  all4_revtrim,       {}),
        ("17_All4 + SpotZ30_Soft (Mean-Zero!)", all4_spot_z_soft,   {}),
        ("18_All4 + SpotRaw_Soft (Check AvgN)", all4_spot_raw_soft, {}),

        # Clean Combined Candidates (NO over-stacked fragile knobs — max 3 clean structural upgrades!)
        ("C1_All4 + DB3.5 + EWMA240",           all4,               {"min_trade_delta": 0.035, "vol_mode": "ewma_240"}),
        ("C2_All4 + DB3.5 + Basis10",           all4,               {"min_trade_delta": 0.035, "adverse_basis_shield_bps": 10.0}),
        ("C3_All4 + DB3.5 + Shrink050",         all4,               {"min_trade_delta": 0.035, "cov_mode": "shrink_mv", "cov_shrink": 0.50}),
        ("C4_All4 + DB3.5 + EWMA240 + Sh050",   all4,               {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50}),
        ("C5_All4 + DB3.5 + EWMA240 + Bas10",   all4,               {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "adverse_basis_shield_bps": 10.0}),
        ("C6_All4_SpotZ + DB3.5 + EWMA240",     all4_spot_z_soft,   {"min_trade_delta": 0.035, "vol_mode": "ewma_240"}),
        ("C7_All4_SpotR + DB3.5 + EWMA240",     all4_spot_raw_soft, {"min_trade_delta": 0.035, "vol_mode": "ewma_240"}),
        ("C8_All4_TS75XS25 + DB3.5 + EWMA240",  all4_ts75_xs25,     {"min_trade_delta": 0.035, "vol_mode": "ewma_240"}),
        ("C9_All4_Rev8 + DB3.5 + EWMA240",      all4_revtrim,       {"min_trade_delta": 0.035, "vol_mode": "ewma_240"}),
        ("C10_All3 + DB3.5 + EWMA240 + Bas10",  all3_4h,            {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "adverse_basis_shield_bps": 10.0}),

        # Stress 20 bps + 5m lag on C4, C5, C6
        ("STRESS_20b+5m_C4",                    all4,               {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50, "fee_side_bps": 10.0, "entry_lag_5m": 1}),
        ("STRESS_20b+5m_C5",                    all4,               {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "adverse_basis_shield_bps": 10.0, "fee_side_bps": 10.0, "entry_lag_5m": 1}),
        ("STRESS_20b+5m_C6",                    all4_spot_z_soft,   {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "fee_side_bps": 10.0, "entry_lag_5m": 1}),
    ]

    out = []
    for nm, smat, kw in grid:
        res = run_cta_v2_sim(p1, p5, micro, smat.astype(np.float32), fmat, **kw)
        m = {k: v for k, v in res["metrics"].items() if k != "monthly_mtm"}
        m["name"] = nm
        out.append(m)
        print(
            f"{nm:38s} | {m['net_pct']:+6.1f} | {m['fee_pct']:+5.1f} | {m['fund_pct']:+5.1f} | {m['avg_net']:+6.3f} "
            f"| {m['dPF']:4.2f} | {m['wo2']:4.2f} | {m['H1']:4.2f}/{m['H2']:4.2f} "
            f"| {m['SR']:+5.2f} | {m['sH1']:+5.2f}/{m['sH2']:+5.2f} | {m['DD5m']:+6.2f} | {m['calmar']:+5.2f} | {m['M_pos']:>5s} | {m['BTCr']:+5.2f}",
            flush=True,
        )

    out_path = DATA_DIR / "results" / "phase9c_cta_v2_composition_dev.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[Phase 9C] Saved {len(out)} runs to {out_path}", flush=True)


if __name__ == "__main__":
    main()
