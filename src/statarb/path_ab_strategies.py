"""Frozen Single-Source-of-Truth Strategy Definitions for Path A (Maker PCA OU) & Path B (CTA-2S).

LOCKED strictly on DEV (`2024-09-01 .. 2026-07-01` UTC) BEFORE opening either blind OOS era:
  - VIRGIN `HIST` (`2022-05-01 .. 2023-05-01` UTC, 12m: Luna, 3AC, FTX, 2023 Q1 rally)
  - `FWD` (`2026-07-01 .. 2026-12-03 16:00` UTC, 5.1m: late-2026 alt contraction & Nov crash)

ZERO `funding_rate` dependency in signals; ZERO `futures_metrics` dependency (pure futures + spot klines).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from statarb.cta_engine import CTAConfig, _ema_2d, compute_cta_signals, run_cta_5m_sim
from statarb.data_loader import Panel1H, Panel5M
from statarb.maker_engine import (
    MakerExecConfig,
    compute_avellaneda_lee_target_weights,
    run_maker_5m_sim,
)
from statarb.microstructure import MicroFeatures1H, _rolling_mean_std_2d
from statarb.validation import newey_west_sharpe, profit_factor
from statarb.xs_engine import compute_causal_btc_betas_1h


def run_frozen_path_a(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    micro: MicroFeatures1H,
    funding_mat: np.ndarray | None,
    *,
    exec_cfg: MakerExecConfig,
    target_gross: float = 0.85,
    eval_start_h: int | None = None,
    eval_end_h: int | None = None,
) -> dict[str, Any]:
    """Frozen Path A Candidate: Avellaneda & Lee (2010) PCA K=5, W=14d OU s-score on Tier A ($25M+)."""
    betas = compute_causal_btc_betas_1h(panel_1h, micro, 504)
    rm, tw = compute_avellaneda_lee_target_weights(
        panel_1h,
        micro,
        betas,
        tier="A",
        n_pca=5,
        win_h=336,
        rebal_h=4,
        max_hl_h=48.0,
        s_entry=2.0,
        s_exit=0.25,
        s_stop=4.5,
        max_per_side=12,
        target_gross=target_gross,
        eval_start_h=eval_start_h,
    )
    return run_maker_5m_sim(
        panel_1h, panel_5m, rm, tw, funding_mat, exec_cfg,
        eval_start_h=eval_start_h, eval_end_h=eval_end_h,
    )


def run_frozen_path_b_sleeve1(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    micro: MicroFeatures1H,
    funding_mat: np.ndarray | None,
    *,
    fee_side_bps: float = 6.0,
    entry_lag_5m: int = 0,
    use_exact_funding: bool = True,
    eval_start_h: int | None = None,
    eval_end_h: int | None = None,
) -> dict[str, Any]:
    """Frozen Path B Sleeve 1: Carver/AHL EWMAC-Slow (32/128, 64/256, 128/512) on Causal Top-10 Tier A."""
    sigs = compute_cta_signals(panel_1h, micro)
    cfg = CTAConfig(
        tier="A",
        top_n=10,
        rebalance_h=4,
        short_scale=1.0,
        target_vol_ann=0.15,
        max_gross_leverage=1.50,
        fee_side_bps=fee_side_bps,
        entry_lag_5m=entry_lag_5m,
        use_exact_funding=use_exact_funding,
    )
    return run_cta_5m_sim(
        panel_1h, panel_5m, micro, sigs["ewmac_slow"], funding_mat, cfg,
        eval_start_h=eval_start_h, eval_end_h=eval_end_h,
    )


def run_frozen_path_b_sleeve2(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    micro: MicroFeatures1H,
    funding_mat: np.ndarray | None,
    *,
    fee_side_bps: float = 6.0,
    entry_lag_5m: int = 0,
    use_exact_funding: bool = True,
    eval_start_h: int | None = None,
    eval_end_h: int | None = None,
) -> dict[str, Any]:
    """Frozen Path B Sleeve 2: Antonacci Dual Momentum (Long BTC in bull / Short Bot-12 Tier B in bear)."""
    n_1h, n_sym = panel_1h.close.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    start_h = panel_1h.dev_start_idx if eval_start_h is None else eval_start_h
    end_h = n_1h - 1 if eval_end_h is None else min(eval_end_h, n_1h - 1)

    close = panel_1h.close.astype(np.float64)
    log_c = np.where(close > 0.0, np.log(close), np.nan)
    _, vol_14d = _rolling_mean_std_2d(micro.ret_1h, 336, 72)
    vol_ann = np.maximum(vol_14d.astype(np.float64) * math.sqrt(8760.0), 0.20)
    r1 = micro.ret_1h.astype(np.float64)

    btc_log = log_c[:, btc_idx:btc_idx + 1]
    btc_vol = np.maximum(vol_14d[:, btc_idx].astype(np.float64), 1e-4)
    ema_b = {s: _ema_2d(btc_log, s)[:, 0] for s in (24, 72, 168, 336, 720)}
    btc_reg = (
        np.tanh((ema_b[24] - ema_b[168]) / (btc_vol * math.sqrt(168 * 0.25)))
        + np.tanh((ema_b[72] - ema_b[336]) / (btc_vol * math.sqrt(336 * 0.25)))
        + np.tanh((ema_b[168] - ema_b[720]) / (btc_vol * math.sqrt(720 * 0.25)))
    ) / 3.0

    r14 = np.full((n_1h, n_sym), np.nan, dtype=np.float64)
    r14[336:] = log_c[336:] - log_c[:-336]
    r30 = np.full((n_1h, n_sym), np.nan, dtype=np.float64)
    r30[720:] = log_c[720:] - log_c[:-720]
    mom_rk = (
        0.5 * (r14 / (np.maximum(vol_14d.astype(np.float64), 1e-4) * math.sqrt(336)))
        + 0.5 * (r30 / (np.maximum(vol_14d.astype(np.float64), 1e-4) * math.sqrt(720)))
    )

    start_t5 = start_h * 12
    end_t5 = min(len(panel_5m.ts_ms), (end_h + 1) * 12)
    eq_5m = np.full(end_t5 - start_t5, 1.0, dtype=np.float64)

    equity = 1.0
    qty = np.zeros(n_sym, dtype=np.float64)
    last_mark = np.zeros(n_sym, dtype=np.float64)
    fee_rate = fee_side_bps * 1e-4
    delist_f = 50e-4
    tot_gr = 0.0; tot_fee = 0.0; tot_fnd = 0.0; tot_turn = 0.0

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

        if use_exact_funding and np.any(qty != 0.0) and (h + 1) < n_1h:
            _mark(panel_5m.open[exec_t5])
            oi = np.flatnonzero(qty != 0.0)
            ts_next = int(panel_1h.ts_ms[h + 1])
            if funding_mat is not None and 1_672_531_200_000 <= ts_next < 1_790_812_800_000:
                fr = funding_mat[h + 1, oi]
            else:
                b_raw = panel_1h.basis_mean[h, oi].astype(np.float64)
                b_raw = np.where(np.isfinite(b_raw), np.clip(b_raw, -0.005, 0.005), 0.0)
                fr = (0.0001 + np.clip(b_raw - 0.0001, -0.0005, 0.0005)) / 8.0
            f_sum = float((-qty[oi] * last_mark[oi] * fr).sum())
            equity += f_sum; tot_fnd += f_sum

        if (h - start_h) % 24 != 0 or trade_t5 >= end_t5:
            continue

        br = float(btc_reg[h])
        rw = np.zeros(n_sym, dtype=np.float64)
        elig = panel_1h.in_tier_b[h] & np.isfinite(mom_rk[h]) & np.isfinite(vol_ann[h])
        elig_a = elig.copy(); elig_a[btc_idx] = False
        alts = np.flatnonzero(elig_a)
        if len(alts) >= 24:
            bot12 = alts[np.argsort(mom_rk[h, alts])[:12]]
            if br > 0.10:
                rw[btc_idx] = br
            elif br < -0.10:
                w = 1.0 / vol_ann[h, bot12]
                w /= w.sum()
                rw[bot12] = -w * abs(br)

        tw = np.zeros(n_sym, dtype=np.float64)
        nz = np.flatnonzero(rw != 0.0)
        if len(nz) > 0:
            lo_h = max(0, h - 335)
            R_win = np.nan_to_num(r1[lo_h:h + 1, nz], nan=0.0)
            pvol = float(np.std(R_win @ rw[nz]) * math.sqrt(8760.0))
            w_sc = rw[nz] * (0.15 / max(pvol, 0.08))
            gt = float(np.abs(w_sc).sum())
            if gt > 1.50:
                w_sc *= (1.50 / gt)
            tw[nz] = w_sc

        open_row = panel_5m.open[trade_t5]
        _mark(open_row)
        cur_val = qty * last_mark
        for j in range(n_sym):
            if tw[j] == 0.0 and cur_val[j] == 0.0:
                continue
            p = float(open_row[j])
            if not (math.isfinite(p) and p > 0.0):
                continue
            dv = tw[j] - cur_val[j]
            if tw[j] != 0.0 and cur_val[j] != 0.0 and tw[j] * cur_val[j] > 0.0 and abs(dv) < 0.02:
                continue
            f = abs(dv) * fee_rate
            equity -= f; tot_fee += f; tot_turn += abs(dv)
            qty[j] = 0.0 if tw[j] == 0.0 else (qty[j] + dv / p)
            last_mark[j] = p

    _mark(panel_5m.close[end_t5 - 1])
    for j in np.flatnonzero(qty != 0.0):
        notl = abs(qty[j] * last_mark[j])
        f = notl * fee_rate
        equity -= f; tot_fee += f; tot_turn += notl
        qty[j] = 0.0
    eq_5m[-1] = equity

    ts_slice = panel_5m.ts_ms[start_t5:end_t5]
    return {
        "eq_5m": eq_5m,
        "ts_5m": ts_slice,
        "gross_pct": round(tot_gr * 100.0, 1),
        "fee_pct": round(-tot_fee * 100.0, 1),
        "fund_pct": round(tot_fnd * 100.0, 1),
        "turn_d": round(tot_turn / max((int(ts_slice[-1]) - int(ts_slice[0])) / 86_400_000.0, 1.0), 2),
    }


def eval_5m_equity(
    eq_5m: np.ndarray,
    ts_5m: np.ndarray,
    btc_5m: np.ndarray,
    *,
    h2_ms: int | None = None,
) -> dict[str, Any]:
    """Standardized 5m MTM metrics + monthly breakdown for any equity series."""
    days = max((int(ts_5m[-1]) - int(ts_5m[0])) / 86_400_000.0, 1.0)
    s_eq = pd.Series(eq_5m, index=pd.to_datetime(ts_5m, unit="ms", utc=True))
    d_eq = s_eq.resample("1D").last().dropna()
    d_pnl = d_eq.diff().dropna()
    d_arr = d_pnl.to_numpy(dtype=np.float64)

    if h2_ms is not None:
        h2_dt = pd.to_datetime(h2_ms, unit="ms", utc=True)
        d_h1 = d_pnl[d_pnl.index < h2_dt].to_numpy(dtype=np.float64)
        d_h2 = d_pnl[d_pnl.index >= h2_dt].to_numpy(dtype=np.float64)
    else:
        d_h1 = d_arr
        d_h2 = np.array([], dtype=np.float64)

    rm = np.maximum.accumulate(eq_5m)
    dd_5m = float(np.min((eq_5m - rm) / rm) * 100.0)
    ann_ret = (float(eq_5m[-1]) - 1.0) * (365.0 / days) * 100.0
    calmar = ann_ret / max(abs(dd_5m), 0.1)

    s_btc = pd.Series(btc_5m.astype(np.float64), index=s_eq.index)
    d_btc = s_btc.resample("1D").last().pct_change().dropna()
    jdf = pd.concat([d_pnl.rename("p"), d_btc.rename("b")], axis=1).dropna()
    btc_corr = float(jdf["p"].corr(jdf["b"])) if len(jdf) > 5 and jdf["p"].std() > 1e-12 else 0.0

    m_eq = s_eq.resample("ME").last().dropna()
    m_ret = m_eq.diff().fillna(m_eq.iloc[0] - 1.0)
    m_pos = int((m_ret > 0).sum())
    if len(m_ret) > 4:
        top2_m = set(m_ret.nlargest(2).index.strftime("%Y-%m"))
        d_wo2 = d_pnl[~d_pnl.index.strftime("%Y-%m").isin(top2_m)].to_numpy(dtype=np.float64)
        pf_wo2 = profit_factor(d_wo2)
    else:
        pf_wo2 = profit_factor(d_arr)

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
        "net_pct": round((float(eq_5m[-1]) - 1.0) * 100.0, 1),
        "dPF": round(profit_factor(d_arr), 2),
        "wo2": round(pf_wo2, 2),
        "H1": round(profit_factor(d_h1), 2) if len(d_h1) else 0.0,
        "H2": round(profit_factor(d_h2), 2) if len(d_h2) else 0.0,
        "SR": round(newey_west_sharpe(d_arr), 2),
        "sH1": round(newey_west_sharpe(d_h1), 2) if len(d_h1) else 0.0,
        "sH2": round(newey_west_sharpe(d_h2), 2) if len(d_h2) else 0.0,
        "DD5m": round(dd_5m, 2),
        "calmar": round(calmar, 2),
        "M_pos": f"{m_pos}/{len(m_ret)}",
        "BTCr": round(btc_corr, 3),
        "monthly_mtm": monthly_mtm,
    }
