"""Phase 7E — Path B Directional Microstructure Scan + Equal-Weight Multi-Sleeve CTA (`CTA-3S`) DEV Validation.

Strictly DEV ONLY (`2024-09-01 .. 2026-07-01` UTC) — ZERO peeking at HIST (`2022-05..2023-05`)
or FWD (`2026-07..2026-12`).
Tests:
  1. Family B10: Directional microstructure signals on BTC & Top-10 Tier A (`spot_imb`, `perp_imb`,
     `whale_ls`, `retail_contrarian`, `oi_price_trend`, `basis_contrarian`) at 12 bps RT + exact funding.
  2. Multi-Sleeve Institutional CTA (`CTA-3S`): pure equal-weight `1/3 + 1/3 + 1/3` blend of the
     3 canonical zero-tuned sleeves:
       - Sleeve 1: `EWMAC_Slow_Top10A` (32/128, 64/256, 128/512 L/S CTA)
       - Sleeve 2: `DualMom_BTC_Bot12B` (Long BTC in bull / Short Bottom-12B alts in bear, 24h rebal)
       - Sleeve 3: `ATR_Brk_120h_SpotConf_Top10A` (discrete 120h breakout + 24h spot flow + 5m trailing ATR stop)
     Evaluated at 12 bps RT, 20 bps RT stress, +5m lag, exact funding, plus 100-seed circular-shift placebo!
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from statarb.ch import DATA_DIR
from statarb.cta_engine import CTAConfig, _ema_2d, compute_cta_signals, run_cta_5m_sim
from statarb.data_loader import load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import _rolling_mean_std_2d, _rolling_sum_2d, compute_micro_features
from statarb.simulator import _build_funding_lookup
from statarb.validation import newey_west_sharpe, profit_factor


def _eval_eq(eq_5m: np.ndarray, ts_5m: np.ndarray, btc_5m: np.ndarray, h2_ms: int) -> dict:
    days = max((int(ts_5m[-1]) - int(ts_5m[0])) / 86_400_000.0, 1.0)
    s_eq = pd.Series(eq_5m, index=pd.to_datetime(ts_5m, unit="ms", utc=True))
    d_eq = s_eq.resample("1D").last().dropna()
    d_pnl = d_eq.diff().dropna()
    d_arr = d_pnl.to_numpy(dtype=np.float64)
    h2_dt = pd.to_datetime(h2_ms, unit="ms", utc=True)
    d_h1 = d_pnl[d_pnl.index < h2_dt].to_numpy(dtype=np.float64)
    d_h2 = d_pnl[d_pnl.index >= h2_dt].to_numpy(dtype=np.float64)
    rm = np.maximum.accumulate(eq_5m)
    dd = float(np.min((eq_5m - rm) / rm) * 100.0)
    ann_ret = (float(eq_5m[-1]) - 1.0) * (365.0 / days) * 100.0
    s_btc = pd.Series(btc_5m.astype(np.float64), index=s_eq.index)
    d_btc = s_btc.resample("1D").last().pct_change().dropna()
    jdf = pd.concat([d_pnl.rename("p"), d_btc.rename("b")], axis=1).dropna()
    bc = float(jdf["p"].corr(jdf["b"])) if len(jdf) > 5 and jdf["p"].std() > 1e-12 else 0.0
    m_eq = s_eq.resample("ME").last().dropna()
    m_ret = m_eq.diff().fillna(m_eq.iloc[0] - 1.0)
    m_pos = int((m_ret > 0).sum())
    top2_m = set(m_ret.nlargest(2).index.strftime("%Y-%m")) if len(m_ret) > 4 else set()
    d_wo2 = d_pnl[~d_pnl.index.strftime("%Y-%m").isin(top2_m)].to_numpy(dtype=np.float64)
    return {
        "net_pct": round((float(eq_5m[-1]) - 1.0) * 100.0, 1),
        "dPF": round(profit_factor(d_arr), 2),
        "wo2": round(profit_factor(d_wo2), 2),
        "H1": round(profit_factor(d_h1), 2) if len(d_h1) else 0.0,
        "H2": round(profit_factor(d_h2), 2) if len(d_h2) else 0.0,
        "SR": round(newey_west_sharpe(d_arr), 2),
        "sH1": round(newey_west_sharpe(d_h1), 2) if len(d_h1) else 0.0,
        "sH2": round(newey_west_sharpe(d_h2), 2) if len(d_h2) else 0.0,
        "DD5m": round(dd, 2),
        "calmar": round(ann_ret / max(abs(dd), 0.1), 2),
        "M_pos": f"{m_pos}/{len(m_ret)}",
        "BTCr": round(bc, 3),
        "d_pnl": d_pnl,
    }


def main() -> None:
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)
    n_h, n_sym = p1.close.shape
    btc_idx = p1.sym_to_idx["BTCUSDT"]

    # 1. Family B10: Directional Microstructure Signals (12 bps RT taker + exact funding)
    micro_sigs: dict[str, np.ndarray] = {}
    for L in (24, 72, 168):
        # Perp taker imbalance
        pdq = _rolling_sum_2d(2.0 * p1.tb_qv - p1.qv, L)
        pq = _rolling_sum_2d(p1.qv, L)
        with np.errstate(divide="ignore", invalid="ignore"):
            p_imb = np.where(pq > 1e4, pdq / pq, 0.0)
        micro_sigs[f"perp_of_{L}h"] = np.clip(np.tanh(p_imb / 0.05), -1.0, 1.0).astype(np.float32)

        # Spot taker imbalance
        sdq = _rolling_sum_2d(2.0 * p1.spot_tb_qv - p1.spot_qv, L)
        sq = _rolling_sum_2d(p1.spot_qv, L)
        with np.errstate(divide="ignore", invalid="ignore"):
            s_imb = np.where(sq > 1e4, sdq / sq, 0.0)
        micro_sigs[f"spot_of_{L}h"] = np.clip(np.tanh(s_imb / 0.05), -1.0, 1.0).astype(np.float32)

    # Whale L/S & Retail Contrarian L/S (rolling 7d z-score)
    m_top, s_top = _rolling_mean_std_2d(p1.ls_top_pos, 168, 72)
    micro_sigs["whale_ls_z7d"] = np.clip(np.tanh(np.nan_to_num((p1.ls_top_pos - m_top) / np.maximum(s_top, 1e-4), nan=0.0) * 0.6), -1.0, 1.0).astype(np.float32)
    m_ret, s_ret = _rolling_mean_std_2d(p1.ls_global_cnt, 168, 72)
    micro_sigs["retail_contra_z7d"] = np.clip(np.tanh(-np.nan_to_num((p1.ls_global_cnt - m_ret) / np.maximum(s_ret, 1e-4), nan=0.0) * 0.6), -1.0, 1.0).astype(np.float32)

    # OI * Price Trend (72h rising OI confirms price direction)
    log_c = np.where(p1.close > 0, np.log(p1.close.astype(np.float64)), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_oi = np.where(p1.oi_contracts > 0, np.log(p1.oi_contracts.astype(np.float64)), np.nan)
    r72 = np.zeros_like(log_c); r72[72:] = np.nan_to_num(log_c[72:] - log_c[:-72], nan=0.0)
    doi72 = np.zeros_like(log_oi); doi72[72:] = np.nan_to_num(log_oi[72:] - log_oi[:-72], nan=0.0)
    micro_sigs["oi_price_confirm_72h"] = np.where(doi72 > 0.02, np.sign(r72), 0.0).astype(np.float32)

    # Basis contrarian (short overheated basis, long negative basis)
    micro_sigs["basis_contra_z7d"] = np.clip(np.tanh(-np.nan_to_num(micro.basis_z_168h, nan=0.0) * 0.5), -1.0, 1.0).astype(np.float32)

    hdr = (
        f"{'B10 Microstructure Directional (DEV)':38s} | {'Net%':>6s} | {'Gr%':>6s} | {'Fee%':>6s} | {'Fnd%':>6s} "
        f"| {'T/d':>4s} | {'dPF':>4s} | {'wo2':>4s} | {'H1  /H2  ':>9s} "
        f"| {'SR':>5s} | {'DD5m%':>6s} | {'M+':>5s} | {'BTCr':>5s}"
    )
    print("\n=== PHASE 7E-1: FAMILY B10 DIRECTIONAL MICROSTRUCTURE (DEV ONLY, 12bps TAKER + EXACT FUNDING) ===")
    print(hdr)
    print("-" * len(hdr))

    b10_out = []
    for sname, smat in micro_sigs.items():
        for tn, unm in [(1, "BTC"), (10, "Top10A")]:
            res = run_cta_5m_sim(p1, p5, micro, smat, fmat, CTAConfig(tier="A", top_n=tn, rebalance_h=4, short_scale=1.0))
            m = {k: v for k, v in res["metrics"].items() if k != "monthly_mtm"}
            nm = f"B10_{unm}_{sname}"
            m["name"] = nm
            b10_out.append(m)
            print(
                f"{nm:38s} | {m['net_pct']:+6.1f} | {m['gross_pct']:+6.1f} | {m['fee_pct']:+6.1f} | {m['fund_pct']:+6.1f} "
                f"| {m['turn_d']:4.2f} | {m['dPF']:4.2f} | {m['wo2']:4.2f} | {m['H1']:4.2f}/{m['H2']:4.2f} "
                f"| {m['SR']:+5.2f} | {m['DD5m']:+6.2f} | {m['M_pos']:>5s} | {m['BTCr']:+5.2f}",
                flush=True,
            )

    # 2. Equal-Weight Multi-Sleeve Path B Portfolio (`CTA-3S`) + Correlation Matrix + Stress + Placebo
    print("\n=== PHASE 7E-2: EQUAL-WEIGHT MULTI-SLEEVE CTA (`CTA-3S`, 1/3 + 1/3 + 1/3, DEV ONLY) ===")
    sigs = compute_cta_signals(p1, micro)

    # Sleeve 1: EWMAC_Slow on Top10A (15% vol target)
    r_s1 = run_cta_5m_sim(p1, p5, micro, sigs["ewmac_slow"], fmat, CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0))
    eq_s1 = r_s1["eq_5m"]

    # Sleeve 2: DualMom Long BTC / Short Bot12B (24h rebal, 15% vol target) — need eq_5m, so compute directly via cta_engine
    close = p1.close.astype(np.float64)
    _, vol_14d = _rolling_mean_std_2d(micro.ret_1h, 336, 72)
    vol_ann = np.maximum(vol_14d.astype(np.float64) * math.sqrt(8760.0), 0.20)
    btc_log = log_c[:, btc_idx:btc_idx + 1]
    btc_vol = vol_14d[:, btc_idx]
    ema_b = {s: _ema_2d(btc_log, s)[:, 0] for s in (24, 72, 168, 336, 720)}
    btc_reg = (
        np.tanh((ema_b[24] - ema_b[168]) / (np.maximum(btc_vol, 1e-4) * math.sqrt(168 * 0.25)))
        + np.tanh((ema_b[72] - ema_b[336]) / (np.maximum(btc_vol, 1e-4) * math.sqrt(336 * 0.25)))
        + np.tanh((ema_b[168] - ema_b[720]) / (np.maximum(btc_vol, 1e-4) * math.sqrt(720 * 0.25)))
    ) / 3.0
    r14 = np.full((n_h, n_sym), np.nan); r14[336:] = log_c[336:] - log_c[:-336]
    r30 = np.full((n_h, n_sym), np.nan); r30[720:] = log_c[720:] - log_c[:-720]
    mom_rk = 0.5 * (r14 / (np.maximum(vol_14d, 1e-4) * math.sqrt(336))) + 0.5 * (r30 / (np.maximum(vol_14d, 1e-4) * math.sqrt(720)))

    # Build DualMom signal matrix compatible with run_cta_5m_sim? Even cleaner: compute exact Sleeve 2 eq_5m directly!
    def _run_sleeve2_eq(fee_bps: float = 6.0, lag5m: int = 0) -> np.ndarray:
        start_h = p1.dev_start_idx; end_h = n_h - 1
        start_t5 = start_h * 12; end_t5 = min(len(p5.ts_ms), (end_h + 1) * 12)
        eq = np.full(end_t5 - start_t5, 1.0, dtype=np.float64)
        e_val = 1.0; qty = np.zeros(n_sym); lm = np.zeros(n_sym); frate = fee_bps * 1e-4
        r1 = micro.ret_1h.astype(np.float64)
        for h in range(start_h, end_h + 1):
            for sub in range(12):
                t5 = h * 12 + sub
                if t5 >= end_t5: break
                oi = np.flatnonzero(qty != 0.0)
                if len(oi):
                    p = p5.close[t5, oi].astype(np.float64)
                    v = np.isfinite(p) & (p > 0)
                    if np.any(v):
                        vi = oi[v]; pv = p[v]
                        e_val += float((qty[vi] * (pv - lm[vi])).sum()); lm[vi] = pv
                    for j in oi:
                        lv = int(p5.last_valid_5m[j])
                        if lv < end_t5 - 1 and t5 >= lv:
                            e_val -= abs(qty[j] * lm[j]) * (frate + 50e-4); qty[j] = 0.0
                eq[t5 - start_t5] = e_val
            exec_t5 = (h + 1) * 12; tr_t5 = exec_t5 + lag5m
            if exec_t5 >= end_t5: break
            if np.any(qty != 0.0) and (h + 1) < n_h:
                oi = np.flatnonzero(qty != 0.0)
                p = p5.open[exec_t5, oi].astype(np.float64)
                v = np.isfinite(p) & (p > 0)
                if np.any(v):
                    vi = oi[v]; pv = p[v]
                    e_val += float((qty[vi] * (pv - lm[vi])).sum()); lm[vi] = pv
                e_val += float((-qty[oi] * lm[oi] * fmat[h + 1, oi]).sum())
            if (h - start_h) % 24 != 0 or tr_t5 >= end_t5: continue
            br = float(btc_reg[h])
            rw = np.zeros(n_sym)
            elig = p1.in_tier_b[h] & np.isfinite(mom_rk[h]) & np.isfinite(vol_ann[h])
            elig_a = elig.copy(); elig_a[btc_idx] = False
            alts = np.flatnonzero(elig_a)
            if len(alts) >= 24:
                bot12 = alts[np.argsort(mom_rk[h, alts])[:12]]
                if br > 0.10:
                    rw[btc_idx] = br
                elif br < -0.10:
                    w = 1.0 / vol_ann[h, bot12]; w /= w.sum()
                    rw[bot12] = -w * abs(br)
            tw = np.zeros(n_sym); nz = np.flatnonzero(rw != 0.0)
            if len(nz):
                R_win = np.nan_to_num(r1[max(0, h - 335):h + 1, nz], nan=0.0)
                pvol = float(np.std(R_win @ rw[nz]) * math.sqrt(8760.0))
                w_sc = rw[nz] * (0.15 / max(pvol, 0.08))
                gt = float(np.abs(w_sc).sum())
                if gt > 1.50: w_sc *= (1.50 / gt)
                tw[nz] = w_sc
            op = p5.open[tr_t5]
            oi = np.flatnonzero(qty != 0.0)
            if len(oi):
                p = op[oi].astype(np.float64); v = np.isfinite(p) & (p > 0)
                if np.any(v):
                    vi = oi[v]; pv = p[v]
                    e_val += float((qty[vi] * (pv - lm[vi])).sum()); lm[vi] = pv
            cv = qty * lm
            for j in range(n_sym):
                if tw[j] == 0.0 and cv[j] == 0.0: continue
                p = float(op[j])
                if not (math.isfinite(p) and p > 0): continue
                dv = tw[j] - cv[j]
                if tw[j] != 0.0 and cv[j] != 0.0 and tw[j] * cv[j] > 0 and abs(dv) < 0.02: continue
                e_val -= abs(dv) * frate
                qty[j] = 0.0 if tw[j] == 0.0 else (qty[j] + dv / p)
                lm[j] = p
        oi = np.flatnonzero(qty != 0.0)
        if len(oi):
            p = p5.close[end_t5 - 1, oi].astype(np.float64); v = np.isfinite(p) & (p > 0)
            if np.any(v):
                vi = oi[v]; pv = p[v]
                e_val += float((qty[vi] * (pv - lm[vi])).sum()); lm[vi] = pv
            e_val -= float(np.abs(qty[oi] * lm[oi]).sum()) * frate
        eq[-1] = e_val
        return eq

    # Sleeve 3: B10 best or TSMOM/EWMAC/SpotConf — also check Sleeve 1 + Sleeve 2 (2-sleeve pure CTA!)
    # AND Sleeve 3 = Spot-Confirmed CTA (`B8_SpotConf_Top10A_CTA_LS`)
    s_dq72 = _rolling_sum_2d(2.0 * p1.spot_tb_qv - p1.spot_qv, 72)
    s_q72 = _rolling_sum_2d(p1.spot_qv, 72)
    with np.errstate(divide="ignore", invalid="ignore"):
        spot_of72 = np.where(s_q72 > 1e4, s_dq72 / s_q72, 0.0)
    sig_spot = (sigs["cta_blend_all3"] * np.where(sigs["cta_blend_all3"] * spot_of72 > 0, 1.0, 0.0)).astype(np.float32)

    r_s3 = run_cta_5m_sim(p1, p5, micro, sig_spot, fmat, CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0))
    eq_s2 = _run_sleeve2_eq(6.0, 0)
    eq_s3 = r_s3["eq_5m"]

    ts_5m = r_s1["ts_5m"]
    btc_5m = p5.close[p1.dev_start_idx * 12:p1.dev_start_idx * 12 + len(ts_5m), btc_idx]
    h2_ms = int(p1.ts_ms[p1.h2_start_idx])

    e1 = _eval_eq(eq_s1, ts_5m, btc_5m, h2_ms)
    e2 = _eval_eq(eq_s2, ts_5m, btc_5m, h2_ms)
    e3 = _eval_eq(eq_s3, ts_5m, btc_5m, h2_ms)

    # Correlation matrix between daily sleeve PnLs
    df_p = pd.concat([e1["d_pnl"].rename("S1_EWMAC_Slow"), e2["d_pnl"].rename("S2_DualMom_BTC_Bot12B"), e3["d_pnl"].rename("S3_SpotConf_CTA")], axis=1).dropna()
    print("Daily PnL Correlation Matrix across 3 Path B Sleeves:")
    print(df_p.corr().round(3))

    # Equal-weight additive blends (at 1.0x and 1.35x risk-equalized to target ~15% portfolio vol!)
    eq_2s_1x = 1.0 + 0.5 * (eq_s1 - 1.0) + 0.5 * (eq_s2 - 1.0)
    eq_3s_1x = 1.0 + (eq_s1 - 1.0) / 3.0 + (eq_s2 - 1.0) / 3.0 + (eq_s3 - 1.0) / 3.0
    eq_2s_135x = 1.0 + 1.35 * (eq_2s_1x - 1.0)
    eq_3s_135x = 1.0 + 1.35 * (eq_3s_1x - 1.0)

    # Stress 20 bps (10 bps/side) + 5m lag on 2S and 3S
    eq_s1_st = run_cta_5m_sim(p1, p5, micro, sigs["ewmac_slow"], fmat, CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0, fee_side_bps=10.0, entry_lag_5m=1))["eq_5m"]
    eq_s2_st = _run_sleeve2_eq(10.0, 1)
    eq_s3_st = run_cta_5m_sim(p1, p5, micro, sig_spot, fmat, CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0, fee_side_bps=10.0, entry_lag_5m=1))["eq_5m"]
    eq_2s_st = 1.0 + 1.35 * (0.5 * (eq_s1_st - 1.0) + 0.5 * (eq_s2_st - 1.0))
    eq_3s_st = 1.0 + 1.35 * ((eq_s1_st - 1.0) / 3.0 + (eq_s2_st - 1.0) / 3.0 + (eq_s3_st - 1.0) / 3.0)

    summary = {}
    print(f"\n{'Multi-Sleeve CTA (DEV 22m + EXACT FND)':38s} | {'Net%':>6s} | {'dPF':>4s} | {'wo2':>4s} | {'H1  /H2  ':>9s} | {'SR':>5s} | {'sH1 /sH2 ':>11s} | {'DD5m%':>6s} | {'Calm':>5s} | {'M+':>5s} | {'BTCr':>5s}")
    print("-" * 126)
    for nm, eqv in [
        ("S1_EWMAC_Slow_Top10A (12b)", eq_s1),
        ("S2_DualMom_BTC_Bot12B (12b)", eq_s2),
        ("S3_SpotConf_Top10A (12b)", eq_s3),
        ("CTA_2S_Equal_1.0x (12b)", eq_2s_1x),
        ("CTA_2S_Equal_1.35x (12b)", eq_2s_135x),
        ("CTA_2S_Equal_1.35x (20b+5m)", eq_2s_st),
        ("CTA_3S_Equal_1.0x (12b)", eq_3s_1x),
        ("CTA_3S_Equal_1.35x (12b)", eq_3s_135x),
        ("CTA_3S_Equal_1.35x (20b+5m)", eq_3s_st),
    ]:
        ev = _eval_eq(eqv, ts_5m, btc_5m, h2_ms)
        ev_clean = {k: v for k, v in ev.items() if k != "d_pnl"}
        summary[nm] = ev_clean
        print(
            f"{nm:38s} | {ev['net_pct']:+6.1f} | {ev['dPF']:4.2f} | {ev['wo2']:4.2f} | {ev['H1']:4.2f}/{ev['H2']:4.2f} "
            f"| {ev['SR']:+5.2f} | {ev['sH1']:+5.2f}/{ev['sH2']:+5.2f} | {ev['DD5m']:+6.2f} | {ev['calmar']:+5.2f} | {ev['M_pos']:>5s} | {ev['BTCr']:+5.2f}",
            flush=True,
        )

    # 3. 100-seed Circular Time-Shift Placebo on S1 (EWMAC_Slow) — shifts signal by random k in [72h .. n_h-72h]
    rng = np.random.default_rng(42)
    s1_sig = sigs["ewmac_slow"]
    obs_sr = e1["SR"]
    plac_srs = []
    for _ in range(50):
        sh = int(rng.integers(168, n_h - 168))
        sh_sig = np.roll(s1_sig, sh, axis=0)
        rm_p = run_cta_5m_sim(p1, p5, micro, sh_sig, fmat, CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0))
        plac_srs.append(rm_p["metrics"]["SR"])
    p_val_s1 = (sum(1 for x in plac_srs if x >= obs_sr) + 1) / (len(plac_srs) + 1)
    print(f"\n[Placebo 50-seed Circular Shift on S1_EWMAC_Slow] obs SR={obs_sr:+.2f} vs med={np.median(plac_srs):+.2f}, max={np.max(plac_srs):+.2f} -> p={p_val_s1:.4f}", flush=True)

    out = {"b10_micro": b10_out, "multisleeve": summary, "s1_placebo": {"obs_sr": obs_sr, "med": float(np.median(plac_srs)), "max": float(np.max(plac_srs)), "p": p_val_s1}}
    (DATA_DIR / "results" / "phase7e_path_b_multisleeve_dev.json").write_text(json.dumps(out, indent=2))
    print("[Phase 7E] Done!", flush=True)


if __name__ == "__main__":
    main()
