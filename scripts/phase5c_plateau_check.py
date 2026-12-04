"""Phase 5C-Pre: Smoothness & Multi-Scale Plateau Verification of the 3-Pillar Equal-Weight
Cross-Sectional Stat-Arb Strategy (`Orderflow + Low-Idio-Vol + Residual Momentum IR`)
STRICTLY ON DEV ONLY (2024-09 .. 2026-06).

Verifies that every pillar sits in the center of a wide, smooth horizon plateau (not a lucky peak)
across both Tier B ($10M+) and Tier A ($25M+), with 24 bps + EXACT historical funding.
"""
from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np

from statarb.ch import DATA_DIR
from statarb.data_loader import load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import _rolling_mean_std_2d, _rolling_sum_2d, compute_micro_features
from statarb.simulator import _build_funding_lookup
from statarb.xs_engine import (
    XSPortfolioConfig,
    _cs_rank_z,
    compute_causal_btc_betas_1h,
    run_xs_portfolio_sim,
)


def blend_eq(mats: list[np.ndarray], mask: np.ndarray) -> np.ndarray:
    zs = [_cs_rank_z(m, mask) for m in mats]
    st = np.stack(zs, axis=0)
    with np.errstate(invalid="ignore"):
        cnt = np.isfinite(st).sum(axis=0)
        out = np.where(cnt == len(mats), np.nansum(st, axis=0) / len(mats), np.nan)
    return out.astype(np.float32)


def main():
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)
    betas = compute_causal_btc_betas_1h(p1, micro, 504)
    n_h, n_sym = p1.close.shape
    btc_idx = p1.sym_to_idx["BTCUSDT"]

    # Build clean horizon families strictly causally
    r1 = micro.ret_1h.astype(np.float64)
    bb_lag = np.vstack([np.ones((1, n_sym)), betas[:-1].astype(np.float64)])
    resid_1h = r1 - bb_lag * np.nan_to_num(r1[:, btc_idx], nan=0.0)[:, None]
    cs_res = np.vstack([np.zeros((1, n_sym)), np.cumsum(np.nan_to_num(resid_1h, nan=0.0), axis=0)])

    perp_delta = (2.0 * p1.tb_qv.astype(np.float64) - p1.qv.astype(np.float64)).astype(np.float32)

    def make_of(L: int) -> np.ndarray:
        pdL = _rolling_sum_2d(perp_delta, L)
        pqL = _rolling_sum_2d(p1.qv, L)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(pqL > 1e3, pdL / pqL, np.nan).astype(np.float32)

    def make_lv(days: int) -> np.ndarray:
        L = days * 24
        _, rs = _rolling_mean_std_2d(resid_1h.astype(np.float32), L, L // 2)
        return (-np.log(np.maximum(rs.astype(np.float64), 1e-4))).astype(np.float32)

    def make_mo(days: int, skip: int = 24) -> np.ndarray:
        L = days * 24 - skip
        out = np.full((n_h, n_sym), np.nan, dtype=np.float64)
        idx = np.arange(L + skip, n_h)
        out[idx] = cs_res[idx + 1 - skip] - cs_res[idx + 1 - skip - L]
        _, rs = _rolling_mean_std_2d(resid_1h.astype(np.float32), 336, 120)
        return (out / (np.maximum(rs.astype(np.float64), 1e-4) * math.sqrt(L))).astype(np.float32)

    of_map = {L: make_of(L) for L in (72, 168, 240, 336, 504)}
    lv_map = {d: make_lv(d) for d in (7, 14, 21, 30)}
    mo_map = {d: make_mo(d, skip=24) for d in (14, 21, 30, 45)}

    mask_b = p1.in_tier_b.copy(); mask_b[:, btc_idx] = False
    mask_a = p1.in_tier_a.copy(); mask_a[:, btc_idx] = False

    # Multi-scale canonical pillars (averages neighboring horizons to kill single-window luck!)
    of_ms_b = blend_eq([of_map[168], of_map[336]], mask_b)
    lv_ms_b = blend_eq([lv_map[14], lv_map[21]], mask_b)
    mo_ms_b = blend_eq([mo_map[21], mo_map[30]], mask_b)

    of_ms_a = blend_eq([of_map[168], of_map[336]], mask_a)
    lv_ms_a = blend_eq([lv_map[14], lv_map[21]], mask_a)
    mo_ms_a = blend_eq([mo_map[21], mo_map[30]], mask_a)

    hdr = (
        f"{'Check (DEV 22m, 24bps + EXACT_F)':36s} | {'Net%':>6s} | {'Gr%':>6s} | {'Fee%':>5s} | {'Fnd%':>6s} "
        f"| {'T/d':>4s} | {'dPF':>4s} | {'wo2':>4s} | {'H1':>4s} | {'H2':>4s} | {'SR':>5s} | {'sH1':>5s} | {'sH2':>5s} "
        f"| {'DD5m%':>6s} | {'M+':>5s} | {'BTCr':>6s} | {'lPF':>4s}"
    )
    print(hdr); print("-" * len(hdr))

    base = XSPortfolioConfig(
        tier="B", k_side=10, buffer_mult=1.75, rebalance_h=24,
        weight_mode="inv_vol", beta_neutral=True, target_gross_leverage=1.0,
        min_trade_delta=0.015, fee_side_bps=6.0, use_exact_funding=True,
    )

    tests = [
        # 1. OF horizon sweep inside 3P (holding LV14 & MO30 fixed)
        ("OF_sweep_72h",    blend_eq([of_map[72],  lv_map[14], mo_map[30]], mask_b), base),
        ("OF_sweep_168h",   blend_eq([of_map[168], lv_map[14], mo_map[30]], mask_b), base),
        ("OF_sweep_240h",   blend_eq([of_map[240], lv_map[14], mo_map[30]], mask_b), base),
        ("OF_sweep_336h",   blend_eq([of_map[336], lv_map[14], mo_map[30]], mask_b), base),
        ("OF_sweep_504h",   blend_eq([of_map[504], lv_map[14], mo_map[30]], mask_b), base),
        # 2. LV horizon sweep inside 3P (holding OF336 & MO30 fixed)
        ("LV_sweep_7d",     blend_eq([of_map[336], lv_map[7],  mo_map[30]], mask_b), base),
        ("LV_sweep_14d",    blend_eq([of_map[336], lv_map[14], mo_map[30]], mask_b), base),
        ("LV_sweep_21d",    blend_eq([of_map[336], lv_map[21], mo_map[30]], mask_b), base),
        ("LV_sweep_30d",    blend_eq([of_map[336], lv_map[30], mo_map[30]], mask_b), base),
        # 3. MO horizon sweep inside 3P (holding OF336 & LV14 fixed)
        ("MO_sweep_14d",    blend_eq([of_map[336], lv_map[14], mo_map[14]], mask_b), base),
        ("MO_sweep_21d",    blend_eq([of_map[336], lv_map[14], mo_map[21]], mask_b), base),
        ("MO_sweep_30d",    blend_eq([of_map[336], lv_map[14], mo_map[30]], mask_b), base),
        ("MO_sweep_45d",    blend_eq([of_map[336], lv_map[14], mo_map[45]], mask_b), base),
        # 4. Multi-scale smoothed 3P (anti-single-window!) on Tier B & Tier A + execution variants
        ("MS_3P_TierB_24h_K10",          blend_eq([of_ms_b, lv_ms_b, mo_ms_b], mask_b), base),
        ("MS_3P_TierB_24h_K10_sh30",     blend_eq([of_ms_b, lv_ms_b, mo_ms_b], mask_b), replace(base, max_short_adverse_basis_bps=30.0)),
        ("MS_3P_TierB_24h_K12_sh30",     blend_eq([of_ms_b, lv_ms_b, mo_ms_b], mask_b), replace(base, k_side=12, max_short_adverse_basis_bps=30.0)),
        ("MS_3P_TierB_48h_K10_sh30",     blend_eq([of_ms_b, lv_ms_b, mo_ms_b], mask_b), replace(base, rebalance_h=48, max_short_adverse_basis_bps=30.0)),
        ("MS_3P_TierB_24h_K10_sh30_g08", blend_eq([of_ms_b, lv_ms_b, mo_ms_b], mask_b), replace(base, target_gross_leverage=0.80, max_short_adverse_basis_bps=30.0)),
        ("MS_3P_TierA_24h_K08",          blend_eq([of_ms_a, lv_ms_a, mo_ms_a], mask_a), replace(base, tier="A", k_side=8)),
        ("MS_3P_TierA_24h_K08_sh30",     blend_eq([of_ms_a, lv_ms_a, mo_ms_a], mask_a), replace(base, tier="A", k_side=8, max_short_adverse_basis_bps=30.0)),
        ("OF336_LV14_MO30_TierB_sh30",   blend_eq([of_map[336], lv_map[14], mo_map[30]], mask_b), replace(base, max_short_adverse_basis_bps=30.0)),
        ("OF336_LV14_MO30_TierB_48h",    blend_eq([of_map[336], lv_map[14], mo_map[30]], mask_b), replace(base, rebalance_h=48)),
        ("OF336_LV14_MO30_TierA_K08",    blend_eq([of_map[336], lv_map[14], mo_map[30]], mask_a), replace(base, tier="A", k_side=8)),
    ]

    out = []
    for nm, am, cf in tests:
        res = run_xs_portfolio_sim(p1, p5, micro, am, cf, betas_btc=betas, funding_mat=fmat)
        m = res["metrics"]; d = res["pnl_decomp"]
        out.append({"name": nm, **d, "daily_pf": m["daily_pf"], "daily_pf_wo2": m["daily_pf_wo2"],
                    "daily_pf_h1": m["daily_pf_h1"], "daily_pf_h2": m["daily_pf_h2"],
                    "sharpe_nw": m["sharpe_nw"], "sharpe_nw_h1": m["sharpe_nw_h1"], "sharpe_nw_h2": m["sharpe_nw_h2"],
                    "max_dd_5m_pct": m["max_dd_5m_pct"], "mtm_months_pos": m["mtm_months_pos"],
                    "btc_corr": m["btc_corr"], "leg_pf": m["pf"]})
        print(
            f"{nm:36s} | {d['net_pct']:+6.1f} | {d['gross_pct']:+6.1f} | {d['fee_pct']:+5.1f} | {d['funding_pct']:+6.1f} "
            f"| {d['avg_daily_turnover']:4.2f} | {m['daily_pf']:4.2f} | {m['daily_pf_wo2']:4.2f} | {m['daily_pf_h1']:4.2f} | {m['daily_pf_h2']:4.2f} "
            f"| {m['sharpe_nw']:+5.2f} | {m['sharpe_nw_h1']:+5.2f} | {m['sharpe_nw_h2']:+5.2f} "
            f"| {m['max_dd_5m_pct']:+6.2f} | {m['mtm_months_pos']:2d}/{m['mtm_months_total']:2d} | {m['btc_corr']:+6.3f} | {m['pf']:4.2f}",
            flush=True,
        )

    (DATA_DIR / "results" / "phase5c_plateau_check.json").write_text(json.dumps(out, indent=2))
    print(f"\n[Phase 5C-Pre] Saved {len(out)} runs", flush=True)


if __name__ == "__main__":
    main()
