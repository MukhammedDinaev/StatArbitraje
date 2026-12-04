"""Phase 7B — Path B: Multi-Asset Directional CTA / Trend-Following / Breakout Scan (DEV ONLY `2024-09..2026-06`).

Strictly zero peeking at HIST (`2022-05..2023-05`) or FWD (`2026-07..2026-12`).
Tests 5 canonical institutional directional families under standard Binance Taker fees
(`6 bps/side` = `12 bps` RT) + exact historical `binance.funding_rate` + causal portfolio vol targeting
(`target_vol_ann = 0.15`, hard target `5m MTM Max DD <= 15%`), benchmarked directly against:
  - Raw BTC Buy-and-Hold
  - Vol-Targeted BTC Buy-and-Hold (same 15% vol target, 6 bps fee, exact funding)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from statarb.ch import DATA_DIR
from statarb.cta_engine import CTAConfig, compute_cta_signals, run_cta_5m_sim
from statarb.data_loader import load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.simulator import _build_funding_lookup
from statarb.validation import newey_west_sharpe, profit_factor


def _fmt_row(name: str, m: dict) -> str:
    return (
        f"{name:38s} | {m['net_pct']:+6.1f} | {m['gross_pct']:+6.1f} | {m['fee_pct']:+6.1f} | {m['fund_pct']:+6.1f} "
        f"| {m['turn_d']:4.2f} | {m['avg_gross']:4.2f} | {m['avg_net']:+5.2f} "
        f"| {m['dPF']:4.2f} | {m['wo2']:4.2f} | {m['H1']:4.2f}/{m['H2']:4.2f} "
        f"| {m['SR']:+5.2f} | {m['DD5m']:+6.2f} | {m['calmar']:+5.2f} | {m['M_pos']:>5s} | {m['BTCr']:+5.2f}"
    )


def main() -> None:
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)
    sigs = compute_cta_signals(p1, micro)

    hdr = (
        f"{'Path B CTA Candidate (DEV 22m 12b+F)':38s} | {'Net%':>6s} | {'Gr%':>6s} | {'Fee%':>6s} | {'Fnd%':>6s} "
        f"| {'T/d':>4s} | {'AvgG':>4s} | {'AvgN':>5s} "
        f"| {'dPF':>4s} | {'wo2':>4s} | {'H1  /H2  ':>9s} "
        f"| {'SR':>5s} | {'DD5m%':>6s} | {'Calm':>5s} | {'M+':>5s} | {'BTCr':>5s}"
    )

    print("\n=== PHASE 7B: PATH B DIRECTIONAL CTA / TREND / BREAKOUT SCAN (DEV ONLY, 12bps TAKER + EXACT FUNDING) ===")
    print(hdr)
    print("-" * len(hdr))

    results = []

    # 0. Benchmarks: Raw BTC Buy-and-Hold + Vol-Targeted BTC + Vol-Targeted Top10 Always-Long
    btc_idx = p1.sym_to_idx["BTCUSDT"]
    start_t5 = p1.dev_start_idx * 12
    btc_p = p5.close[start_t5:, btc_idx].astype(np.float64)
    btc_eq = btc_p / btc_p[0]
    s_btc = pd.Series(btc_eq, index=pd.to_datetime(p5.ts_ms[start_t5:], unit="ms", utc=True))
    d_btc = s_btc.resample("1D").last().pct_change().dropna()
    h2_dt = pd.to_datetime(int(p1.ts_ms[p1.h2_start_idx]), unit="ms", utc=True)
    rm = np.maximum.accumulate(btc_eq)
    dd_btc = float(np.min((btc_eq - rm) / rm) * 100.0)
    m_btc = s_btc.resample("ME").last().pct_change().dropna()
    print(
        f"{'BENCH_BTC_BuyAndHold (unlevered)':38s} | {(btc_eq[-1]-1)*100:+6.1f} | {(btc_eq[-1]-1)*100:+6.1f} |   +0.0 |   +0.0 "
        f"| 0.00 | 1.00 | +1.00 | {profit_factor(d_btc.to_numpy()):4.2f} |   -- "
        f"| {profit_factor(d_btc[d_btc.index<h2_dt].to_numpy()):4.2f}/{profit_factor(d_btc[d_btc.index>=h2_dt].to_numpy()):4.2f} "
        f"| {newey_west_sharpe(d_btc.to_numpy()):+5.2f} | {dd_btc:+6.2f} |   --  | {int((m_btc>0).sum()):>2d}/{len(m_btc):<2d} | +1.00",
        flush=True,
    )

    bench_grid = [
        ("BENCH_VolTgt15_BTC_LongOnly",      "always_long", CTAConfig(tier="A", top_n=1,  rebalance_h=24, short_scale=0.0, target_vol_ann=0.15)),
        ("BENCH_VolTgt15_Top10A_LongOnly",   "always_long", CTAConfig(tier="A", top_n=10, rebalance_h=24, short_scale=0.0, target_vol_ann=0.15)),
    ]

    # 1. Core Signal Family Sweep on Causal Top-10 Tier A (Symmetric L/S, target_vol=15%, rebal=4h)
    sig_grid = [
        # Family B1: EWMAC
        ("B1_Top10A_ewmac_fast_LS",       "ewmac_fast",         CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        ("B1_Top10A_ewmac_med_LS",        "ewmac_med",          CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        ("B1_Top10A_ewmac_slow_LS",       "ewmac_slow",         CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        ("B1_Top10A_ewmac_all_LS",        "ewmac_all",          CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        # Family B2: Donchian Turtle Breakout
        ("B2_Top10A_donch_48_24_LS",      "donch_48_24",        CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        ("B2_Top10A_donch_120_60_LS",     "donch_120_60",       CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        ("B2_Top10A_donch_240_120_LS",    "donch_240_120",      CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        ("B2_Top10A_donch_480_240_LS",    "donch_480_240",      CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        ("B2_Top10A_donch_ens_LS",        "donch_ens",          CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        # Family B3: Time-Series Momentum (TSMOM)
        ("B3_Top10A_tsmom_24h_LS",        "tsmom_24h",          CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        ("B3_Top10A_tsmom_72h_LS",        "tsmom_72h",          CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        ("B3_Top10A_tsmom_168h_LS",       "tsmom_168h",         CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        ("B3_Top10A_tsmom_336h_LS",       "tsmom_336h",         CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        ("B3_Top10A_tsmom_720h_LS",       "tsmom_720h",         CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        ("B3_Top10A_tsmom_ens_LS",        "tsmom_ens",          CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        # Family B4: Flow-Confirmed Trend & Blends
        ("B4_Top10A_trend_of_confirm_LS", "trend_of_confirm",   CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        ("B4_Top10A_cta_ew_donch_LS",     "cta_blend_ew_donch", CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        ("B4_Top10A_cta_all3_LS",         "cta_blend_all3",     CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        # Family B5: Breadth-Gated Regime & Vol Breakout
        ("B5_Top10A_breadth_gated_LS",    "cta_breadth_gated",  CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        ("B5_Top10A_keltner_64h_LS",      "keltner_64h",        CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
        ("B5_Top10A_vol_exp_brk_LS",      "vol_exp_brk",        CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0)),
    ]

    # 2. Universe & Short-Scale & Cadence Variations on Canonical Blends (BTC, Top5, Top20, All A, All B; LS vs LongOnly)
    struct_grid = [
        ("U_BTC_ewmac_med_LS",            "ewmac_med",          CTAConfig(tier="A", top_n=1,  rebalance_h=4, short_scale=1.0)),
        ("U_BTC_donch_ens_LS",            "donch_ens",          CTAConfig(tier="A", top_n=1,  rebalance_h=4, short_scale=1.0)),
        ("U_BTC_cta_all3_LS",             "cta_blend_all3",     CTAConfig(tier="A", top_n=1,  rebalance_h=4, short_scale=1.0)),
        ("U_BTC_cta_all3_LO",             "cta_blend_all3",     CTAConfig(tier="A", top_n=1,  rebalance_h=4, short_scale=0.0)),
        ("U_Top5A_cta_all3_LS",           "cta_blend_all3",     CTAConfig(tier="A", top_n=5,  rebalance_h=4, short_scale=1.0)),
        ("U_Top20A_cta_all3_LS",          "cta_blend_all3",     CTAConfig(tier="A", top_n=20, rebalance_h=4, short_scale=1.0)),
        ("U_AllA_cta_all3_LS",            "cta_blend_all3",     CTAConfig(tier="A", top_n=0,  rebalance_h=4, short_scale=1.0)),
        ("U_AllB_cta_all3_LS",            "cta_blend_all3",     CTAConfig(tier="B", top_n=0,  rebalance_h=4, short_scale=1.0)),
        ("U_AllA_donch_ens_LS",           "donch_ens",          CTAConfig(tier="A", top_n=0,  rebalance_h=4, short_scale=1.0)),
        ("U_AllB_donch_ens_LS",           "donch_ens",          CTAConfig(tier="B", top_n=0,  rebalance_h=4, short_scale=1.0)),
        ("U_AllA_ewmac_med_LS",           "ewmac_med",          CTAConfig(tier="A", top_n=0,  rebalance_h=4, short_scale=1.0)),
        ("U_AllB_ewmac_med_LS",           "ewmac_med",          CTAConfig(tier="B", top_n=0,  rebalance_h=4, short_scale=1.0)),
        ("U_Top10A_cta_all3_HalfS",       "cta_blend_all3",     CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=0.5)),
        ("U_Top10A_cta_all3_LO",          "cta_blend_all3",     CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=0.0)),
        ("U_AllA_cta_all3_LO",            "cta_blend_all3",     CTAConfig(tier="A", top_n=0,  rebalance_h=4, short_scale=0.0)),
        ("U_AllA_cta_all3_HalfS",         "cta_blend_all3",     CTAConfig(tier="A", top_n=0,  rebalance_h=4, short_scale=0.5)),
        ("U_AllB_cta_all3_LO",            "cta_blend_all3",     CTAConfig(tier="B", top_n=0,  rebalance_h=4, short_scale=0.0)),
        ("U_Top10A_cta_all3_R1h_LS",      "cta_blend_all3",     CTAConfig(tier="A", top_n=10, rebalance_h=1, short_scale=1.0)),
        ("U_Top10A_cta_all3_R24h_LS",     "cta_blend_all3",     CTAConfig(tier="A", top_n=10, rebalance_h=24, short_scale=1.0)),
        ("U_AllA_breadth_LS",             "cta_breadth_gated",  CTAConfig(tier="A", top_n=0,  rebalance_h=4, short_scale=1.0)),
        ("U_AllB_breadth_LS",             "cta_breadth_gated",  CTAConfig(tier="B", top_n=0,  rebalance_h=4, short_scale=1.0)),
        ("U_AllA_trend_of_LS",            "trend_of_confirm",   CTAConfig(tier="A", top_n=0,  rebalance_h=4, short_scale=1.0)),
        ("U_AllB_trend_of_LS",            "trend_of_confirm",   CTAConfig(tier="B", top_n=0,  rebalance_h=4, short_scale=1.0)),
    ]

    for nm, sname, cfg in bench_grid + sig_grid + struct_grid:
        res = run_cta_5m_sim(p1, p5, micro, sigs[sname], fmat, cfg)
        m = {k: v for k, v in res["metrics"].items() if k != "monthly_mtm"}
        m["name"] = nm
        m["signal"] = sname
        results.append(m)
        print(_fmt_row(nm, m), flush=True)

    out_path = DATA_DIR / "results" / "phase7b_path_b_cta_dev.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[Phase 7B] Saved {len(results)} DEV runs to {out_path}", flush=True)


if __name__ == "__main__":
    main()
