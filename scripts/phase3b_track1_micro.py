"""Phase 3B: Track 1 (Cointegration Pairs) + Microstructure & Exit Ablations on DEV.

Verifies honestly whether adding Phase 3 microstructure filters, funding guard, and exit geometry
can lift classic cointegration pairs (`C7_A_clus_z32_std`, `C2_A_knn_z32_std`, `C9_B_knn_z35_std`)
anywhere near PF >= 1.50 after 24 bps taker fees.
"""
from __future__ import annotations

import json
from dataclasses import asdict, replace

from statarb.ch import DATA_DIR
from statarb.data_loader import (
    DEV_END_MS,
    DEV_H2_START_MS,
    DEV_START_MS,
    load_funding_rates,
    load_panel_1h,
    load_panel_5m,
)
from statarb.microstructure import compute_micro_features
from statarb.simulator import SimConfig, run_simulation
from statarb.validation import evaluate_backtest


def main():
    out_dir = DATA_DIR / "results"
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    btc_idx = p1.sym_to_idx["BTCUSDT"]
    btc_5m_close = p5.close[:, btc_idx]

    base_a = SimConfig(
        tier="A", formation_method="cluster_coint", hedge_mode="tls", use_btc_resid=True,
        use_mad_scale=False, z_entry=3.2, z_exit=0.3, z_stop=5.5, cost_floor_kappa=3.5,
        risk_per_trade_pct=0.60, max_concurrent_pairs=8,
    )
    _, _, _, fc_a = run_simulation(p1, p5, micro, base_a, return_formations=True)

    exps = [
        ("T1_A_base", base_a, False),
        ("T1_A_base_wFund", base_a, True),
        ("T1_A_veto_spot", replace(base_a, veto_spot_breakout=0.10), False),
        ("T1_A_veto_volshock2", replace(base_a, veto_vol_shock=2.0), False),
        ("T1_A_exit_volshock25", replace(base_a, exit_vol_shock=2.5), False),
        ("T1_A_exit_corr03", replace(base_a, exit_corr_drop=0.30), False),
        ("T1_A_exit_PH4", replace(base_a, exit_page_hinkley=4.0), False),
        ("T1_A_circuit_csd", replace(base_a, circuit_breaker_csd=True), False),
        ("T1_A_fund_guard15", replace(base_a, max_funding_adverse_bps=15.0), True),
        ("T1_A_combo_clean", replace(
            base_a, veto_spot_breakout=0.10, veto_vol_shock=2.0,
            exit_page_hinkley=4.0, max_funding_adverse_bps=15.0,
            partial_tp1_z=1.0, z_exit=0.2,
        ), True),
        ("T1_A_z38_wide", replace(base_a, z_entry=3.8, z_exit=0.3, z_stop=6.5, cost_floor_kappa=4.5), False),
        ("T1_A_z38_wide_wFund", replace(base_a, z_entry=3.8, z_exit=0.3, z_stop=6.5, cost_floor_kappa=4.5, max_funding_adverse_bps=15.0), True),
    ]

    hdr = (
        f"{'Experiment':26s} | {'N':>4s} | {'t/d':>4s} | {'WR%':>4s} | {'PF':>4s} | {'wo2':>4s} "
        f"| {'H1':>4s} | {'H2':>4s} | {'Net%':>6s} | {'DD5m%':>6s} | {'M+':>5s} | {'BTCr':>6s} | {'Gr/C/F/Nt bps':>18s}"
    )
    print("\n=== PHASE 3B: TRACK 1 (COINTEGRATION) + MICROSTRUCTURE ABLATIONS (DEV) ===")
    print(hdr)
    print("-" * len(hdr))
    res = []
    for nm, cf, fn in exps:
        c = replace(cf, use_exact_funding=fn)
        tdf, ts5, eq5, _ = run_simulation(p1, p5, micro, c, funding_df=(fdf if fn else None), precomputed_formations=fc_a)
        m = evaluate_backtest(tdf, ts5, eq5, p5.ts_ms, btc_5m_close, DEV_START_MS, DEV_END_MS, DEV_H2_START_MS)
        m["name"] = nm
        m["avg_fund_bps"] = round(float(tdf["funding_bps"].mean()), 1) if (len(tdf) and "funding_bps" in tdf.columns) else 0.0
        res.append(m)
        print(
            f"{nm:26s} | {m['n']:4d} | {m['trades_per_day']:4.2f} | {m['wr_pct']:4.1f} | {m['pf']:4.2f} "
            f"| {m['pf_wo2']:4.2f} | {m['pf_h1']:4.2f} | {m['pf_h2']:4.2f} | {m['net_pct']:+6.1f} "
            f"| {m['max_dd_5m_pct']:+6.2f} | {m['months_pos']:2d}/{m['months_total']:2d} | {m['btc_corr']:+6.3f} "
            f"| {m['avg_gross_bps']:+4.0f}/{m['avg_cost_bps']:2.0f}/{m['avg_fund_bps']:+4.0f}/{m['avg_net_bps']:+4.0f}",
            flush=True,
        )
    (out_dir / "phase3b_track1_micro.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
