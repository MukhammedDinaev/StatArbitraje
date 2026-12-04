"""Phase 2C: Fair high-selectivity test for Track 1 (Cointegration Pairs) on DEV.

Phase 2A showed z_entry=2.2 (MAD) overtraded at 7-10 trades/day (+2..+16 bps gross < 24 bps fee).
Here we give Track 1 its best shot at higher selectivity (z_entry = 2.8, 3.2, 3.6; std vs MAD;
cost_floor_kappa = 3.0-4.0; wider spreads; asymmetric short-stretch vs both; tighter HL/ADF).
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict

from statarb.ch import DATA_DIR
from statarb.data_loader import DEV_END_MS, DEV_H2_START_MS, DEV_START_MS, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.simulator import SimConfig, run_simulation
from statarb.validation import evaluate_backtest


def main():
    out_dir = DATA_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    btc_idx = p1.sym_to_idx["BTCUSDT"]
    btc_5m_close = p5.close[:, btc_idx]

    # Precompute formations once per (tier, method)
    fcache = {}
    for tier in ("A", "B"):
        for meth in ("knn_coint", "cluster_coint"):
            cfg0 = SimConfig(tier=tier, formation_method=meth, hedge_mode="tls", use_btc_resid=True)
            _, _, _, fc = run_simulation(p1, p5, micro, cfg0, return_formations=True)
            fcache[(tier, meth)] = fc

    exps = [
        ("C1_A_knn_z28_std",     SimConfig(tier="A", formation_method="knn_coint", use_mad_scale=False, z_entry=2.8, z_exit=0.3, z_stop=5.0, cost_floor_kappa=3.0)),
        ("C2_A_knn_z32_std",     SimConfig(tier="A", formation_method="knn_coint", use_mad_scale=False, z_entry=3.2, z_exit=0.3, z_stop=5.5, cost_floor_kappa=3.5)),
        ("C3_A_knn_z35_mad",     SimConfig(tier="A", formation_method="knn_coint", use_mad_scale=True,  z_entry=3.5, z_exit=0.3, z_stop=6.0, cost_floor_kappa=3.5)),
        ("C4_A_knn_z40_mad",     SimConfig(tier="A", formation_method="knn_coint", use_mad_scale=True,  z_entry=4.0, z_exit=0.4, z_stop=7.0, cost_floor_kappa=4.0)),
        ("C5_A_knn_z32_kalman",  SimConfig(tier="A", formation_method="knn_coint", use_mad_scale=False, z_entry=3.2, z_exit=0.3, z_stop=5.5, use_kalman=True, kalman_q_ratio=1e-5, cost_floor_kappa=3.5)),
        ("C6_A_knn_z32_tp1be",   SimConfig(tier="A", formation_method="knn_coint", use_mad_scale=False, z_entry=3.2, z_exit=0.2, partial_tp1_z=1.0, z_stop=5.5, cost_floor_kappa=3.5)),
        ("C7_A_clus_z32_std",    SimConfig(tier="A", formation_method="cluster_coint", use_mad_scale=False, z_entry=3.2, z_exit=0.3, z_stop=5.5, cost_floor_kappa=3.5)),
        ("C8_B_knn_z30_std",     SimConfig(tier="B", formation_method="knn_coint", use_mad_scale=False, z_entry=3.0, z_exit=0.3, z_stop=5.5, cost_floor_kappa=3.5)),
        ("C9_B_knn_z35_std",     SimConfig(tier="B", formation_method="knn_coint", use_mad_scale=False, z_entry=3.5, z_exit=0.3, z_stop=6.0, cost_floor_kappa=4.0)),
        ("C10_B_knn_z40_mad",    SimConfig(tier="B", formation_method="knn_coint", use_mad_scale=True,  z_entry=4.0, z_exit=0.4, z_stop=7.0, cost_floor_kappa=4.0)),
        ("C11_B_knn_z32_zwin0",  SimConfig(tier="B", formation_method="knn_coint", use_mad_scale=True,  z_window_hours=0, z_entry=3.2, z_exit=0.3, z_stop=6.0, cost_floor_kappa=3.5)),
        ("C12_A_knn_z32_zwin0",  SimConfig(tier="A", formation_method="knn_coint", use_mad_scale=True,  z_window_hours=0, z_entry=3.2, z_exit=0.3, z_stop=6.0, cost_floor_kappa=3.5)),
    ]

    results = []
    hdr = (
        f"{'Experiment':24s} | {'N':>5s} | {'tr/d':>4s} | {'WR%':>5s} | {'PF':>5s} | {'wo2':>5s} "
        f"| {'H1':>5s} | {'H2':>5s} | {'Net%':>6s} | {'DD5m%':>6s} | {'M+':>5s} | {'BTCr':>6s} | {'Gr/C/Nt bps':>15s}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))

    for name, cfg in exps:
        fc = fcache[(cfg.tier, cfg.formation_method)]
        tdf, ts5, eq5, _ = run_simulation(p1, p5, micro, cfg, precomputed_formations=fc)
        m = evaluate_backtest(tdf, ts5, eq5, p5.ts_ms, btc_5m_close, DEV_START_MS, DEV_END_MS, DEV_H2_START_MS)
        m["name"] = name
        m["config"] = asdict(cfg)
        results.append(m)
        print(
            f"{name:24s} | {m['n']:5d} | {m['trades_per_day']:4.2f} | {m['wr_pct']:5.1f} | {m['pf']:5.2f} "
            f"| {m['pf_wo2']:5.2f} | {m['pf_h1']:5.2f} | {m['pf_h2']:5.2f} | {m['net_pct']:+6.1f} "
            f"| {m['max_dd_5m_pct']:+6.2f} | {m['months_pos']:2d}/{m['months_total']:2d} | {m['btc_corr']:+6.3f} "
            f"| {m['avg_gross_bps']:+5.0f}/{m['avg_cost_bps']:3.0f}/{m['avg_net_bps']:+5.0f}",
            flush=True,
        )

    (out_dir / "phase2c_coint_selective.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
