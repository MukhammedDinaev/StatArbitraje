"""Phase 2: Price-Only Baseline Comparison on DEV (2024-09..2026-06, LOCKBOX sealed!).

Head-to-head comparison at honest 24 bps taker round-trip (6 bps/leg * 4) + 5m MTM DD:
- Tier A ($25M+) vs Tier B ($10M+)
- 1-vs-1 (Distance, All-Coint, Cluster-Raw, Cluster-BTC-Resid, Cluster-PCA2, KNN-BTC-Resid)
- Synthetic Peer-Twin (K=2, K=3)
- Hedge modes: TLS vs OLS vs Inv-Vol vs Constrained Kalman (Q=0 frozen in trade)
- Robust MAD vs classic std
- 3-leg BTC hedge vs residual beta filter
- Formation windows (14d / 21d / 30d)
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from statarb.ch import DATA_DIR
from statarb.data_loader import DEV_END_MS, DEV_H2_START_MS, DEV_START_MS, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.simulator import SimConfig, run_simulation
from statarb.validation import evaluate_backtest


def main():
    out_dir = DATA_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Phase 2] Loading DEV panels (1h + 5m mmap)...", flush=True)
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    btc_idx = p1.sym_to_idx["BTCUSDT"]
    btc_5m_close = p5.close[:, btc_idx]

    experiments: list[tuple[str, SimConfig]] = [
        # --- Tier B ($10M+) Formation & Architecture Comparison ---
        ("B_01_distance_unit", SimConfig(
            tier="B", architecture="1v1", formation_method="distance", hedge_mode="unit",
            use_btc_resid=False,
        )),
        ("B_02_all_coint_tls_raw", SimConfig(
            tier="B", architecture="1v1", formation_method="all_coint", hedge_mode="tls",
            use_btc_resid=False,
        )),
        ("B_03_cluster_tls_raw", SimConfig(
            tier="B", architecture="1v1", formation_method="cluster_coint", hedge_mode="tls",
            use_btc_resid=False,
        )),
        ("B_04_cluster_tls_btcresid", SimConfig(
            tier="B", architecture="1v1", formation_method="cluster_coint", hedge_mode="tls",
            use_btc_resid=True,
        )),
        ("B_05_cluster_tls_pca2", SimConfig(
            tier="B", architecture="1v1", formation_method="cluster_coint", hedge_mode="tls",
            use_btc_resid=True, n_pca=2,
        )),
        ("B_06_knn_tls_btcresid", SimConfig(
            tier="B", architecture="1v1", formation_method="knn_coint", hedge_mode="tls",
            use_btc_resid=True, knn_k=8,
        )),
        ("B_07_cluster_ols_btcresid", SimConfig(
            tier="B", architecture="1v1", formation_method="cluster_coint", hedge_mode="ols",
            use_btc_resid=True,
        )),
        ("B_08_cluster_invvol_btcresid", SimConfig(
            tier="B", architecture="1v1", formation_method="cluster_coint", hedge_mode="inv_vol",
            use_btc_resid=True,
        )),
        ("B_09_cluster_kalman_q1e5", SimConfig(
            tier="B", architecture="1v1", formation_method="cluster_coint", hedge_mode="tls",
            use_btc_resid=True, use_kalman=True, kalman_q_ratio=1e-5,
        )),
        ("B_10_cluster_std_no_mad", SimConfig(
            tier="B", architecture="1v1", formation_method="cluster_coint", hedge_mode="tls",
            use_btc_resid=True, use_mad_scale=False,
        )),
        ("B_11_cluster_btc3leg", SimConfig(
            tier="B", architecture="1v1", formation_method="cluster_coint", hedge_mode="tls",
            use_btc_resid=True, btc_3leg_hedge=True,
        )),
        ("B_12_peertwin_k3", SimConfig(
            tier="B", architecture="peer_twin", hedge_mode="tls",
            use_btc_resid=True, k_peers=3, z_entry=2.3,
        )),
        ("B_13_peertwin_k2", SimConfig(
            tier="B", architecture="peer_twin", hedge_mode="tls",
            use_btc_resid=True, k_peers=2, z_entry=2.3,
        )),
        ("B_14_cluster_W14d_R3d", SimConfig(
            tier="B", architecture="1v1", formation_method="cluster_coint", hedge_mode="tls",
            use_btc_resid=True, formation_days=14, rebalance_days=3,
        )),
        ("B_15_cluster_W30d_R7d", SimConfig(
            tier="B", architecture="1v1", formation_method="cluster_coint", hedge_mode="tls",
            use_btc_resid=True, formation_days=30, rebalance_days=7,
        )),
        # --- Tier A ($25M+) Head-to-Head ---
        ("A_01_distance_unit", SimConfig(
            tier="A", architecture="1v1", formation_method="distance", hedge_mode="unit",
            use_btc_resid=False,
        )),
        ("A_02_cluster_tls_raw", SimConfig(
            tier="A", architecture="1v1", formation_method="cluster_coint", hedge_mode="tls",
            use_btc_resid=False,
        )),
        ("A_03_cluster_tls_btcresid", SimConfig(
            tier="A", architecture="1v1", formation_method="cluster_coint", hedge_mode="tls",
            use_btc_resid=True,
        )),
        ("A_04_knn_tls_btcresid", SimConfig(
            tier="A", architecture="1v1", formation_method="knn_coint", hedge_mode="tls",
            use_btc_resid=True, knn_k=8,
        )),
        ("A_05_cluster_kalman_q1e5", SimConfig(
            tier="A", architecture="1v1", formation_method="cluster_coint", hedge_mode="tls",
            use_btc_resid=True, use_kalman=True, kalman_q_ratio=1e-5,
        )),
        ("A_06_cluster_btc3leg", SimConfig(
            tier="A", architecture="1v1", formation_method="cluster_coint", hedge_mode="tls",
            use_btc_resid=True, btc_3leg_hedge=True,
        )),
        ("A_07_peertwin_k3", SimConfig(
            tier="A", architecture="peer_twin", hedge_mode="tls",
            use_btc_resid=True, k_peers=3, z_entry=2.3,
        )),
        ("A_08_cluster_W14d_R3d", SimConfig(
            tier="A", architecture="1v1", formation_method="cluster_coint", hedge_mode="tls",
            use_btc_resid=True, formation_days=14, rebalance_days=3,
        )),
        ("A_09_cluster_W30d_R7d", SimConfig(
            tier="A", architecture="1v1", formation_method="cluster_coint", hedge_mode="tls",
            use_btc_resid=True, formation_days=30, rebalance_days=7,
        )),
    ]

    results = []
    hdr = (
        f"{'Experiment':30s} | {'N':>5s} | {'tr/d':>4s} | {'WR%':>5s} | {'PF':>5s} | {'wo2':>5s} "
        f"| {'H1':>5s} | {'H2':>5s} | {'Net%':>6s} | {'DD5m%':>6s} | {'M+':>5s} | {'BTCr':>6s} | {'Gr/C/Nt bps':>15s}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))

    for name, cfg in experiments:
        t0 = time.time()
        tdf, ts5, eq5, _ = run_simulation(p1, p5, micro, cfg)
        m = evaluate_backtest(tdf, ts5, eq5, p5.ts_ms, btc_5m_close, DEV_START_MS, DEV_END_MS, DEV_H2_START_MS)
        m["name"] = name
        m["elapsed_s"] = round(time.time() - t0, 1)
        m["config"] = asdict(cfg)
        results.append(m)
        print(
            f"{name:30s} | {m['n']:5d} | {m['trades_per_day']:4.2f} | {m['wr_pct']:5.1f} | {m['pf']:5.2f} "
            f"| {m['pf_wo2']:5.2f} | {m['pf_h1']:5.2f} | {m['pf_h2']:5.2f} | {m['net_pct']:+6.1f} "
            f"| {m['max_dd_5m_pct']:+6.2f} | {m['months_pos']:2d}/{m['months_total']:2d} | {m['btc_corr']:+6.3f} "
            f"| {m['avg_gross_bps']:+5.0f}/{m['avg_cost_bps']:3.0f}/{m['avg_net_bps']:+5.0f}",
            flush=True,
        )

    # Strip full monthly lists only for compact console summary, keep full in JSON
    (out_dir / "phase2_baselines.json").write_text(json.dumps(results, indent=2))
    print(f"\n[Phase 2] Saved {len(results)} experiments -> {out_dir / 'phase2_baselines.json'}", flush=True)


if __name__ == "__main__":
    main()
