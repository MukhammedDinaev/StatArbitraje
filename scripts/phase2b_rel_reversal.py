"""Phase 2B: Track 2 — Causal Peer-Matched Short-Horizon Relative Dislocation Pairs (DEV only).

Tests price-only baselines of Track 2 (1-vs-1 & Peer-Twin, Tier A & Tier B, btc_beta vs inv_vol,
symmetric vs pump_fade vs dump_fade, lookbacks 6h/12h/24h/48h) at honest 24 bps taker round-trip
and exact 5m MTM DD!
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict

from statarb.ch import DATA_DIR
from statarb.data_loader import DEV_END_MS, DEV_H2_START_MS, DEV_START_MS, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.rel_reversal_pairs import RelRevConfig, run_rel_reversal_sim
from statarb.validation import evaluate_backtest


def main():
    out_dir = DATA_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Phase 2B] Loading DEV panels...", flush=True)
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    btc_idx = p1.sym_to_idx["BTCUSDT"]
    btc_5m_close = p5.close[:, btc_idx]

    # Precompute peer graphs once per (tier, hedge_mode) so all runs take ~2s each!
    graph_cache = {}
    for tier in ("A", "B"):
        for hmode in ("btc_beta", "inv_vol"):
            cfg0 = RelRevConfig(tier=tier, hedge_mode=hmode, formation_days=21, rebalance_days=3)
            _, _, _, gc = run_rel_reversal_sim(p1, p5, micro, cfg0, return_graphs=True)
            graph_cache[(tier, hmode)] = gc
            print(f"  Precomputed peer graph ({tier}, {hmode}): {len(gc)} rebalances", flush=True)

    exps: list[tuple[str, RelRevConfig]] = [
        # --- Symmetric ("both") 1-vs-1 across lookbacks & tiers ---
        ("R_A_both_L12_z28_s4", RelRevConfig(tier="A", direction_mode="both", lookback_h=12, z_entry=2.8, min_spread_pct=0.04)),
        ("R_A_both_L24_z28_s6", RelRevConfig(tier="A", direction_mode="both", lookback_h=24, z_entry=2.8, min_spread_pct=0.06)),
        ("R_A_both_L06_z30_s4", RelRevConfig(tier="A", direction_mode="both", lookback_h=6,  z_entry=3.0, min_spread_pct=0.04)),
        ("R_A_both_L24_z35_s8", RelRevConfig(tier="A", direction_mode="both", lookback_h=24, z_entry=3.5, min_spread_pct=0.08)),
        ("R_B_both_L12_z28_s4", RelRevConfig(tier="B", direction_mode="both", lookback_h=12, z_entry=2.8, min_spread_pct=0.04)),
        ("R_B_both_L24_z28_s6", RelRevConfig(tier="B", direction_mode="both", lookback_h=24, z_entry=2.8, min_spread_pct=0.06)),
        ("R_B_both_L24_z35_s8", RelRevConfig(tier="B", direction_mode="both", lookback_h=24, z_entry=3.5, min_spread_pct=0.08)),
        # --- Asymmetric diagnosis: pump_fade (Short stretched A / Long calm peer B) vs dump_fade ---
        ("R_A_pump_L12_z28_s5", RelRevConfig(tier="A", direction_mode="pump_fade", lookback_h=12, z_entry=2.8, min_spread_pct=0.05)),
        ("R_A_pump_L24_z28_s6", RelRevConfig(tier="A", direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.06)),
        ("R_A_pump_L24_z32_s8", RelRevConfig(tier="A", direction_mode="pump_fade", lookback_h=24, z_entry=3.2, min_spread_pct=0.08)),
        ("R_A_pump_L48_z30_s10", RelRevConfig(tier="A", direction_mode="pump_fade", lookback_h=48, z_entry=3.0, min_spread_pct=0.10, max_hold_h=48)),
        ("R_A_dump_L24_z28_s6", RelRevConfig(tier="A", direction_mode="dump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.06)),
        ("R_B_pump_L12_z28_s5", RelRevConfig(tier="B", direction_mode="pump_fade", lookback_h=12, z_entry=2.8, min_spread_pct=0.05)),
        ("R_B_pump_L24_z28_s6", RelRevConfig(tier="B", direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.06)),
        ("R_B_pump_L24_z32_s8", RelRevConfig(tier="B", direction_mode="pump_fade", lookback_h=24, z_entry=3.2, min_spread_pct=0.08)),
        ("R_B_pump_L48_z30_s10", RelRevConfig(tier="B", direction_mode="pump_fade", lookback_h=48, z_entry=3.0, min_spread_pct=0.10, max_hold_h=48)),
        ("R_B_dump_L24_z28_s6", RelRevConfig(tier="B", direction_mode="dump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.06)),
        # --- Inv-vol hedge & Peer-Twin control ---
        ("R_A_pump_L24_invvol", RelRevConfig(tier="A", hedge_mode="inv_vol", direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.06)),
        ("R_B_pump_L24_invvol", RelRevConfig(tier="B", hedge_mode="inv_vol", direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.06)),
        ("R_A_pump_L24_twinK3", RelRevConfig(tier="A", architecture="peer_twin", k_peers=3, direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.06)),
        ("R_B_pump_L24_twinK3", RelRevConfig(tier="B", architecture="peer_twin", k_peers=3, direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.06)),
        ("R_B_both_L24_twinK3", RelRevConfig(tier="B", architecture="peer_twin", k_peers=3, direction_mode="both", lookback_h=24, z_entry=2.8, min_spread_pct=0.06)),
        # --- Pullback exhaustion confirmation (1h turn) ---
        ("R_A_pump_L24_pull1h", RelRevConfig(tier="A", direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.06, require_pullback_1h=True, min_ret_1h_turn_bps=30.0)),
        ("R_B_pump_L24_pull1h", RelRevConfig(tier="B", direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.06, require_pullback_1h=True, min_ret_1h_turn_bps=30.0)),
        ("R_B_both_L24_pull1h", RelRevConfig(tier="B", direction_mode="both", lookback_h=24, z_entry=2.8, min_spread_pct=0.06, require_pullback_1h=True, min_ret_1h_turn_bps=30.0)),
    ]

    results = []
    hdr = (
        f"{'Experiment':26s} | {'N':>5s} | {'tr/d':>4s} | {'WR%':>5s} | {'PF':>5s} | {'wo2':>5s} "
        f"| {'H1':>5s} | {'H2':>5s} | {'Net%':>6s} | {'DD5m%':>6s} | {'M+':>5s} | {'BTCr':>6s} | {'Gr/C/Nt bps':>15s}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))

    for name, cfg in exps:
        t0 = time.time()
        gc = graph_cache[(cfg.tier, cfg.hedge_mode)]
        tdf, ts5, eq5, _ = run_rel_reversal_sim(p1, p5, micro, cfg, precomputed_graphs=gc)
        m = evaluate_backtest(tdf, ts5, eq5, p5.ts_ms, btc_5m_close, DEV_START_MS, DEV_END_MS, DEV_H2_START_MS)
        m["name"] = name
        m["elapsed_s"] = round(time.time() - t0, 1)
        m["config"] = asdict(cfg)
        results.append(m)
        print(
            f"{name:26s} | {m['n']:5d} | {m['trades_per_day']:4.2f} | {m['wr_pct']:5.1f} | {m['pf']:5.2f} "
            f"| {m['pf_wo2']:5.2f} | {m['pf_h1']:5.2f} | {m['pf_h2']:5.2f} | {m['net_pct']:+6.1f} "
            f"| {m['max_dd_5m_pct']:+6.2f} | {m['months_pos']:2d}/{m['months_total']:2d} | {m['btc_corr']:+6.3f} "
            f"| {m['avg_gross_bps']:+5.0f}/{m['avg_cost_bps']:3.0f}/{m['avg_net_bps']:+5.0f}",
            flush=True,
        )

    (out_dir / "phase2b_rel_reversal.json").write_text(json.dumps(results, indent=2))
    print(f"\n[Phase 2B] Saved {len(results)} experiments -> {out_dir / 'phase2b_rel_reversal.json'}", flush=True)


if __name__ == "__main__":
    main()
