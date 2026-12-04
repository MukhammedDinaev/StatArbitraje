"""Phase 3E: Deep Plateau, Cross-Horizon, Cross-Tier & Component Audit of the
`perp_minus_spot_imb_4h` (Perp-Exhaustion vs Spot-FOMO) Microstructure Mechanism on DEV.

Strictly DEV (`split="dev"`, 2024-09..2026-06). LOCKBOX remains physically sealed.
Tests whether the `pms <= -0.04` jump (PF 1.52 / 1.43 wF, 19/22 M+, wo2 1.47) is:
  (A) Genuine universal microstructure physics (holds across L=2h/6h/12h/24h, Tier A/B,
      wide threshold plateau [-0.08..-0.02], ret_4h plateau [0.06..0.12], hold [12..24h]), OR
  (B) A narrow threshold spike / fragile artifact.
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
from statarb.rel_reversal_pairs import RelRevConfig, run_rel_reversal_sim
from statarb.validation import evaluate_backtest


def main():
    out_dir = DATA_DIR / "results"
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    btc_idx = p1.sym_to_idx["BTCUSDT"]
    btc_5m_close = p5.close[:, btc_idx]

    g_cache = {}
    for tier in ("A", "B"):
        c0 = RelRevConfig(tier=tier, hedge_mode="btc_beta", formation_days=21, rebalance_days=3)
        _, _, _, gc = run_rel_reversal_sim(p1, p5, micro, c0, return_graphs=True)
        g_cache[tier] = gc

    hdr = (
        f"{'Experiment':34s} | {'N':>4s} | {'t/d':>4s} | {'WR%':>4s} | {'PF':>4s} | {'wo2':>4s} "
        f"| {'H1':>4s} | {'H2':>4s} | {'Net%':>6s} | {'DD5m%':>6s} | {'M+':>5s} | {'BTCr':>6s} | {'Gr/C/F/Nt bps':>18s}"
    )

    all_res = []

    def run_both(name: str, cfg: RelRevConfig):
        for fn, sfx in [(False, ""), (True, "_wF")]:
            c = replace(cfg, use_exact_funding=fn)
            tdf, ts5, eq5, _ = run_rel_reversal_sim(
                p1, p5, micro, c,
                funding_df=(fdf if fn else None),
                precomputed_graphs=g_cache[c.tier],
            )
            m = evaluate_backtest(tdf, ts5, eq5, p5.ts_ms, btc_5m_close, DEV_START_MS, DEV_END_MS, DEV_H2_START_MS)
            m["name"] = name + sfx
            m["funding_on"] = fn
            m["avg_fund_bps"] = round(float(tdf["funding_bps"].mean()), 1) if len(tdf) else 0.0
            m["config"] = asdict(c)
            all_res.append(m)
            print(
                f"{m['name']:34s} | {m['n']:4d} | {m['trades_per_day']:4.2f} | {m['wr_pct']:4.1f} | {m['pf']:4.2f} "
                f"| {m['pf_wo2']:4.2f} | {m['pf_h1']:4.2f} | {m['pf_h2']:4.2f} | {m['net_pct']:+6.1f} "
                f"| {m['max_dd_5m_pct']:+6.2f} | {m['months_pos']:2d}/{m['months_total']:2d} | {m['btc_corr']:+6.3f} "
                f"| {m['avg_gross_bps']:+4.0f}/{m['avg_cost_bps']:2.0f}/{m['avg_fund_bps']:+4.0f}/{m['avg_net_bps']:+4.0f}",
                flush=True,
            )

    base = RelRevConfig(
        tier="B", direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.10,
        min_ret_4h_a_pct=0.09, tp_frac=0.50, sl_frac=1.00, max_hold_h=18,
        risk_per_trade_pct=0.35, max_concurrent_pairs=6,
    )

    print("\n=== 1. PMS THRESHOLD PLATEAU ON BO24 (Tier B, risk=0.35%) ===")
    print(hdr); print("-" * len(hdr))
    for nm, thr in [
        ("P1_BO24_pms_OFF",    99.0),
        ("P1_BO24_pms_0.00",   0.00),
        ("P1_BO24_pms_-0.02", -0.02),
        ("P1_BO24_pms_-0.03", -0.03),
        ("P1_BO24_pms_-0.04", -0.04),
        ("P1_BO24_pms_-0.05", -0.05),
        ("P1_BO24_pms_-0.06", -0.06),
        ("P1_BO24_pms_-0.08", -0.08),
    ]:
        run_both(nm, replace(base, max_perp_minus_spot_a=thr))

    print("\n=== 2. CROSS-HORIZON & CROSS-TIER GENERALIZATION OF pms <= -0.04 ===")
    print(hdr); print("-" * len(hdr))
    # Independent horizons (L=2h, L=6h, L=12h, L=24h no ret4h), Tier A, and Peer-Twin K=3!
    cross = [
        ("C1_L02_z45_s09_h12_OFF",        RelRevConfig(tier="B", direction_mode="pump_fade", lookback_h=2, z_entry=4.5, min_spread_pct=0.09, tp_frac=0.50, sl_frac=0.90, max_hold_h=12, risk_per_trade_pct=0.35, max_concurrent_pairs=6)),
        ("C1_L02_z45_s09_h12_pms-04",     RelRevConfig(tier="B", direction_mode="pump_fade", lookback_h=2, z_entry=4.5, min_spread_pct=0.09, tp_frac=0.50, sl_frac=0.90, max_hold_h=12, risk_per_trade_pct=0.35, max_concurrent_pairs=6, max_perp_minus_spot_a=-0.04)),
        ("C2_L06_z35_s10_h18_OFF",        RelRevConfig(tier="B", direction_mode="pump_fade", lookback_h=6, z_entry=3.5, min_spread_pct=0.10, tp_frac=0.50, sl_frac=1.00, max_hold_h=18, risk_per_trade_pct=0.35, max_concurrent_pairs=6)),
        ("C2_L06_z35_s10_h18_pms-04",     RelRevConfig(tier="B", direction_mode="pump_fade", lookback_h=6, z_entry=3.5, min_spread_pct=0.10, tp_frac=0.50, sl_frac=1.00, max_hold_h=18, risk_per_trade_pct=0.35, max_concurrent_pairs=6, max_perp_minus_spot_a=-0.04)),
        ("C3_L12_z35_s10_h18_OFF",        RelRevConfig(tier="B", direction_mode="pump_fade", lookback_h=12, z_entry=3.5, min_spread_pct=0.10, tp_frac=0.50, sl_frac=1.00, max_hold_h=18, risk_per_trade_pct=0.35, max_concurrent_pairs=6)),
        ("C3_L12_z35_s10_h18_pms-04",     RelRevConfig(tier="B", direction_mode="pump_fade", lookback_h=12, z_entry=3.5, min_spread_pct=0.10, tp_frac=0.50, sl_frac=1.00, max_hold_h=18, risk_per_trade_pct=0.35, max_concurrent_pairs=6, max_perp_minus_spot_a=-0.04)),
        ("C4_L24_z30_s10_noR4_pms-04",    RelRevConfig(tier="B", direction_mode="pump_fade", lookback_h=24, z_entry=3.0, min_spread_pct=0.10, tp_frac=0.50, sl_frac=1.00, max_hold_h=18, risk_per_trade_pct=0.35, max_concurrent_pairs=6, max_perp_minus_spot_a=-0.04)),
        ("C5_TierA_BO24_OFF",             replace(base, tier="A")),
        ("C5_TierA_BO24_pms-04",          replace(base, tier="A", max_perp_minus_spot_a=-0.04)),
        ("C6_PeerTwinK3_BO24_pms-04",     replace(base, architecture="peer_twin", k_peers=3, max_perp_minus_spot_a=-0.04)),
    ]
    for nm, cf in cross:
        run_both(nm, cf)

    print("\n=== 3. NEIGHBORING PARAMETER PLATEAU AROUND BO24 + pms <= -0.04 ===")
    print(hdr); print("-" * len(hdr))
    b_pms = replace(base, max_perp_minus_spot_a=-0.04)
    neigh = [
        ("N1_r4_0.06",     replace(b_pms, min_ret_4h_a_pct=0.06)),
        ("N2_r4_0.08",     replace(b_pms, min_ret_4h_a_pct=0.08)),
        ("N3_r4_0.10",     replace(b_pms, min_ret_4h_a_pct=0.10)),
        ("N4_r4_0.12",     replace(b_pms, min_ret_4h_a_pct=0.12)),
        ("N5_h12",         replace(b_pms, max_hold_h=12)),
        ("N6_h24",         replace(b_pms, max_hold_h=24)),
        ("N7_h36",         replace(b_pms, max_hold_h=36)),
        ("N8_tp45_sl100",  replace(b_pms, tp_frac=0.45, sl_frac=1.00)),
        ("N9_tp55_sl085",  replace(b_pms, tp_frac=0.55, sl_frac=0.85)),
        ("N10_tp60_sl100", replace(b_pms, tp_frac=0.60, sl_frac=1.00)),
        ("N11_s08_z25",    replace(b_pms, min_spread_pct=0.08, z_entry=2.5)),
        ("N12_s12_z30",    replace(b_pms, min_spread_pct=0.12, z_entry=3.0)),
        ("N13_basZ-05",    replace(b_pms, max_basis_z_a=-0.5)),
        ("N14_pms-05_h12", replace(b_pms, max_perp_minus_spot_a=-0.05, max_hold_h=12)),
        ("N15_pms-05_h24", replace(b_pms, max_perp_minus_spot_a=-0.05, max_hold_h=24)),
    ]
    for nm, cf in neigh:
        run_both(nm, cf)

    (out_dir / "phase3e_pms_plateau_audit.json").write_text(json.dumps(all_res, indent=2))
    print(f"\n[Phase 3E] Saved {len(all_res)} runs -> {out_dir / 'phase3e_pms_plateau_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
