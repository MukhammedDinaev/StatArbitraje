"""Phase 3C: Acute Parabolic Blow-Off 1-vs-1 Pairs (L=4h/6h/8h/12h/24h) + Microstructure & Fast Exits (DEV only).

Key empirical discoveries from Phase 3A/3B guiding this focused experiment:
1. Track 1 (21d cointegration) is definitively <= 1.01 PF even with all microstructure filters.
2. In Track 2, acute 4h blow-off climax (`ret_4h >= 9%`) jumped single-handedly to PF=1.27 (H1=1.31/H2=1.23,
   Gross=+197 bps, BTCr=+0.082)!
3. Longer holds (48h-72h) and premature TP1->BE degrade PF & double funding drag; faster exits (12h-36h,
   TP=0.45-0.65) capture peak reversion while cutting funding settlements!
4. Every single candidate below is audited BOTH at 24 bps taker AND at 24 bps + EXACT historical funding.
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

    def run_pair(name: str, cfg: RelRevConfig):
        out = []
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
            m["avg_fund_bps"] = round(float(tdf["funding_bps"].mean()), 1) if (len(tdf) and "funding_bps" in tdf.columns) else 0.0
            m["config"] = asdict(c)
            out.append(m)
            print(
                f"{m['name']:34s} | {m['n']:4d} | {m['trades_per_day']:4.2f} | {m['wr_pct']:4.1f} | {m['pf']:4.2f} "
                f"| {m['pf_wo2']:4.2f} | {m['pf_h1']:4.2f} | {m['pf_h2']:4.2f} | {m['net_pct']:+6.1f} "
                f"| {m['max_dd_5m_pct']:+6.2f} | {m['months_pos']:2d}/{m['months_total']:2d} | {m['btc_corr']:+6.3f} "
                f"| {m['avg_gross_bps']:+4.0f}/{m['avg_cost_bps']:2.0f}/{m['avg_fund_bps']:+4.0f}/{m['avg_net_bps']:+4.0f}",
                flush=True,
            )
        return out

    # --- Group 1: Direct Acute Blow-Off Horizons (L = 4h, 6h, 8h, 12h, 24h) ---
    print("\n=== GROUP 1: ACUTE BLOW-OFF HORIZONS (Tier B & Tier A, 24 bps + EXACT FUNDING) ===")
    print(hdr)
    print("-" * len(hdr))

    g1 = [
        ("G1_B_L04_z35_s08_h24", RelRevConfig(
            tier="B", direction_mode="pump_fade", lookback_h=4, z_entry=3.5, min_spread_pct=0.08,
            tp_frac=0.55, sl_frac=0.85, max_hold_h=24, risk_per_trade_pct=0.50, max_concurrent_pairs=6,
        )),
        ("G1_B_L04_z40_s10_h24", RelRevConfig(
            tier="B", direction_mode="pump_fade", lookback_h=4, z_entry=4.0, min_spread_pct=0.10,
            tp_frac=0.55, sl_frac=0.85, max_hold_h=24, risk_per_trade_pct=0.50, max_concurrent_pairs=6,
        )),
        ("G1_B_L06_z35_s10_h24", RelRevConfig(
            tier="B", direction_mode="pump_fade", lookback_h=6, z_entry=3.5, min_spread_pct=0.10,
            tp_frac=0.55, sl_frac=0.85, max_hold_h=24, risk_per_trade_pct=0.50, max_concurrent_pairs=6,
        )),
        ("G1_B_L08_z35_s10_h24", RelRevConfig(
            tier="B", direction_mode="pump_fade", lookback_h=8, z_entry=3.5, min_spread_pct=0.10,
            tp_frac=0.55, sl_frac=0.85, max_hold_h=24, risk_per_trade_pct=0.50, max_concurrent_pairs=6,
        )),
        ("G1_B_L12_z35_s12_h24", RelRevConfig(
            tier="B", direction_mode="pump_fade", lookback_h=12, z_entry=3.5, min_spread_pct=0.12,
            tp_frac=0.55, sl_frac=0.85, max_hold_h=24, risk_per_trade_pct=0.50, max_concurrent_pairs=6,
        )),
        ("G1_B_L24_r4_9_h24", RelRevConfig(
            tier="B", direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.08,
            min_ret_4h_a_pct=0.09, tp_frac=0.55, sl_frac=0.85, max_hold_h=24,
            risk_per_trade_pct=0.50, max_concurrent_pairs=6,
        )),
        ("G1_B_L24_r4_12_h24", RelRevConfig(
            tier="B", direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.10,
            min_ret_4h_a_pct=0.12, tp_frac=0.55, sl_frac=0.85, max_hold_h=24,
            risk_per_trade_pct=0.50, max_concurrent_pairs=6,
        )),
        ("G1_A_L04_z35_s08_h24", RelRevConfig(
            tier="A", direction_mode="pump_fade", lookback_h=4, z_entry=3.5, min_spread_pct=0.08,
            tp_frac=0.55, sl_frac=0.85, max_hold_h=24, risk_per_trade_pct=0.50, max_concurrent_pairs=6,
        )),
        ("G1_A_L06_z35_s10_h24", RelRevConfig(
            tier="A", direction_mode="pump_fade", lookback_h=6, z_entry=3.5, min_spread_pct=0.10,
            tp_frac=0.55, sl_frac=0.85, max_hold_h=24, risk_per_trade_pct=0.50, max_concurrent_pairs=6,
        )),
        ("G1_A_L24_r4_9_h24", RelRevConfig(
            tier="A", direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.08,
            min_ret_4h_a_pct=0.09, tp_frac=0.55, sl_frac=0.85, max_hold_h=24,
            risk_per_trade_pct=0.50, max_concurrent_pairs=6,
        )),
    ]

    all_res = []
    for nm, cf in g1:
        all_res.extend(run_pair(nm, cf))

    # --- Group 2: Blow-Off + Top H1/H2 Microstructure Levers & Calm Liquid Partner B ---
    print("\n=== GROUP 2: BLOW-OFF + MICROSTRUCTURE + CALM PARTNER B (24 bps + EXACT FUNDING) ===")
    print(hdr)
    print("-" * len(hdr))

    base_bo_b = RelRevConfig(
        tier="B", direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.10,
        min_ret_4h_a_pct=0.09, tp_frac=0.55, sl_frac=0.85, max_hold_h=24,
        risk_per_trade_pct=0.50, max_concurrent_pairs=6,
    )
    base_bo_l6 = RelRevConfig(
        tier="B", direction_mode="pump_fade", lookback_h=6, z_entry=3.5, min_spread_pct=0.10,
        tp_frac=0.55, sl_frac=0.85, max_hold_h=24,
        risk_per_trade_pct=0.50, max_concurrent_pairs=6,
    )

    g2 = [
        ("G2_BO24_basZ-08",          replace(base_bo_b, max_basis_z_a=-0.8)),
        ("G2_BO24_basZ-08_fl-40",    replace(base_bo_b, max_basis_z_a=-0.8, min_basis_a_bps=-40.0)),
        ("G2_BO24_basZ-08_calmB",    replace(base_bo_b, max_basis_z_a=-0.8, max_oi_chg_4h_b=0.01, max_vol_shock_b=1.15, partner_prefer_calm=True)),
        ("G2_BO24_calmB_tierA",      replace(base_bo_b, partner_tier_a_only=True, partner_prefer_calm=True, max_oi_chg_4h_b=0.01)),
        ("G2_BO24_lst-05_calmB",     replace(base_bo_b, max_ls_top_z_a=-0.5, max_oi_chg_4h_b=0.01, partner_prefer_calm=True)),
        ("G2_BO24_wick20",           replace(base_bo_b, min_upper_wick_a=0.20)),
        ("G2_BO24_oiA8_calmB",       replace(base_bo_b, min_oi_chg_4h=0.08, max_oi_chg_4h_b=0.01, partner_prefer_calm=True)),
        ("G2_BO24_tp50_sl100_h18",   replace(base_bo_b, tp_frac=0.50, sl_frac=1.00, max_hold_h=18)),
        ("G2_BO24_tp65_sl100_h36",   replace(base_bo_b, tp_frac=0.65, sl_frac=1.00, max_hold_h=36)),
        ("G2_BO24_PeerTwinK3",       replace(base_bo_b, architecture="peer_twin", k_peers=3)),
        ("G2_L06_basZ-08",           replace(base_bo_l6, max_basis_z_a=-0.8)),
        ("G2_L06_basZ-08_fl-40",     replace(base_bo_l6, max_basis_z_a=-0.8, min_basis_a_bps=-40.0)),
        ("G2_L06_wick20",            replace(base_bo_l6, min_upper_wick_a=0.20)),
        ("G2_L06_lst-05_calmB",      replace(base_bo_l6, max_ls_top_z_a=-0.5, max_oi_chg_4h_b=0.01, partner_prefer_calm=True)),
        ("G2_L06_oiA8_calmB",        replace(base_bo_l6, min_oi_chg_4h=0.08, max_oi_chg_4h_b=0.01, partner_prefer_calm=True)),
        ("G2_L06_calmB_tierA",       replace(base_bo_l6, partner_tier_a_only=True, partner_prefer_calm=True, max_oi_chg_4h_b=0.01)),
        ("G2_L06_PeerTwinK3",        replace(base_bo_l6, architecture="peer_twin", k_peers=3)),
    ]

    for nm, cf in g2:
        all_res.extend(run_pair(nm, cf))

    (out_dir / "phase3c_blowoff_pairs.json").write_text(json.dumps(all_res, indent=2))
    print(f"\n[Phase 3C] Saved {len(all_res)} runs -> {out_dir / 'phase3c_blowoff_pairs.json'}", flush=True)


if __name__ == "__main__":
    main()
