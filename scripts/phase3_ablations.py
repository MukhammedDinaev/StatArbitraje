"""Phase 3: Systematic Single-Factor Microstructure, Exit Geometry & Combined Ablations (DEV only).

Every run is evaluated on DEV (2024-09..2026-06, LOCKBOX sealed!) at 24 bps taker fees AND
audited WITH exact historical funding (`binance.funding_rate`), checking H1/H2 stability, wo2,
months+, 5m MTM Max DD <= 15%, and |BTC_corr| < 0.15.
"""
from __future__ import annotations

import json
import time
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
from statarb.validation import check_go_nogo_dev, evaluate_backtest


def main():
    out_dir = DATA_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Phase 3] Loading DEV panels + historical funding rates...", flush=True)
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    btc_idx = p1.sym_to_idx["BTCUSDT"]
    btc_5m_close = p5.close[:, btc_idx]

    # Precompute peer graphs once for Tier A and Tier B
    g_cache = {}
    for tier in ("A", "B"):
        c0 = RelRevConfig(tier=tier, hedge_mode="btc_beta", formation_days=21, rebalance_days=3)
        _, _, _, gc = run_rel_reversal_sim(p1, p5, micro, c0, return_graphs=True)
        g_cache[tier] = gc

    def run_one(name: str, cfg: RelRevConfig, *, funding: bool = False) -> dict:
        c = replace(cfg, use_exact_funding=funding)
        tdf, ts5, eq5, _ = run_rel_reversal_sim(
            p1, p5, micro, c,
            funding_df=(fdf if funding else None),
            precomputed_graphs=g_cache[c.tier],
        )
        m = evaluate_backtest(tdf, ts5, eq5, p5.ts_ms, btc_5m_close, DEV_START_MS, DEV_END_MS, DEV_H2_START_MS)
        m["name"] = name
        m["funding_on"] = funding
        m["avg_fund_bps"] = round(float(tdf["funding_bps"].mean()), 1) if (len(tdf) and "funding_bps" in tdf.columns) else 0.0
        m["config"] = asdict(c)
        return m

    hdr = (
        f"{'Experiment':34s} | {'N':>4s} | {'t/d':>4s} | {'WR%':>4s} | {'PF':>4s} | {'wo2':>4s} "
        f"| {'H1':>4s} | {'H2':>4s} | {'Net%':>6s} | {'DD5m%':>6s} | {'M+':>5s} | {'BTCr':>6s} | {'Gr/C/F/Nt bps':>18s}"
    )

    def show(m: dict):
        print(
            f"{m['name']:34s} | {m['n']:4d} | {m['trades_per_day']:4.2f} | {m['wr_pct']:4.1f} | {m['pf']:4.2f} "
            f"| {m['pf_wo2']:4.2f} | {m['pf_h1']:4.2f} | {m['pf_h2']:4.2f} | {m['net_pct']:+6.1f} "
            f"| {m['max_dd_5m_pct']:+6.2f} | {m['months_pos']:2d}/{m['months_total']:2d} | {m['btc_corr']:+6.3f} "
            f"| {m['avg_gross_bps']:+4.0f}/{m['avg_cost_bps']:2.0f}/{m['avg_fund_bps']:+4.0f}/{m['avg_net_bps']:+4.0f}",
            flush=True,
        )

    all_res = []

    # =========================================================================
    # PART 3.1 — Single-Factor Microstructure Ablations on Tier B & Tier A
    # =========================================================================
    print("\n=== PART 3.1: SINGLE-FACTOR MICROSTRUCTURE ABLATIONS (Tier B & Tier A, 24 bps) ===")
    print(hdr)
    print("-" * len(hdr))

    base_b = RelRevConfig(
        tier="B", direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.06,
        risk_per_trade_pct=0.75, max_concurrent_pairs=8,
    )
    base_a = replace(base_b, tier="A")

    s31_specs = [
        ("31_B_BASE", base_b, False),
        ("31_B_BASE_wFund", base_b, True),
        ("31_B_basis_z_le_-0.8", replace(base_b, max_basis_z_a=-0.8), False),
        ("31_B_basis_z_le_-0.8_wFund", replace(base_b, max_basis_z_a=-0.8), True),
        ("31_B_basis_z_le_-1.2_wFund", replace(base_b, max_basis_z_a=-1.2), True),
        ("31_B_basis_diff_-5_fl-80_wF", replace(base_b, max_basis_diff_bps=-5.0, min_basis_a_bps=-80.0), True),
        ("31_B_basis_diff_-10_fl-80_wF", replace(base_b, max_basis_diff_bps=-10.0, min_basis_a_bps=-80.0), True),
        ("31_B_min_spread_12pct", replace(base_b, min_spread_pct=0.12), False),
        ("31_B_min_spread_15pct", replace(base_b, min_spread_pct=0.15), False),
        ("31_B_ret4h_ge_6pct", replace(base_b, min_ret_4h_a_pct=0.06), False),
        ("31_B_ret4h_ge_9pct", replace(base_b, min_ret_4h_a_pct=0.09), False),
        ("31_B_oi4h_a_ge_5pct", replace(base_b, min_oi_chg_4h=0.05), False),
        ("31_B_oi4h_b_le_0.5pct", replace(base_b, max_oi_chg_4h_b=0.005), False),
        ("31_B_vol_shock_b_le_1.05", replace(base_b, max_vol_shock_b=1.05), False),
        ("31_B_ls_top_z_le_-0.5", replace(base_b, max_ls_top_z_a=-0.5), False),
        ("31_B_upper_wick_ge_0.20", replace(base_b, min_upper_wick_a=0.20), False),
        ("31_B_vol_climax_ge_3.5", replace(base_b, min_vol_climax_a=3.5), False),
        ("31_B_partner_tierA_calm", replace(base_b, partner_tier_a_only=True, partner_prefer_calm=True), False),
        # Tier A single factors
        ("31_A_BASE", base_a, False),
        ("31_A_BASE_wFund", base_a, True),
        ("31_A_basis_z_le_-0.8_wFund", replace(base_a, max_basis_z_a=-0.8), True),
        ("31_A_basis_z_le_-1.2_wFund", replace(base_a, max_basis_z_a=-1.2), True),
        ("31_A_basis_diff_-6_fl-80_wF", replace(base_a, max_basis_diff_bps=-6.0, min_basis_a_bps=-80.0), True),
        ("31_A_min_spread_14pct", replace(base_a, min_spread_pct=0.14), False),
        ("31_A_ret4h_ge_8pct", replace(base_a, min_ret_4h_a_pct=0.08), False),
        ("31_A_oi4h_b_le_0.5pct", replace(base_a, max_oi_chg_4h_b=0.005), False),
        ("31_A_ls_top_z_le_-0.5", replace(base_a, max_ls_top_z_a=-0.5), False),
        ("31_A_range_pos72_le_0.90", replace(base_a, max_range_pos_72h_a=0.90), False),
        ("31_A_upper_wick_ge_0.20", replace(base_a, min_upper_wick_a=0.20), False),
    ]
    for nm, cf, fn in s31_specs:
        m = run_one(nm, cf, funding=fn)
        all_res.append(m)
        show(m)

    # =========================================================================
    # PART 3.2 — Exit Geometry & Risk Sizing Ablations (on basis_z <= -0.8 Tier B)
    # =========================================================================
    print("\n=== PART 3.2: EXIT GEOMETRY & RISK SIZING ABLATIONS (Tier B, basis_z <= -0.8, WITH FUNDING) ===")
    print(hdr)
    print("-" * len(hdr))

    ex_base = replace(base_b, max_basis_z_a=-0.8, min_basis_a_bps=-80.0)
    s32_specs = [
        ("32_EX_base_tp65_sl85_h36",     replace(ex_base, tp_frac=0.65, sl_frac=0.85, max_hold_h=36)),
        ("32_EX_tp80_sl85_h48",          replace(ex_base, tp_frac=0.80, sl_frac=0.85, max_hold_h=48)),
        ("32_EX_tp100_sl85_h72",         replace(ex_base, tp_frac=1.00, sl_frac=0.85, max_hold_h=72)),
        ("32_EX_tp80_sl65_h48",          replace(ex_base, tp_frac=0.80, sl_frac=0.65, max_hold_h=48)),
        ("32_EX_tp100_sl65_h72",         replace(ex_base, tp_frac=1.00, sl_frac=0.65, max_hold_h=72)),
        ("32_EX_tp50_sl85_h36",          replace(ex_base, tp_frac=0.50, sl_frac=0.85, max_hold_h=36)),
        ("32_EX_tp1_35_be_tp85_h48",     replace(ex_base, tp1_frac=0.35, tp_frac=0.85, sl_frac=0.85, max_hold_h=48)),
        ("32_EX_tp1_40_be_tp100_h72",    replace(ex_base, tp1_frac=0.40, tp_frac=1.00, sl_frac=0.85, max_hold_h=72)),
        ("32_EX_tp1_35_be_tp100_sl65",   replace(ex_base, tp1_frac=0.35, tp_frac=1.00, sl_frac=0.65, max_hold_h=72)),
        ("32_EX_tp1_30_be_tp80_h72",     replace(ex_base, tp1_frac=0.30, tp_frac=0.80, sl_frac=0.85, max_hold_h=72)),
        ("32_EX_tp_none_h24_sl85",       replace(ex_base, tp_frac=5.00, sl_frac=0.85, max_hold_h=24)),
        ("32_EX_tp_none_h48_sl85",       replace(ex_base, tp_frac=5.00, sl_frac=0.85, max_hold_h=48)),
        ("32_EX_tp_none_h72_sl85",       replace(ex_base, tp_frac=5.00, sl_frac=0.85, max_hold_h=72)),
    ]
    for nm, cf in s32_specs:
        m = run_one(nm, cf, funding=True)
        all_res.append(m)
        show(m)

    # =========================================================================
    # PART 3.3 — Clean Low-Complexity Combined Candidates (2-4 Orthogonal Levers)
    # =========================================================================
    print("\n=== PART 3.3: CLEAN COMBINED CANDIDATES (24 bps, WITH & WITHOUT FUNDING) ===")
    print(hdr)
    print("-" * len(hdr))

    cands = [
        # Combo 1: Basis discount + Acute 4h climax + Wide spread (Tier B & Tier A)
        ("33_B_C1_bas08_r4_6_s10", replace(
            base_b, max_basis_z_a=-0.8, min_basis_a_bps=-80.0, min_ret_4h_a_pct=0.06, min_spread_pct=0.10,
            tp1_frac=0.35, tp_frac=1.00, sl_frac=0.85, max_hold_h=48, risk_per_trade_pct=0.60, max_concurrent_pairs=8,
        )),
        ("33_B_C2_bas10_r4_6_s12", replace(
            base_b, max_basis_z_a=-1.0, min_basis_a_bps=-80.0, min_ret_4h_a_pct=0.06, min_spread_pct=0.12,
            tp1_frac=0.35, tp_frac=1.00, sl_frac=0.85, max_hold_h=48, risk_per_trade_pct=0.60, max_concurrent_pairs=8,
        )),
        ("33_B_C3_bas08_r4_6_calmB", replace(
            base_b, max_basis_z_a=-0.8, min_basis_a_bps=-80.0, min_ret_4h_a_pct=0.06, min_spread_pct=0.10,
            max_oi_chg_4h_b=0.01, max_vol_shock_b=1.15, partner_prefer_calm=True,
            tp1_frac=0.35, tp_frac=1.00, sl_frac=0.85, max_hold_h=48, risk_per_trade_pct=0.60, max_concurrent_pairs=8,
        )),
        ("33_B_C4_bas08_r4_6_lst05_calmB", replace(
            base_b, max_basis_z_a=-0.8, min_basis_a_bps=-80.0, min_ret_4h_a_pct=0.06, min_spread_pct=0.10,
            max_ls_top_z_a=-0.3, max_oi_chg_4h_b=0.01, partner_prefer_calm=True,
            tp1_frac=0.35, tp_frac=1.00, sl_frac=0.85, max_hold_h=48, risk_per_trade_pct=0.60, max_concurrent_pairs=8,
        )),
        ("33_B_C5_bas08_oiA5_s10_h48", replace(
            base_b, max_basis_z_a=-0.8, min_basis_a_bps=-80.0, min_oi_chg_4h=0.05, min_spread_pct=0.10,
            tp1_frac=0.35, tp_frac=1.00, sl_frac=0.85, max_hold_h=48, risk_per_trade_pct=0.60, max_concurrent_pairs=8,
        )),
        ("33_B_C6_bas08_wick15_s10_h48", replace(
            base_b, max_basis_z_a=-0.8, min_basis_a_bps=-80.0, min_upper_wick_a=0.15, min_spread_pct=0.10,
            tp1_frac=0.35, tp_frac=1.00, sl_frac=0.85, max_hold_h=48, risk_per_trade_pct=0.60, max_concurrent_pairs=8,
        )),
        ("33_B_C7_C1_PeerTwinK3", replace(
            base_b, architecture="peer_twin", k_peers=3, max_basis_z_a=-0.8, min_basis_a_bps=-80.0,
            min_ret_4h_a_pct=0.06, min_spread_pct=0.10,
            tp1_frac=0.35, tp_frac=1.00, sl_frac=0.85, max_hold_h=48, risk_per_trade_pct=0.60, max_concurrent_pairs=8,
        )),
        ("33_A_C1_bas08_r4_6_s10", replace(
            base_a, max_basis_z_a=-0.8, min_basis_a_bps=-80.0, min_ret_4h_a_pct=0.06, min_spread_pct=0.10,
            tp1_frac=0.35, tp_frac=1.00, sl_frac=0.85, max_hold_h=48, risk_per_trade_pct=0.60, max_concurrent_pairs=8,
        )),
        ("33_A_C3_bas08_r4_6_calmB", replace(
            base_a, max_basis_z_a=-0.8, min_basis_a_bps=-80.0, min_ret_4h_a_pct=0.06, min_spread_pct=0.10,
            max_oi_chg_4h_b=0.01, max_vol_shock_b=1.15, partner_prefer_calm=True,
            tp1_frac=0.35, tp_frac=1.00, sl_frac=0.85, max_hold_h=48, risk_per_trade_pct=0.60, max_concurrent_pairs=8,
        )),
        ("33_A_C4_bas08_lst03_r4_6", replace(
            base_a, max_basis_z_a=-0.8, min_basis_a_bps=-80.0, min_ret_4h_a_pct=0.06, min_spread_pct=0.10,
            max_ls_top_z_a=-0.3,
            tp1_frac=0.35, tp_frac=1.00, sl_frac=0.85, max_hold_h=48, risk_per_trade_pct=0.60, max_concurrent_pairs=8,
        )),
    ]
    for nm, cf in cands:
        m0 = run_one(nm, cf, funding=False)
        m1 = run_one(nm + "_wF", cf, funding=True)
        all_res.extend([m0, m1])
        show(m0)
        show(m1)

    (out_dir / "phase3_ablations.json").write_text(json.dumps(all_res, indent=2))
    print(f"\n[Phase 3] Saved {len(all_res)} runs -> {out_dir / 'phase3_ablations.json'}", flush=True)


if __name__ == "__main__":
    main()
