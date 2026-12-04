"""Phase 7A — Path A: Maker / Post-Only Market-Neutral Stat-Arb Exploration (DEV ONLY `2024-09..2026-06`).

Strictly zero peeking at HIST (`2022-05..2023-05`) or FWD (`2026-07..2026-12`).
Tests whether genuine gross mean-reversion alpha (Avellaneda-Lee PCA OU + Short-Horizon
Cross-Sectional Residual Reversal) survives:
  1. Exact historical `binance.funding_rate`
  2. Standard Binance Futures VIP0 Maker (`2 bps/side` = `8 bps` pair RT) AND VIP4+/Rebate (`0 bps/side`)
  3. Honest 5m Passive Post-Only execution (`low < p_lim` / `high > p_lim`, `offset = 0 bps` anti-illusion
     check AND `offset = 2 bps`), measuring exact fill rate, maker share, and 5m adverse selection markout!
"""
from __future__ import annotations

import json

from statarb.ch import DATA_DIR
from statarb.data_loader import load_funding_rates, load_panel_1h, load_panel_5m
from statarb.maker_engine import (
    MakerExecConfig,
    compute_avellaneda_lee_target_weights,
    compute_xs_reversal_target_weights,
    run_maker_5m_sim,
)
from statarb.microstructure import compute_micro_features
from statarb.simulator import _build_funding_lookup
from statarb.xs_engine import compute_causal_btc_betas_1h


def _fmt_row(name: str, m: dict) -> str:
    return (
        f"{name:38s} | {m['net_pct']:+6.1f} | {m['gross_pct']:+6.1f} | {m['fee_pct']:+6.1f} | {m['fund_pct']:+6.1f} "
        f"| {m['turn_d']:4.2f} | {m['dPF']:4.2f} | {m['wo2']:4.2f} | {m['H1']:4.2f}/{m['H2']:4.2f} "
        f"| {m['SR']:+5.2f} | {m['DD5m']:+6.2f} | {m['M_pos']:>5s} | {m['BTCr']:+5.2f} "
        f"| {m['fill_pct']:4.0f}% | {m['mkr_vol_pct']:4.0f}% | {m['adv_bps']:+5.1f}"
    )


def main() -> None:
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)
    betas = compute_causal_btc_betas_1h(p1, micro, 504)

    hdr = (
        f"{'Path A Candidate (DEV 22m + EXACT FND)':38s} | {'Net%':>6s} | {'Gr%':>6s} | {'Fee%':>6s} | {'Fnd%':>6s} "
        f"| {'T/d':>4s} | {'dPF':>4s} | {'wo2':>4s} | {'H1  /H2  ':>9s} "
        f"| {'SR':>5s} | {'DD5m%':>6s} | {'M+':>5s} | {'BTCr':>5s} "
        f"| {'Fill':>5s} | {'MkrV':>5s} | {'MkOut':>5s}"
    )

    # 1. Stage 1 Sweep at IDEAL 2 bps/side (VIP0 Maker ceiling + EXACT FUNDING) across BOTH families
    print("\n=== STAGE 1: PATH A BROAD SCAN AT IDEAL VIP0 MAKER (2 bps/side + EXACT FUNDING, DEV ONLY) ===")
    print(hdr)
    print("-" * len(hdr))

    cfg_id2 = MakerExecConfig(exec_mode="ideal", fee_maker_bps=2.0, use_exact_funding=True)
    cfg_id0 = MakerExecConfig(exec_mode="ideal", fee_maker_bps=0.0, use_exact_funding=True)

    schedules: dict[str, tuple] = {}
    stage1_results = []

    # Family A1: Avellaneda-Lee PCA OU
    al_grid = [
        ("AL_B_K1_W14d_4h_s20",  "B", 1, 336, 4, 48.0, 2.0, 0.25),
        ("AL_B_K3_W14d_4h_s20",  "B", 3, 336, 4, 48.0, 2.0, 0.25),
        ("AL_B_K5_W14d_4h_s20",  "B", 5, 336, 4, 48.0, 2.0, 0.25),
        ("AL_B_K5_W14d_2h_s20",  "B", 5, 336, 2, 48.0, 2.0, 0.25),
        ("AL_B_K3_W07d_2h_s20",  "B", 3, 168, 2, 24.0, 2.0, 0.25),
        ("AL_B_K5_W07d_2h_s20",  "B", 5, 168, 2, 24.0, 2.0, 0.25),
        ("AL_B_K5_W07d_4h_s15",  "B", 5, 168, 4, 24.0, 1.5, 0.25),
        ("AL_B_K3_W03d_1h_s20",  "B", 3,  72, 1, 12.0, 2.0, 0.25),
        ("AL_B_K5_W21d_8h_s20",  "B", 5, 504, 8, 72.0, 2.0, 0.25),
        ("AL_A_K3_W14d_4h_s20",  "A", 3, 336, 4, 48.0, 2.0, 0.25),
        ("AL_A_K5_W14d_4h_s20",  "A", 5, 336, 4, 48.0, 2.0, 0.25),
        ("AL_A_K5_W07d_2h_s20",  "A", 5, 168, 2, 24.0, 2.0, 0.25),
    ]
    for nm, tier, k_pca, win_h, reb_h, max_hl, s_en, s_ex in al_grid:
        rm, tw = compute_avellaneda_lee_target_weights(
            p1, micro, betas, tier=tier, n_pca=k_pca, win_h=win_h, rebal_h=reb_h,
            max_hl_h=max_hl, s_entry=s_en, s_exit=s_ex,
        )
        schedules[nm] = (rm, tw)
        res = run_maker_5m_sim(p1, p5, rm, tw, fmat, cfg_id2)
        m = {k: v for k, v in res["metrics"].items() if k != "monthly_mtm"}
        m["name"] = nm
        m["family"] = "PCA_OU"
        stage1_results.append(m)
        print(_fmt_row(nm + " [id2]", m), flush=True)

    # Family A2: Cross-Sectional Short-Horizon Residual Reversal
    rev_grid = [
        ("REV_B_L1h_R1h_K10_b15",     "B",  1,  1, 10, 1.5, 0.0, True),
        ("REV_B_L2h_R2h_K10_b15",     "B",  2,  2, 10, 1.5, 0.0, True),
        ("REV_B_L4h_R2h_K10_b15",     "B",  4,  2, 10, 1.5, 0.0, True),
        ("REV_B_L4h_R4h_K10_b15",     "B",  4,  4, 10, 1.5, 0.0, True),
        ("REV_B_L8h_R4h_K10_b15",     "B",  8,  4, 10, 1.5, 0.0, True),
        ("REV_B_L12h_R4h_K10_b175",   "B", 12,  4, 10, 1.75, 0.0, True),
        ("REV_B_L24h_R8h_K10_b175",   "B", 24,  8, 10, 1.75, 0.0, True),
        ("REV_B_L2h_R1h_K10_z15",     "B",  2,  1, 10, 1.5, 1.5, True),
        ("REV_B_L4h_R2h_K10_z15",     "B",  4,  2, 10, 1.5, 1.5, True),
        ("REV_B_L4h_R4h_K12_raw",     "B",  4,  4, 12, 1.5, 0.0, False),
        ("REV_A_L2h_R2h_K8_b15",      "A",  2,  2,  8, 1.5, 0.0, True),
        ("REV_A_L4h_R4h_K8_b15",      "A",  4,  4,  8, 1.5, 0.0, True),
        ("REV_A_L12h_R4h_K8_b175",    "A", 12,  4,  8, 1.75, 0.0, True),
        ("REV_A_L24h_R8h_K8_b175",    "A", 24,  8,  8, 1.75, 0.0, True),
    ]
    for nm, tier, L, reb_h, ks, buf, zg, vs in rev_grid:
        rm, tw = compute_xs_reversal_target_weights(
            p1, micro, betas, tier=tier, lookback_h=L, rebal_h=reb_h,
            k_side=ks, buffer_mult=buf, z_gate=zg, vol_scaled=vs,
        )
        schedules[nm] = (rm, tw)
        res = run_maker_5m_sim(p1, p5, rm, tw, fmat, cfg_id2)
        m = {k: v for k, v in res["metrics"].items() if k != "monthly_mtm"}
        m["name"] = nm
        m["family"] = "XS_REV"
        stage1_results.append(m)
        print(_fmt_row(nm + " [id2]", m), flush=True)

    # 2. Stage 2: Realistic Passive Post-Only + Adverse Selection Stress on Top Candidates (both families!)
    top_al = sorted([r for r in stage1_results if r["family"] == "PCA_OU"], key=lambda x: x["SR"], reverse=True)[:4]
    top_rev = sorted([r for r in stage1_results if r["family"] == "XS_REV"], key=lambda x: x["SR"], reverse=True)[:4]
    selected = [r["name"] for r in top_al + top_rev]

    print("\n=== STAGE 2: HONEST PASSIVE POST-ONLY + ADVERSE SELECTION AUDIT (DEV ONLY, EXACT FUNDING) ===")
    print(hdr)
    print("-" * len(hdr))

    exec_modes = [
        ("TKR_6bps",         MakerExecConfig(exec_mode="ideal", fee_maker_bps=6.0, use_exact_funding=True)),
        ("ID_2bps",          MakerExecConfig(exec_mode="ideal", fee_maker_bps=2.0, use_exact_funding=True)),
        ("ID_0bps",          MakerExecConfig(exec_mode="ideal", fee_maker_bps=0.0, use_exact_funding=True)),
        ("PCXL_2b_o0_30m",   MakerExecConfig(exec_mode="passive_cancel", fee_maker_bps=2.0, fee_taker_bps=6.0, offset_bps=0.0, fill_window_bars=6, use_exact_funding=True)),
        ("PTKR_2b_o0_30m",   MakerExecConfig(exec_mode="passive_then_taker", fee_maker_bps=2.0, fee_taker_bps=6.0, offset_bps=0.0, fill_window_bars=6, use_exact_funding=True)),
        ("PCXL_0b_o0_30m",   MakerExecConfig(exec_mode="passive_cancel", fee_maker_bps=0.0, fee_taker_bps=6.0, offset_bps=0.0, fill_window_bars=6, use_exact_funding=True)),
        ("PCXL_2b_o2_30m",   MakerExecConfig(exec_mode="passive_cancel", fee_maker_bps=2.0, fee_taker_bps=6.0, offset_bps=2.0, fill_window_bars=6, use_exact_funding=True)),
    ]

    stage2_results = []
    for nm in selected:
        rm, tw = schedules[nm]
        print(f"--- {nm} ---")
        for ename, ecfg in exec_modes:
            res = run_maker_5m_sim(p1, p5, rm, tw, fmat, ecfg)
            m = {k: v for k, v in res["metrics"].items() if k != "monthly_mtm"}
            m["name"] = nm
            m["exec_mode"] = ename
            stage2_results.append(m)
            print(_fmt_row(f"  {ename}", m), flush=True)

    out_path = DATA_DIR / "results" / "phase7a_path_a_maker_dev.json"
    out_path.write_text(json.dumps({"stage1": stage1_results, "stage2": stage2_results}, indent=2))
    print(f"\n[Phase 7A] Saved {len(stage1_results)} stage1 + {len(stage2_results)} stage2 runs to {out_path}", flush=True)


if __name__ == "__main__":
    main()
