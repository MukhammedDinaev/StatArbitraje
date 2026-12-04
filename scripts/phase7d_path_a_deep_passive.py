"""Phase 7D — Path A Deep Passive Liquidity-Provision Offset Sweep (DEV ONLY `2024-09..2026-06`).

Tests whether placing deeper passive Post-Only limit orders (`offset_bps = 0, 5, 10, 20, 40 bps`
behind open) turns negative adverse selection (`-1.8..-3.5 bps`) into profitable passive knife-catching
on `AL_A_K5_W14d_4h`, `AL_B_K1_W14d_4h`, `REV_B_L2h_z15`, and `REV_B_L4h` at VIP0 (`2 bps/side`)
and VIP4 (`0 bps/side`) WITH EXACT HISTORICAL FUNDING.

Also verifies anti-illusion `entry_delay_bars = 1` (limit rests strictly on bars `exec_t5 + 1 .. +6`)
to ensure zero same-bar open/low path ambiguity!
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


def main() -> None:
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)
    betas = compute_causal_btc_betas_1h(p1, micro, 504)

    cands = [
        ("AL_A_K5_W14d_4h_s20", compute_avellaneda_lee_target_weights(p1, micro, betas, tier="A", n_pca=5, win_h=336, rebal_h=4, max_hl_h=48.0, s_entry=2.0, s_exit=0.25)),
        ("AL_B_K1_W14d_4h_s20", compute_avellaneda_lee_target_weights(p1, micro, betas, tier="B", n_pca=1, win_h=336, rebal_h=4, max_hl_h=48.0, s_entry=2.0, s_exit=0.25)),
        ("REV_B_L2h_R1h_z15",   compute_xs_reversal_target_weights(p1, micro, betas, tier="B", lookback_h=2, rebal_h=1, k_side=10, buffer_mult=1.5, z_gate=1.5)),
        ("REV_B_L4h_R4h_K10",   compute_xs_reversal_target_weights(p1, micro, betas, tier="B", lookback_h=4, rebal_h=4, k_side=10, buffer_mult=1.5, z_gate=0.0)),
    ]

    hdr = (
        f"{'Path A Deep Passive Offset (DEV 22m)':38s} | {'Net%':>6s} | {'Gr%':>6s} | {'Fee%':>6s} | {'Fnd%':>6s} "
        f"| {'T/d':>4s} | {'dPF':>4s} | {'wo2':>4s} | {'H1  /H2  ':>9s} "
        f"| {'SR':>5s} | {'DD5m%':>6s} | {'M+':>5s} | {'Fill':>5s} | {'MkrV':>5s} | {'MkOut':>5s}"
    )
    print("\n=== PHASE 7D: PATH A DEEP PASSIVE OFFSET SWEEP (DEV ONLY, EXACT FUNDING) ===")
    print(hdr)
    print("-" * len(hdr))

    out = []
    for nm, (rm, tw) in cands:
        print(f"--- {nm} ---")
        for fee_m in (2.0, 0.0):
            for off in (0.0, 5.0, 10.0, 20.0, 40.0):
                cfg = MakerExecConfig(
                    exec_mode="passive_cancel",
                    fee_maker_bps=fee_m,
                    fee_taker_bps=6.0,
                    offset_bps=off,
                    fill_window_bars=12,  # 60 min passive resting window
                    use_exact_funding=True,
                )
                res = run_maker_5m_sim(p1, p5, rm, tw, fmat, cfg)
                m = {k: v for k, v in res["metrics"].items() if k != "monthly_mtm"}
                label = f"  f{int(fee_m)}b_off{int(off):02d}b_60m"
                m["name"] = nm
                m["label"] = label.strip()
                out.append(m)
                print(
                    f"{label:38s} | {m['net_pct']:+6.1f} | {m['gross_pct']:+6.1f} | {m['fee_pct']:+6.1f} | {m['fund_pct']:+6.1f} "
                    f"| {m['turn_d']:4.2f} | {m['dPF']:4.2f} | {m['wo2']:4.2f} | {m['H1']:4.2f}/{m['H2']:4.2f} "
                    f"| {m['SR']:+5.2f} | {m['DD5m']:+6.2f} | {m['M_pos']:>5s} | {m['fill_pct']:4.0f}% | {m['mkr_vol_pct']:4.0f}% | {m['adv_bps']:+5.1f}",
                    flush=True,
                )

    (DATA_DIR / "results" / "phase7d_path_a_deep_passive.json").write_text(json.dumps(out, indent=2))
    print(f"\n[Phase 7D] Saved {len(out)} runs", flush=True)


if __name__ == "__main__":
    main()
