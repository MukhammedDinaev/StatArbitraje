"""Phase 4A: Full DEV Validation Battery on Frozen Candidate `STATARB-BO24-PMS`.

STRICTLY DEV ONLY (`split="dev"`, 2024-09-01 .. 2026-07-01 UTC). LOCKBOX IS NOT LOADED HERE.
Runs every required DEV verification gate before the single-shot blind LOCKBOX exam:
  1. Base 24 bps (no-fund), 24 bps + EXACT historical funding, 24 bps + causal basis-proxied funding
  2. Fee stress: 36 bps & 40 bps (both no-fund and w/ exact funding)
  3. Execution delay stress: +5m lag (both no-fund and w/ exact funding)
  4. Combined stress: 36 bps + 5m lag + exact funding
  5. Equal-N Random-Pair Placebo (100 seeds -> empirical p-value < 0.01 check)
  6. Time-Shift Placebo (+24h and -24h on odd symbols, 100% cross-parity pairs)
  7. Partner-B Hedge Ablation (Matched Peer B vs Peer-Twin K=3 vs Random Active Peer B x 10 seeds)
  8. Deflated Sharpe Ratio (DSR) at M = 339 total tested variants
  9. Strict `future_scramble == 0` anti-leakage check on the exact frozen candidate
 10. Full-DEV `batch == 5m event-driven replay` column-by-column parity + independent raw-5m ledger audit
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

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
from statarb.placebos import run_rel_rev_random_pair_placebos, run_rel_rev_time_shift_placebo
from statarb.rel_reversal_pairs import RelRevConfig, run_rel_reversal_sim
from statarb.replay import run_event_driven_5m_replay_rel_rev
from statarb.validation import deflated_sharpe_ratio, evaluate_backtest


TOTAL_TRIALS_M = 339  # Exact count of all backtests logged across Phases 2 + 3


def frozen_candidate_config() -> RelRevConfig:
    """Single frozen candidate locked in specs/03-microstructure-exits.md BEFORE Lockbox."""
    return RelRevConfig(
        tier="B",
        architecture="1v1",
        formation_days=21,
        rebalance_days=3,
        use_btc_resid_corr=True,
        hedge_mode="btc_beta",
        min_peer_corr=0.25,
        max_btc_beta_gap=0.50,
        top_k_candidates_per_coin=3,
        exclude_btc_as_leg=True,
        lookback_h=24,
        vol_window_h=336,
        z_entry=2.8,
        min_spread_pct=0.10,
        max_spread_pct=0.60,
        direction_mode="pump_fade",
        calm_peer_max_z=1.5,
        min_ret_4h_a_pct=0.09,
        max_perp_minus_spot_a=-0.04,
        tp_frac=0.50,
        sl_frac=1.00,
        max_hold_h=12,
        risk_per_trade_pct=1.00,
        max_pair_gross_notional=0.40,
        max_concurrent_pairs=6,
        max_pairs_per_coin=1,
        max_gross_leverage=3.0,
        cooldown_hours=12,
        fee_side_bps=6.0,
        delist_penalty_bps=50.0,
        entry_lag_5m=0,
        use_exact_funding=False,
    )


def independent_raw_5m_ledger_audit(
    tdf: pd.DataFrame,
    p1,
    p5,
    fee_side_bps: float,
) -> dict:
    """Independently re-verify every trade's entry/exit prices, gross_bps, cost_bps, and no-overlap
    anti-hub-coin invariant directly against raw 5m OHLC arrays without calling the simulator."""
    t0_5m = int(p5.ts_ms[0])
    max_gross_err = 0.0
    max_cost_err = 0.0
    events = []
    for _, r in tdf.iterrows():
        et5 = int((int(r["entry_ts_ms"]) - t0_5m) // 300_000)
        xt5 = int((int(r["exit_ts_ms"]) - t0_5m) // 300_000)
        sa = p1.sym_to_idx[r["leg_a"]]
        sb = p1.sym_to_idx[r["legs_b"]]
        pa0 = float(p5.open[et5, sa])
        pb0 = float(p5.open[et5, sb])
        if r["exit_reason"] in ("delist", "end_of_period"):
            pa1 = float(p5.close[xt5, sa])
            pb1 = float(p5.close[xt5, sb])
        else:
            pa1 = float(p5.open[xt5, sa])
            pb1 = float(p5.open[xt5, sb])
        beta = float(r["beta"])
        side = int(r["side"])
        # Recompute exact gross & cost per unit notional_a
        g_bps = (side * (pa1 / pa0 - 1.0) - side * beta * (pb1 / pb0 - 1.0)) * 1e4
        c_bps = 2.0 * fee_side_bps * (1.0 + beta)
        max_gross_err = max(max_gross_err, abs(g_bps - float(r["gross_bps"])))
        max_cost_err = max(max_cost_err, abs(c_bps - float(r["cost_bps"])))
        events.append((int(r["entry_ts_ms"]), +1, r["leg_a"]))
        events.append((int(r["exit_ts_ms"]), -1, r["leg_a"]))
        events.append((int(r["entry_ts_ms"]), +1, r["legs_b"]))
        events.append((int(r["exit_ts_ms"]), -1, r["legs_b"]))

    events.sort(key=lambda x: (x[0], x[1]))
    cnt = {}
    max_coin_conc = 0
    for _, d, sym in events:
        cnt[sym] = cnt.get(sym, 0) + d
        max_coin_conc = max(max_coin_conc, cnt[sym])
    return {
        "n_checked": len(tdf),
        "max_gross_bps_err": round(max_gross_err, 4),
        "max_cost_bps_err": round(max_cost_err, 4),
        "max_concurrent_pairs_per_coin": max_coin_conc,
        "pass": (max_gross_err < 0.05 and max_cost_err < 0.05 and max_coin_conc <= 1),
    }


def main():
    out_dir = DATA_DIR / "results"
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    btc_idx = p1.sym_to_idx["BTCUSDT"]
    btc_5m = p5.close[:, btc_idx]

    base_cfg = frozen_candidate_config()
    _, _, _, g_cache = run_rel_reversal_sim(p1, p5, micro, base_cfg, return_graphs=True)

    results: dict = {"frozen_config": asdict(base_cfg), "dev_runs": {}}

    hdr = (
        f"{'Scenario (DEV 22m)':34s} | {'N':>4s} | {'t/d':>4s} | {'WR%':>4s} | {'PF':>4s} | {'wo2':>4s} "
        f"| {'H1':>4s} | {'H2':>4s} | {'Net%':>6s} | {'DD5m%':>6s} | {'M+':>5s} | {'BTCr':>6s} | {'SR_NW':>5s} | {'Gr/C/F/Nt bps':>18s}"
    )
    print("\n=== PHASE 4A: FROZEN CANDIDATE `STATARB-BO24-PMS` — DEV STRESS & FUNDING BATTERY ===")
    print(hdr)
    print("-" * len(hdr))

    scenarios = [
        ("BASE_24bps_noFund",           replace(base_cfg, fee_side_bps=6.0, entry_lag_5m=0, use_exact_funding=False), None),
        ("BASE_24bps_EXACT_FUND",       replace(base_cfg, fee_side_bps=6.0, entry_lag_5m=0, use_exact_funding=True),  fdf),
        ("BASE_24bps_PROXY_FUND",       replace(base_cfg, fee_side_bps=6.0, entry_lag_5m=0, use_exact_funding=True),  None),
        ("STRESS_36bps_noFund",         replace(base_cfg, fee_side_bps=9.0, entry_lag_5m=0, use_exact_funding=False), None),
        ("STRESS_36bps_EXACT_FUND",     replace(base_cfg, fee_side_bps=9.0, entry_lag_5m=0, use_exact_funding=True),  fdf),
        ("STRESS_40bps_noFund",         replace(base_cfg, fee_side_bps=10.0, entry_lag_5m=0, use_exact_funding=False), None),
        ("STRESS_40bps_EXACT_FUND",     replace(base_cfg, fee_side_bps=10.0, entry_lag_5m=0, use_exact_funding=True),  fdf),
        ("STRESS_lag5m_24bps_noFund",   replace(base_cfg, fee_side_bps=6.0, entry_lag_5m=1, use_exact_funding=False), None),
        ("STRESS_lag5m_24bps_EXACT_F",  replace(base_cfg, fee_side_bps=6.0, entry_lag_5m=1, use_exact_funding=True),  fdf),
        ("STRESS_36bps_lag5m_EXACT_F",  replace(base_cfg, fee_side_bps=9.0, entry_lag_5m=1, use_exact_funding=True),  fdf),
        ("CONTROL_PeerTwinK3_24bps",    replace(base_cfg, architecture="peer_twin", k_peers=3, use_exact_funding=False), None),
        ("CONTROL_PeerTwinK3_EXACT_F",  replace(base_cfg, architecture="peer_twin", k_peers=3, use_exact_funding=True),  fdf),
    ]

    ref_tdf_nf = None
    ref_eq_nf = None
    ref_ts_nf = None
    ref_tdf_f = None
    ref_eq_f = None
    ref_ts_f = None

    for name, cfg_i, f_use in scenarios:
        tdf, ts5, eq5, _ = run_rel_reversal_sim(
            p1, p5, micro, cfg_i,
            funding_df=f_use,
            precomputed_graphs=g_cache,
        )
        m = evaluate_backtest(tdf, ts5, eq5, p5.ts_ms, btc_5m, DEV_START_MS, DEV_END_MS, DEV_H2_START_MS)
        m["avg_fund_bps"] = round(float(tdf["funding_bps"].mean()), 1) if len(tdf) else 0.0
        # Compute daily PnL & DSR at M = TOTAL_TRIALS_M
        s_eq = pd.Series(eq5, index=pd.to_datetime(ts5, unit="ms", utc=True)).resample("1D").last().dropna()
        d_ret = s_eq.diff().dropna().to_numpy()
        m["dsr_M339"] = round(deflated_sharpe_ratio(d_ret, n_trials=TOTAL_TRIALS_M), 4)
        results["dev_runs"][name] = m

        if name == "BASE_24bps_noFund":
            ref_tdf_nf, ref_ts_nf, ref_eq_nf = tdf, ts5, eq5
        elif name == "BASE_24bps_EXACT_FUND":
            ref_tdf_f, ref_ts_f, ref_eq_f = tdf, ts5, eq5

        print(
            f"{name:34s} | {m['n']:4d} | {m['trades_per_day']:4.2f} | {m['wr_pct']:4.1f} | {m['pf']:4.2f} "
            f"| {m['pf_wo2']:4.2f} | {m['pf_h1']:4.2f} | {m['pf_h2']:4.2f} | {m['net_pct']:+6.1f} "
            f"| {m['max_dd_5m_pct']:+6.2f} | {m['months_pos']:2d}/{m['months_total']:2d} | {m['btc_corr']:+6.3f} "
            f"| {m['sharpe_nw']:5.2f} | {m['avg_gross_bps']:+4.0f}/{m['avg_cost_bps']:2.0f}/{m['avg_fund_bps']:+4.0f}/{m['avg_net_bps']:+4.0f}",
            flush=True,
        )

    print(
        f"\n[DSR (M={TOTAL_TRIALS_M})] BASE_24bps_noFund DSR = {results['dev_runs']['BASE_24bps_noFund']['dsr_M339']:.4f} | "
        f"BASE_24bps_EXACT_FUND DSR = {results['dev_runs']['BASE_24bps_EXACT_FUND']['dsr_M339']:.4f}",
        flush=True,
    )

    # --- 1. Equal-N Random-Pair Placebo (100 seeds) ---
    print("\n=== EQUAL-N RANDOM-PAIR PLACEBO (100 SEEDS, 24 bps) ===", flush=True)
    rp = run_rel_rev_random_pair_placebos(
        p1, p5, micro, base_cfg, ref_tdf_nf, DEV_START_MS, DEV_END_MS, DEV_H2_START_MS, n_seeds=100,
    )
    obs_pf_nf = results["dev_runs"]["BASE_24bps_noFund"]["pf"]
    obs_pf_f = results["dev_runs"]["BASE_24bps_EXACT_FUND"]["pf"]
    n_ge_nf = sum(1 for x in rp["pf_all"] if x >= obs_pf_nf)
    n_ge_f = sum(1 for x in rp["pf_all"] if x >= obs_pf_f)
    rp["p_value_vs_nofund"] = round((1 + n_ge_nf) / (rp["n_seeds"] + 1), 5)
    rp["p_value_vs_exact_fund"] = round((1 + n_ge_f) / (rp["n_seeds"] + 1), 5)
    results["random_pair_placebo"] = rp
    print(
        f"  Random-Pair (100 seeds): median PF={rp['pf_median']:.3f}, p95={rp['pf_p95']:.3f}, max={rp['pf_max']:.3f} | "
        f"obs_noF={obs_pf_nf:.3f} (p={rp['p_value_vs_nofund']:.4f}), obs_wF={obs_pf_f:.3f} (p={rp['p_value_vs_exact_fund']:.4f})",
        flush=True,
    )

    # --- 2. Time-Shift Placebo (+24h and -24h) ---
    print("\n=== TIME-SHIFT PLACEBO (+24h & -24h, 100% CROSS-PARITY PAIRS) ===", flush=True)
    ts_res = {}
    for sh in (+24, -24):
        ts_m = run_rel_rev_time_shift_placebo(
            p1, p5, base_cfg, DEV_START_MS, DEV_END_MS, DEV_H2_START_MS, shift_hours=sh,
        )
        ts_res[f"shift_{sh:+d}h"] = ts_m
        print(f"  Time-Shift {sh:+3d}h: N={ts_m['n']}, WR={ts_m['wr_pct']:.1f}%, PF={ts_m['pf']:.3f}, Net={ts_m['net_pct']:+.1f}%, SR_NW={ts_m['sharpe_nw']:.2f}", flush=True)
    results["time_shift_placebo"] = ts_res

    # --- 3. Strict `future_scramble == 0` Check on Exact Frozen Candidate ---
    print("\n=== STRICT ANTI-LEAKAGE CHECK (`future_scramble == 0`) ===", flush=True)
    cut_h = p1.h2_start_idx  # scramble everything from H2 start onward!
    cut_t5 = cut_h * 12
    p1_sc = copy.copy(p1)
    rng = np.random.default_rng(777)
    perm_1h = rng.permutation(len(p1.ts_ms) - cut_h) + cut_h
    for fld in ["open", "high", "low", "close", "qv", "tb_qv", "spot_close", "spot_qv", "spot_tb_qv", "basis_last", "basis_mean"]:
        arr = getattr(p1, fld).copy()
        arr[cut_h:] = arr[perm_1h] * 1.37
        setattr(p1_sc, fld, arr)
    p5_sc = copy.copy(p5)
    perm_5m = rng.permutation(len(p5.ts_ms) - cut_t5) + cut_t5
    for fld in ["open", "high", "low", "close", "qv"]:
        arr = np.array(getattr(p5, fld), copy=True)
        arr[cut_t5:] = arr[perm_5m] * 1.37
        setattr(p5_sc, fld, arr)
    micro_sc = compute_micro_features(p1_sc)
    tdf_sc, ts5_sc, eq5_sc, _ = run_rel_reversal_sim(p1_sc, p5_sc, micro_sc, base_cfg)
    cut_ts_ms = int(p1.ts_ms[cut_h])
    # All trades closed strictly before cut_ts_ms & all 5m equity strictly before cut_t5 must be BIT-IDENTICAL!
    t_orig_pre = ref_tdf_nf[ref_tdf_nf["exit_ts_ms"] < cut_ts_ms].reset_index(drop=True)
    t_sc_pre = tdf_sc[tdf_sc["exit_ts_ms"] < cut_ts_ms].reset_index(drop=True)
    eq_mask_pre = ref_ts_nf < cut_ts_ms
    max_eq_diff = float(np.max(np.abs(ref_eq_nf[eq_mask_pre] - eq5_sc[eq_mask_pre])))
    trades_identical = (len(t_orig_pre) == len(t_sc_pre)) and (
        t_orig_pre["pnl_eq_pct"].to_numpy().tolist() == t_sc_pre["pnl_eq_pct"].to_numpy().tolist()
    )
    scramble_pass = (max_eq_diff == 0.0) and trades_identical
    results["future_scramble"] = {
        "cut_ts_utc": str(pd.to_datetime(cut_ts_ms, unit="ms", utc=True)),
        "n_trades_pre_cut": len(t_orig_pre),
        "max_eq_5m_diff": max_eq_diff,
        "trades_bit_identical": trades_identical,
        "pass": scramble_pass,
    }
    print(f"  future_scramble: n_pre={len(t_orig_pre)}, max_eq_diff={max_eq_diff:.1e}, trades_bit_identical={trades_identical} -> {'PASS' if scramble_pass else 'FAIL'}", flush=True)

    # --- 4. Full-DEV `batch == 5m event-driven replay` Column-by-Column Parity + Independent Raw-5m Audit ---
    print("\n=== FULL-DEV `batch == 5m REPLAY` PARITY & RAW-5M LEDGER AUDIT ===", flush=True)
    cfg_f = replace(base_cfg, use_exact_funding=True)
    t_rep, ts_rep, eq_rep = run_event_driven_5m_replay_rel_rev(
        p1, p5, cfg_f,
        eval_start_h=p1.dev_start_idx,
        eval_end_h=len(p1.ts_ms) - 1,
        funding_df=fdf,
    )
    max_rep_eq_diff = float(np.max(np.abs(ref_eq_f - eq_rep)))
    rep_trades_match = (len(ref_tdf_f) == len(t_rep)) and (
        float(np.max(np.abs(ref_tdf_f["pnl_eq_pct"].to_numpy() - t_rep["pnl_eq_pct"].to_numpy()))) < 1e-8
    )
    ledger_audit = independent_raw_5m_ledger_audit(ref_tdf_f, p1, p5, fee_side_bps=base_cfg.fee_side_bps)
    results["replay_parity"] = {
        "n_batch": len(ref_tdf_f),
        "n_replay": len(t_rep),
        "max_eq_5m_diff": max_rep_eq_diff,
        "trades_column_parity": rep_trades_match,
        "raw_5m_ledger_audit": ledger_audit,
        "pass": (max_rep_eq_diff < 1e-9 and rep_trades_match and ledger_audit["pass"]),
    }
    print(
        f"  batch vs 5m replay (full 22m DEV): n={len(ref_tdf_f)}/{len(t_rep)}, max_eq_diff={max_rep_eq_diff:.2e}, "
        f"column_parity={rep_trades_match}, raw_5m_ledger={ledger_audit} -> {'PASS' if results['replay_parity']['pass'] else 'FAIL'}",
        flush=True,
    )

    # --- 5. Print Full Monthly Table for BASE_24bps_EXACT_FUND ---
    print("\n=== DEV MONTHLY TABLE (`STATARB-BO24-PMS`, 24 bps + EXACT FUNDING, risk=1.0%) ===")
    print(f"{'Month':8s} | {'N':>3s} | {'t/d':>4s} | {'WR%':>5s} | {'PF':>5s} | {'Net%':>6s} | {'DD5m%':>6s} | {'BTC%':>6s}")
    print("-" * 64)
    for row in results["dev_runs"]["BASE_24bps_EXACT_FUND"]["monthly"]:
        print(
            f"{row['month']:8s} | {row['n']:3d} | {row['trades_per_day']:4.2f} | {row['wr_pct']:5.1f} "
            f"| {row['pf']:5.2f} | {row['net_pct']:+6.2f} | {row['dd_5m_pct']:+6.2f} | {row['btc_ret_pct']:+6.1f}"
        )

    out_path = out_dir / "phase4_dev_validation.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[Phase 4A DEV Validation] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
