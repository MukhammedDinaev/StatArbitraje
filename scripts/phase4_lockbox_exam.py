"""Phase 4B: SINGLE-SHOT BLIND LOCKBOX EXAM (2026-07-01 00:00 .. 2026-12-03 16:00 UTC).

STRICT PROTOCOL:
- Imports the exact frozen candidate `STATARB-BO24-PMS` locked in `specs/03-microstructure-exits.md`
  and validated on DEV in `scripts/phase4_dev_validation.py`.
- Zero parameter changes. Executed EXACTLY ONCE.
- Evaluates strictly on `[LOCKBOX_START_MS, LOCKBOX_END_MS)` (starting with clean equity = 1.0000
  at `2026-07-01 00:00 UTC`, using trailing June 2026 bars solely for causal 21d graph / 14d vol).
- Audits:
    1. Base 24 bps (no-fund)
    2. Base 24 bps + Funding (exact `binance.funding_rate` for Jul-Sep 2026 + calibrated basis proxy Oct-Dec 2026)
    3. Stress 36 bps & 40 bps (no-fund AND with funding)
    4. Stress +5m entry delay (no-fund AND with funding)
    5. Combined stress (36 bps + 5m lag + funding)
    6. Lockbox Equal-N Random-Pair Placebo (100 seeds)
    7. Full Lockbox `batch == 5m event-driven replay` column-by-column parity
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase4_dev_validation import frozen_candidate_config, independent_raw_5m_ledger_audit  # noqa: E402

from statarb.ch import DATA_DIR
from statarb.data_loader import (
    LOCKBOX_END_MS,
    LOCKBOX_START_MS,
    load_funding_rates,
    load_panel_1h,
    load_panel_5m,
)
from statarb.microstructure import compute_micro_features
from statarb.placebos import run_rel_rev_random_pair_placebos
from statarb.rel_reversal_pairs import run_rel_reversal_sim
from statarb.replay import run_event_driven_5m_replay_rel_rev
from statarb.validation import evaluate_backtest


def main():
    out_dir = DATA_DIR / "results"
    print("[LOCKBOX] Opening sealed LOCKBOX (2026-07-01 .. 2026-12-03 UTC) — SINGLE-SHOT BLIND EXAM", flush=True)

    p1 = load_panel_1h("full_lockbox", allow_lockbox=True)
    p5 = load_panel_5m("full_lockbox", mmap=True, allow_lockbox=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    btc_idx = p1.sym_to_idx["BTCUSDT"]
    btc_5m = p5.close[:, btc_idx]

    lb_start_h = int(np.searchsorted(p1.ts_ms, LOCKBOX_START_MS))
    lb_end_h = len(p1.ts_ms) - 1
    lb_end_ms = int(p5.ts_ms[-1]) + 300_000
    print(
        f"[LOCKBOX] Grid: lb_start_h={lb_start_h} ({pd.to_datetime(p1.ts_ms[lb_start_h], unit='ms', utc=True)}), "
        f"lb_end_h={lb_end_h} ({pd.to_datetime(p1.ts_ms[lb_end_h], unit='ms', utc=True)}), "
        f"days={(lb_end_ms - LOCKBOX_START_MS)/86_400_000:.1f}",
        flush=True,
    )

    base_cfg = frozen_candidate_config()
    _, _, _, g_cache = run_rel_reversal_sim(
        p1, p5, micro, base_cfg, eval_start_h=lb_start_h, eval_end_h=lb_end_h, return_graphs=True,
    )

    hdr = (
        f"{'LOCKBOX Scenario (5m)':34s} | {'N':>4s} | {'t/d':>4s} | {'WR%':>4s} | {'PF':>4s} | {'wo2':>4s} "
        f"| {'Net%':>6s} | {'DD5m%':>6s} | {'M+':>5s} | {'BTCr':>6s} | {'SR_NW':>5s} | {'Gr/C/F/Nt bps':>18s}"
    )
    print("\n=== BLIND LOCKBOX EXAM: `STATARB-BO24-PMS` (FROZEN) ===")
    print(hdr)
    print("-" * len(hdr))

    scenarios = [
        ("LB_BASE_24bps_noFund",          replace(base_cfg, fee_side_bps=6.0, entry_lag_5m=0, use_exact_funding=False), None),
        ("LB_BASE_24bps_FUNDED",          replace(base_cfg, fee_side_bps=6.0, entry_lag_5m=0, use_exact_funding=True),  fdf),
        ("LB_STRESS_36bps_noFund",        replace(base_cfg, fee_side_bps=9.0, entry_lag_5m=0, use_exact_funding=False), None),
        ("LB_STRESS_36bps_FUNDED",        replace(base_cfg, fee_side_bps=9.0, entry_lag_5m=0, use_exact_funding=True),  fdf),
        ("LB_STRESS_40bps_noFund",        replace(base_cfg, fee_side_bps=10.0, entry_lag_5m=0, use_exact_funding=False), None),
        ("LB_STRESS_40bps_FUNDED",        replace(base_cfg, fee_side_bps=10.0, entry_lag_5m=0, use_exact_funding=True),  fdf),
        ("LB_STRESS_lag5m_24bps_noFund",  replace(base_cfg, fee_side_bps=6.0, entry_lag_5m=1, use_exact_funding=False), None),
        ("LB_STRESS_lag5m_24bps_FUNDED",  replace(base_cfg, fee_side_bps=6.0, entry_lag_5m=1, use_exact_funding=True),  fdf),
        ("LB_STRESS_36bps_lag5m_FUNDED",  replace(base_cfg, fee_side_bps=9.0, entry_lag_5m=1, use_exact_funding=True),  fdf),
        ("LB_CONTROL_PeerTwinK3_24bps",   replace(base_cfg, architecture="peer_twin", k_peers=3, use_exact_funding=False), None),
        ("LB_CONTROL_PeerTwinK3_FUNDED",  replace(base_cfg, architecture="peer_twin", k_peers=3, use_exact_funding=True),  fdf),
    ]

    results = {
        "frozen_config": asdict(base_cfg),
        "lockbox_start_utc": str(pd.to_datetime(LOCKBOX_START_MS, unit="ms", utc=True)),
        "lockbox_end_utc": str(pd.to_datetime(lb_end_ms, unit="ms", utc=True)),
        "runs": {},
    }

    ref_tdf_nf = None
    ref_tdf_f = None
    ref_eq_f = None

    for name, cfg_i, f_use in scenarios:
        tdf, ts5, eq5, _ = run_rel_reversal_sim(
            p1, p5, micro, cfg_i,
            eval_start_h=lb_start_h,
            eval_end_h=lb_end_h,
            funding_df=f_use,
            precomputed_graphs=g_cache,
        )
        m = evaluate_backtest(tdf, ts5, eq5, p5.ts_ms, btc_5m, LOCKBOX_START_MS, lb_end_ms, h2_split_ms=None)
        m["avg_fund_bps"] = round(float(tdf["funding_bps"].mean()), 1) if len(tdf) else 0.0
        results["runs"][name] = m
        if name == "LB_BASE_24bps_noFund":
            ref_tdf_nf = tdf
        elif name == "LB_BASE_24bps_FUNDED":
            ref_tdf_f, ref_eq_f = tdf, eq5
        print(
            f"{name:34s} | {m['n']:4d} | {m['trades_per_day']:4.2f} | {m['wr_pct']:4.1f} | {m['pf']:4.2f} "
            f"| {m['pf_wo2']:4.2f} | {m['net_pct']:+6.1f} | {m['max_dd_5m_pct']:+6.2f} "
            f"| {m['months_pos']:2d}/{m['months_total']:2d} | {m['btc_corr']:+6.3f} | {m['sharpe_nw']:5.2f} "
            f"| {m['avg_gross_bps']:+4.0f}/{m['avg_cost_bps']:2.0f}/{m['avg_fund_bps']:+4.0f}/{m['avg_net_bps']:+4.0f}",
            flush=True,
        )

    # Funding sub-period split: Jul-Sep (exact binance.funding_rate) vs Oct-Dec (calibrated proxy)
    cut_f_ms = int(pd.Timestamp("2026-10-01 00:00:00", tz="UTC").value // 10**6)
    if ref_tdf_f is not None and len(ref_tdf_f) > 0:
        for lbl, sub in [
            ("Jul-Sep 2026 (EXACT funding_rate)", ref_tdf_f[ref_tdf_f["entry_ts_ms"] < cut_f_ms]),
            ("Oct-Dec 2026 (basis proxy funding)", ref_tdf_f[ref_tdf_f["entry_ts_ms"] >= cut_f_ms]),
        ]:
            p = sub["pnl_eq_pct"].to_numpy()
            pf = float(p[p > 0].sum() / max(-p[p < 0].sum(), 1e-9)) if len(p) else 0.0
            print(
                f"  [{lbl}]: N={len(sub)}, WR={(p>0).mean()*100 if len(p) else 0:.1f}%, PF={pf:.2f}, "
                f"Net={p.sum():+.2f}%, Gr={sub['gross_bps'].mean() if len(sub) else 0:+.0f}, "
                f"F={sub['funding_bps'].mean() if len(sub) else 0:+.0f}, Nt={sub['net_bps'].mean() if len(sub) else 0:+.0f} bps",
                flush=True,
            )

    # Lockbox Monthly Table (both no-fund and funded)
    for key_lbl in ("LB_BASE_24bps_noFund", "LB_BASE_24bps_FUNDED"):
        print(f"\n=== LOCKBOX MONTHLY TABLE ({key_lbl}) ===")
        print(f"{'Month':8s} | {'N':>3s} | {'t/d':>4s} | {'WR%':>5s} | {'PF':>5s} | {'Net%':>6s} | {'DD5m%':>6s} | {'BTC%':>6s}")
        print("-" * 64)
        for row in results["runs"][key_lbl]["monthly"]:
            print(
                f"{row['month']:8s} | {row['n']:3d} | {row['trades_per_day']:4.2f} | {row['wr_pct']:5.1f} "
                f"| {row['pf']:5.2f} | {row['net_pct']:+6.2f} | {row['dd_5m_pct']:+6.2f} | {row['btc_ret_pct']:+6.1f}"
            )

    # Lockbox Equal-N Random-Pair Placebo (100 seeds)
    if ref_tdf_nf is not None and len(ref_tdf_nf) > 0:
        rp = run_rel_rev_random_pair_placebos(
            p1, p5, micro, base_cfg, ref_tdf_nf, LOCKBOX_START_MS, lb_end_ms, h2_split_ms=None, n_seeds=100,
        )
        obs_nf = results["runs"]["LB_BASE_24bps_noFund"]["pf"]
        obs_f = results["runs"]["LB_BASE_24bps_FUNDED"]["pf"]
        rp["p_value_vs_nofund"] = round((1 + sum(1 for x in rp["pf_all"] if x >= obs_nf)) / 101, 5)
        rp["p_value_vs_funded"] = round((1 + sum(1 for x in rp["pf_all"] if x >= obs_f)) / 101, 5)
        results["lockbox_random_pair_placebo"] = rp
        print(
            f"\n[LOCKBOX Random-Pair 100 seeds]: med PF={rp['pf_median']:.3f}, p95={rp['pf_p95']:.3f}, max={rp['pf_max']:.3f} | "
            f"obs_noF={obs_nf:.3f} (p={rp['p_value_vs_nofund']:.4f}), obs_F={obs_f:.3f} (p={rp['p_value_vs_funded']:.4f})",
            flush=True,
        )

    # Lockbox full `batch == 5m event-driven replay` parity
    cfg_f = replace(base_cfg, use_exact_funding=True)
    t_rep, ts_rep, eq_rep = run_event_driven_5m_replay_rel_rev(
        p1, p5, cfg_f, eval_start_h=lb_start_h, eval_end_h=lb_end_h, funding_df=fdf,
    )
    max_eq_diff = float(np.max(np.abs(ref_eq_f - eq_rep)))
    col_parity = (len(ref_tdf_f) == len(t_rep)) and (
        len(t_rep) == 0 or float(np.max(np.abs(ref_tdf_f["pnl_eq_pct"].to_numpy() - t_rep["pnl_eq_pct"].to_numpy()))) < 1e-8
    )
    ledger = independent_raw_5m_ledger_audit(ref_tdf_f, p1, p5, fee_side_bps=base_cfg.fee_side_bps) if len(ref_tdf_f) else {}
    results["lockbox_replay_parity"] = {
        "n_batch": len(ref_tdf_f),
        "n_replay": len(t_rep),
        "max_eq_5m_diff": max_eq_diff,
        "column_parity": col_parity,
        "ledger": ledger,
    }
    print(
        f"[LOCKBOX 5m Replay Parity]: n={len(ref_tdf_f)}/{len(t_rep)}, max_eq_diff={max_eq_diff:.2e}, "
        f"col_parity={col_parity}, max_coin_conc={ledger.get('max_concurrent_pairs_per_coin', 0)}",
        flush=True,
    )

    # Save trade ledger for full reproducibility & audit
    if ref_tdf_f is not None:
        ref_tdf_f.to_parquet(out_dir / "lockbox_trades_funded.parquet", index=False)
    out_path = out_dir / "phase4_lockbox_exam.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[LOCKBOX] Saved single-shot blind exam -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
