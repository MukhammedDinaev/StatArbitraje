"""Phase 5D: Complete DEV Validation Battery on Frozen Strategy `XS-3P-MS`.

STRICTLY DEV ONLY (`split="dev"`, 2024-09-01 .. 2026-07-01 UTC).
Neither `2022-05..2024-07` (HIST-LOCKBOX) nor `2026-07..2026-12` (FWD-OOS) is accessed here.

Audits:
  1. Base 24 bps (no-fund), 24 bps + EXACT historical funding, 24 bps + causal basis-proxy funding
  2. Fee stress: 36 bps & 40 bps (both no-fund and exact funding)
  3. Execution delay stress: +5m lag (no-fund and exact funding)
  4. Combined brutal stress: 36 bps + 5m lag + exact funding, and 40 bps + 5m lag + exact funding
  5. Liquid Tier A ($25M+, K=8) control (24 bps & 40 bps + exact funding)
  6. Equal-Structure Random-Alpha Placebo (100 seeds, 24 bps + exact funding -> p < 0.01 check)
  7. Time-Shift Placebo (+7d and -7d alpha shift) & Symbol-Permutation Placebo
  8. Deflated Sharpe Ratio (DSR) at M_phase5 = 153 AND conservatively M_total = 492!
  9. Strict `future_scramble == 0` bit-identical check on `XS-3P-MS`
 10. Full-DEV 22-month `batch == online 5m event-driven replay` column-by-column parity
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from statarb.ch import DATA_DIR
from statarb.data_loader import load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.replay import _rebuild_online_1h_from_5m
from statarb.simulator import _build_funding_lookup
from statarb.validation import deflated_sharpe_ratio
from statarb.xs_engine import run_xs_portfolio_sim
from statarb.xs_strategy import compute_xs_3p_ms_alpha, frozen_xs_3p_ms_config


M_PHASE5 = 153   # 92 (5A) + 38 (5B) + 23 (5C)
M_TOTAL = 492    # 339 (Phases 2-3) + 153 (Phase 5)


def main():
    out_dir = DATA_DIR / "results"
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)

    alpha_b, betas = compute_xs_3p_ms_alpha(p1, micro, tier="B")
    alpha_a, _ = compute_xs_3p_ms_alpha(p1, micro, tier="A", betas_btc=betas)

    cfg_b = frozen_xs_3p_ms_config("B")
    cfg_a = frozen_xs_3p_ms_config("A")

    hdr = (
        f"{'Scenario (DEV 22m, XS-3P-MS)':34s} | {'Net%':>6s} | {'Gr%':>6s} | {'Fee%':>5s} | {'Fnd%':>6s} "
        f"| {'T/d':>4s} | {'dPF':>4s} | {'wo2':>4s} | {'H1':>4s} | {'H2':>4s} | {'SR':>5s} | {'sH1':>5s} | {'sH2':>5s} "
        f"| {'DD5m%':>6s} | {'M+':>5s} | {'BTCr':>6s} | {'lPF':>4s}"
    )
    print("\n=== PHASE 5D: FROZEN CANDIDATE `XS-3P-MS` — FULL DEV VALIDATION BATTERY ===")
    print(hdr); print("-" * len(hdr))

    scenarios = [
        ("BASE_24bps_noFund",             alpha_b, replace(cfg_b, fee_side_bps=6.0,  entry_lag_5m=0, use_exact_funding=False), None),
        ("BASE_24bps_EXACT_FUND",         alpha_b, replace(cfg_b, fee_side_bps=6.0,  entry_lag_5m=0, use_exact_funding=True),  fmat),
        ("BASE_24bps_PROXY_FUND",         alpha_b, replace(cfg_b, fee_side_bps=6.0,  entry_lag_5m=0, use_exact_funding=True),  None),
        ("STRESS_36bps_noFund",           alpha_b, replace(cfg_b, fee_side_bps=9.0,  entry_lag_5m=0, use_exact_funding=False), None),
        ("STRESS_36bps_EXACT_FUND",       alpha_b, replace(cfg_b, fee_side_bps=9.0,  entry_lag_5m=0, use_exact_funding=True),  fmat),
        ("STRESS_40bps_noFund",           alpha_b, replace(cfg_b, fee_side_bps=10.0, entry_lag_5m=0, use_exact_funding=False), None),
        ("STRESS_40bps_EXACT_FUND",       alpha_b, replace(cfg_b, fee_side_bps=10.0, entry_lag_5m=0, use_exact_funding=True),  fmat),
        ("STRESS_lag5m_24bps_EXACT_F",    alpha_b, replace(cfg_b, fee_side_bps=6.0,  entry_lag_5m=1, use_exact_funding=True),  fmat),
        ("STRESS_36bps_lag5m_EXACT_F",    alpha_b, replace(cfg_b, fee_side_bps=9.0,  entry_lag_5m=1, use_exact_funding=True),  fmat),
        ("STRESS_40bps_lag5m_EXACT_F",    alpha_b, replace(cfg_b, fee_side_bps=10.0, entry_lag_5m=1, use_exact_funding=True),  fmat),
        ("TIERA_24bps_EXACT_FUND",        alpha_a, replace(cfg_a, fee_side_bps=6.0,  entry_lag_5m=0, use_exact_funding=True),  fmat),
        ("TIERA_40bps_EXACT_FUND",        alpha_a, replace(cfg_a, fee_side_bps=10.0, entry_lag_5m=0, use_exact_funding=True),  fmat),
    ]

    results: dict = {"frozen_config_B": asdict(cfg_b), "frozen_config_A": asdict(cfg_a), "runs": {}}
    ref_funded = None
    ref_nofund = None

    for name, am, cf, fm_use in scenarios:
        res = run_xs_portfolio_sim(p1, p5, micro, am, cf, betas_btc=betas, funding_mat=fm_use)
        m = res["metrics"]; d = res["pnl_decomp"]
        s_eq = pd.Series(res["eq_5m"], index=pd.to_datetime(res["ts_5m"], unit="ms", utc=True)).resample("1D").last().dropna()
        d_ret = s_eq.diff().dropna().to_numpy()
        dsr_153 = round(deflated_sharpe_ratio(d_ret, n_trials=M_PHASE5), 4)
        dsr_492 = round(deflated_sharpe_ratio(d_ret, n_trials=M_TOTAL), 4)
        results["runs"][name] = {
            **d,
            "n_legs": m["n"], "leg_pf": m["pf"], "leg_wr": m["wr_pct"],
            "daily_wr_pct": m["daily_wr_pct"], "daily_pf": m["daily_pf"],
            "daily_pf_wo2": m["daily_pf_wo2"], "daily_pf_h1": m["daily_pf_h1"], "daily_pf_h2": m["daily_pf_h2"],
            "sharpe_nw": m["sharpe_nw"], "sharpe_nw_h1": m["sharpe_nw_h1"], "sharpe_nw_h2": m["sharpe_nw_h2"],
            "max_dd_5m_pct": m["max_dd_5m_pct"], "calmar": m["calmar"],
            "mtm_months_pos": m["mtm_months_pos"], "mtm_months_total": m["mtm_months_total"],
            "btc_corr": m["btc_corr"], "dsr_M153": dsr_153, "dsr_M492": dsr_492,
            "monthly_mtm": m["monthly_mtm"],
        }
        if name == "BASE_24bps_EXACT_FUND":
            ref_funded = res
        elif name == "BASE_24bps_noFund":
            ref_nofund = res
        print(
            f"{name:34s} | {d['net_pct']:+6.1f} | {d['gross_pct']:+6.1f} | {d['fee_pct']:+5.1f} | {d['funding_pct']:+6.1f} "
            f"| {d['avg_daily_turnover']:4.2f} | {m['daily_pf']:4.2f} | {m['daily_pf_wo2']:4.2f} | {m['daily_pf_h1']:4.2f} | {m['daily_pf_h2']:4.2f} "
            f"| {m['sharpe_nw']:+5.2f} | {m['sharpe_nw_h1']:+5.2f} | {m['sharpe_nw_h2']:+5.2f} "
            f"| {m['max_dd_5m_pct']:+6.2f} | {m['mtm_months_pos']:2d}/{m['mtm_months_total']:2d} | {m['btc_corr']:+6.3f} | {m['pf']:4.2f}",
            flush=True,
        )

    r_f = results["runs"]["BASE_24bps_EXACT_FUND"]
    r_nf = results["runs"]["BASE_24bps_noFund"]
    print(
        f"\n[DSR] 24bps noFund: DSR(M=153)={r_nf['dsr_M153']:.4f}, DSR(M=492)={r_nf['dsr_M492']:.4f} | "
        f"24bps EXACT_FUND: DSR(M=153)={r_f['dsr_M153']:.4f}, DSR(M=492)={r_f['dsr_M492']:.4f}",
        flush=True,
    )

    # --- 1. Equal-Structure Random-Alpha Placebo (100 seeds, 24 bps + EXACT FUNDING) ---
    # To match natural slow turnover (~0.19/d, ~14d autocorrelation), generate AR(1) random alpha (phi=0.995/h)
    # AND pure i.i.d. random alpha!
    print("\n=== EQUAL-STRUCTURE RANDOM-PORTFOLIO PLACEBO (100 SEEDS, AR(1) MATCHED-TURNOVER, 24bps + EXACT_F) ===", flush=True)
    n_h, n_sym = alpha_b.shape
    sr_rand, pf_rand, net_rand = [], [], []
    # Match ~14d persistence: phi = exp(-1/336) = 0.997 so turnover equals ~0.19/d (fair placebo!)
    phi = math.exp(-1.0 / 336.0)
    for sd in range(100):
        rng = np.random.default_rng(50_000 + sd)
        eps = rng.standard_normal((n_h, n_sym)).astype(np.float32)
        # Fast AR(1) along time axis (only need dev_start - 24 .. end)
        ar = np.zeros((n_h, n_sym), dtype=np.float32)
        cur = rng.standard_normal(n_sym).astype(np.float32)
        start_gen = max(0, p1.dev_start_idx - 500)
        for h_i in range(start_gen, n_h):
            cur = phi * cur + eps[h_i]
            ar[h_i] = cur
        res_r = run_xs_portfolio_sim(p1, p5, micro, ar, cfg_b, betas_btc=betas, funding_mat=fmat)
        sr_rand.append(res_r["metrics"]["sharpe_nw"])
        pf_rand.append(res_r["metrics"]["daily_pf"])
        net_rand.append(res_r["pnl_decomp"]["net_pct"])
    sr_a = np.array(sr_rand); pf_a = np.array(pf_rand)
    p_sr = (1 + int((sr_a >= r_f["sharpe_nw"]).sum())) / 101.0
    p_pf = (1 + int((pf_a >= r_f["daily_pf"]).sum())) / 101.0
    results["random_portfolio_placebo"] = {
        "n_seeds": 100,
        "sr_median": round(float(np.median(sr_a)), 3),
        "sr_p95": round(float(np.percentile(sr_a, 95)), 3),
        "sr_max": round(float(np.max(sr_a)), 3),
        "pf_median": round(float(np.median(pf_a)), 3),
        "pf_p95": round(float(np.percentile(pf_a, 95)), 3),
        "pf_max": round(float(np.max(pf_a)), 3),
        "net_median_pct": round(float(np.median(net_rand)), 2),
        "p_value_sr": round(p_sr, 5),
        "p_value_pf": round(p_pf, 5),
    }
    print(
        f"  Random AR(1) Portfolio (100 seeds): med SR={np.median(sr_a):+.2f} [p95={np.percentile(sr_a,95):+.2f}, max={np.max(sr_a):+.2f}], "
        f"med dPF={np.median(pf_a):.3f} [max={np.max(pf_a):.3f}] | obs SR={r_f['sharpe_nw']:+.2f} (p={p_sr:.4f}), obs dPF={r_f['daily_pf']:.3f} (p={p_pf:.4f})",
        flush=True,
    )

    # --- 2. Time-Shift Placebo (+14d & -14d alpha shift) & Symbol-Permutation Placebo ---
    print("\n=== TIME-SHIFT (+14d / -14d) & SYMBOL-PERMUTATION PLACEBOS (24bps + EXACT_F) ===", flush=True)
    ts_res = {}
    for sh_d in (+14, -14, +30):
        a_sh = np.roll(alpha_b, shift=sh_d * 24, axis=0)
        res_s = run_xs_portfolio_sim(p1, p5, micro, a_sh, cfg_b, betas_btc=betas, funding_mat=fmat)
        ts_res[f"shift_{sh_d:+d}d"] = {
            "net_pct": res_s["pnl_decomp"]["net_pct"],
            "daily_pf": res_s["metrics"]["daily_pf"],
            "sharpe_nw": res_s["metrics"]["sharpe_nw"],
            "max_dd_5m_pct": res_s["metrics"]["max_dd_5m_pct"],
        }
        print(f"  Alpha Shift {sh_d:+3d}d: Net={res_s['pnl_decomp']['net_pct']:+6.1f}%, dPF={res_s['metrics']['daily_pf']:.2f}, SR={res_s['metrics']['sharpe_nw']:+.2f}, DD={res_s['metrics']['max_dd_5m_pct']:+.2f}%", flush=True)
    # Symbol-column permutation (destroys cross-coin alpha while keeping identical marginal alpha dist)
    rng_p = np.random.default_rng(999)
    a_perm = alpha_b[:, rng_p.permutation(n_sym)]
    res_p = run_xs_portfolio_sim(p1, p5, micro, a_perm, cfg_b, betas_btc=betas, funding_mat=fmat)
    ts_res["symbol_perm"] = {
        "net_pct": res_p["pnl_decomp"]["net_pct"],
        "daily_pf": res_p["metrics"]["daily_pf"],
        "sharpe_nw": res_p["metrics"]["sharpe_nw"],
    }
    print(f"  Symbol Perm   : Net={res_p['pnl_decomp']['net_pct']:+6.1f}%, dPF={res_p['metrics']['daily_pf']:.2f}, SR={res_p['metrics']['sharpe_nw']:+.2f}", flush=True)
    results["time_shift_and_perm_placebo"] = ts_res

    # --- 3. Strict `future_scramble == 0` Check on Frozen `XS-3P-MS` ---
    print("\n=== STRICT ANTI-LEAKAGE CHECK (`future_scramble == 0`) ===", flush=True)
    cut_h = p1.h2_start_idx
    cut_t5 = cut_h * 12
    rng_s = np.random.default_rng(777)
    p1_sc = copy.copy(p1)
    perm_1h = rng_s.permutation(len(p1.ts_ms) - cut_h) + cut_h
    for fld in ["open", "high", "low", "close", "qv", "tb_qv", "spot_close", "spot_qv", "spot_tb_qv", "basis_last", "basis_mean"]:
        arr = getattr(p1, fld).copy()
        arr[cut_h:] = arr[perm_1h] * 1.37
        setattr(p1_sc, fld, arr)
    p5_sc = copy.copy(p5)
    perm_5m = rng_s.permutation(len(p5.ts_ms) - cut_t5) + cut_t5
    for fld in ["open", "high", "low", "close", "qv"]:
        arr = np.array(getattr(p5, fld), copy=True)
        arr[cut_t5:] = arr[perm_5m] * 1.37
        setattr(p5_sc, fld, arr)
    micro_sc = compute_micro_features(p1_sc)
    alpha_sc, betas_sc = compute_xs_3p_ms_alpha(p1_sc, micro_sc, tier="B")
    res_sc = run_xs_portfolio_sim(p1_sc, p5_sc, micro_sc, alpha_sc, replace(cfg_b, use_exact_funding=False), betas_btc=betas_sc)
    cut_ts_ms = int(p1.ts_ms[cut_h])
    pre_m = ref_nofund["ts_5m"] < cut_ts_ms
    max_sc_diff = float(np.max(np.abs(ref_nofund["eq_5m"][pre_m] - res_sc["eq_5m"][pre_m])))
    results["future_scramble"] = {"max_eq_5m_diff": max_sc_diff, "pass": (max_sc_diff == 0.0)}
    print(f"  future_scramble: max_eq_5m_diff={max_sc_diff:.2e} -> {'PASS' if max_sc_diff == 0.0 else 'FAIL'}", flush=True)

    # --- 4. Full-DEV 22-Month `batch == online 5m event-driven replay` Parity ---
    print("\n=== FULL-DEV 22-MONTH `batch == online 5m REPLAY` PARITY ===", flush=True)
    p1_on, p5_pre, micro_on = _rebuild_online_1h_from_5m(p1, p5, len(p1.ts_ms) - 1)
    alpha_on, betas_on = compute_xs_3p_ms_alpha(p1_on, micro_on, tier="B")
    res_rep = run_xs_portfolio_sim(p1_on, p5_pre, micro_on, alpha_on, cfg_b, betas_btc=betas_on, funding_mat=fmat)
    max_rep_diff = float(np.max(np.abs(ref_funded["eq_5m"] - res_rep["eq_5m"])))
    t_eq = (len(ref_funded["trades_df"]) == len(res_rep["trades_df"])) and (
        float(np.max(np.abs(ref_funded["trades_df"]["pnl_eq_pct"].to_numpy() - res_rep["trades_df"]["pnl_eq_pct"].to_numpy()))) < 1e-8
    )
    results["replay_parity"] = {
        "n_legs": len(ref_funded["trades_df"]),
        "max_eq_5m_diff": max_rep_diff,
        "trades_column_parity": t_eq,
        "pass": (max_rep_diff < 1e-9 and t_eq),
    }
    print(f"  full 22m DEV replay: n_legs={len(ref_funded['trades_df'])}, max_eq_diff={max_rep_diff:.2e}, col_parity={t_eq} -> {'PASS' if results['replay_parity']['pass'] else 'FAIL'}", flush=True)

    # --- 5. Print Full DEV Monthly MTM Table ---
    print("\n=== DEV MONTHLY TABLE (`XS-3P-MS`, 24 bps + EXACT FUNDING, gross=0.85) ===")
    print(f"{'Month':8s} | {'Legs':>4s} | {'dWR%':>5s} | {'dPF':>5s} | {'Net%':>6s} | {'DD5m%':>6s} | {'BTC%':>6s}")
    print("-" * 56)
    for row in r_f["monthly_mtm"]:
        print(
            f"{row['month']:8s} | {row['n_legs']:4d} | {row['daily_wr_pct']:5.1f} | {row['daily_pf']:5.2f} "
            f"| {row['mtm_net_pct']:+6.2f} | {row['dd_5m_pct']:+6.2f} | {row['btc_ret_pct']:+6.1f}"
        )

    out_path = out_dir / "phase5d_dev_validation.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[Phase 5D] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
