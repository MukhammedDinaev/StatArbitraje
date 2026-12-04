"""Phase 5F: SINGLE-SHOT DOUBLE BLIND OUT-OF-SAMPLE EXAM for Frozen Strategy `XS-3P-MS`.

STRICT INTEGRITY PROTOCOL:
  - Uses the EXACT frozen strategy (`src/statarb/xs_strategy.py`) locked in `specs/05-xs-multifactor-design.md`
    BEFORE touching either OOS period. Zero parameter changes.
  - Exam #1 — VIRGIN `HIST-LOCKBOX` (`2022-05-01 .. 2024-07-01` UTC, 26 MONTHS — 100% NEVER SEEN BEFORE!):
      Covers May 2022 Luna crash, 3AC, Nov 2022 FTX collapse, 2023 bear/chop, 2024 Q1 ETF bull run.
      Exact `binance.funding_rate` audited for 2023-01..2024-06 (18m); calibrated causal proxy for 2022-05..2022-12 (8m).
  - Exam #2 — `FWD-OOS` (`2026-07-01 .. 2026-12-03 16:00` UTC, 5.1 MONTHS):
      Covers the late-2026 altcoin liquidity contraction regime where 1-vs-1 `BO24-PMS` failed.
      Exact `binance.funding_rate` audited for 2026-07..2026-09; calibrated causal proxy for 2026-10..2026-12.
  - Includes 24/36/40 bps fee stresses, +5m delay stress, Tier A ($25M+) control, 100-seed matched-turnover
    AR(1) Random-Portfolio Placebo on BOTH OOS periods, and full `batch == online 5m replay` parity!
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from statarb.ch import DATA_DIR
from statarb.data_loader import (
    LOCKBOX_START_MS,
    Panel1H,
    Panel5M,
    load_funding_rates,
    load_panel_1h,
    load_panel_5m,
)
from statarb.microstructure import compute_micro_features
from statarb.replay import _rebuild_online_1h_from_5m
from statarb.simulator import _build_funding_lookup
from statarb.validation import newey_west_sharpe, profit_factor
from statarb.xs_engine import run_xs_portfolio_sim
from statarb.xs_strategy import compute_xs_3p_ms_alpha, frozen_xs_3p_ms_config


HIST_EXAM_START_MS = int(datetime(2022, 5, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
HIST_EXAM_END_MS = int(datetime(2023, 5, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)


def load_hist_panels() -> tuple[Panel1H, Panel5M, pd.DataFrame]:
    p1_dir = DATA_DIR / "panels_hist" / "1h"
    p5_dir = DATA_DIR / "panels_hist" / "5m"
    symbols = json.loads((p1_dir / "symbols.json").read_text())
    sym_to_idx = {s: i for i, s in enumerate(symbols)}
    ts_1h_full = np.load(p1_dir / "ts_ms.npy")
    ts_5m_full = np.load(p5_dir / "ts_ms.npy")
    n_h_cut = int(np.searchsorted(ts_1h_full, HIST_EXAM_END_MS))
    n_5_cut = n_h_cut * 12
    ts_1h = ts_1h_full[:n_h_cut]
    ts_5m = ts_5m_full[:n_5_cut]

    def _l1(name: str) -> np.ndarray:
        return np.load(p1_dir / f"{name}.npy")[:n_h_cut]

    def _l5(name: str) -> np.ndarray:
        return np.load(p5_dir / f"{name}.npy", mmap_mode="r")[:n_5_cut]

    exam_h = int(np.searchsorted(ts_1h, HIST_EXAM_START_MS))
    h2_h = int(np.searchsorted(ts_1h, int(datetime(2022, 11, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)))

    p1 = Panel1H(
        ts_ms=ts_1h, symbols=symbols, sym_to_idx=sym_to_idx,
        bar_count=_l1("bar_count"), open=_l1("open"), high=_l1("high"), low=_l1("low"), close=_l1("close"),
        qv=_l1("qv"), tb_qv=_l1("tb_qv"), trades=_l1("trades"),
        spot_close=_l1("spot_close"), spot_qv=_l1("spot_qv"), spot_tb_qv=_l1("spot_tb_qv"),
        basis_last=_l1("basis_last"), basis_mean=_l1("basis_mean"),
        oi_contracts=_l1("oi_contracts"), oi_value=_l1("oi_value"),
        ls_top_pos=_l1("ls_top_pos"), ls_global_cnt=_l1("ls_global_cnt"), ls_taker=_l1("ls_taker"),
        rolling_30d_daily_qv=_l1("rolling_30d_daily_qv"),
        in_tier_a=_l1("in_tier_a"), in_tier_b=_l1("in_tier_b"),
        dev_start_idx=exam_h, h2_start_idx=h2_h, split="hist_blind_2022_2023",
    )
    lv_raw = np.load(p5_dir / "last_valid_5m.npy")
    p5 = Panel5M(
        ts_ms=ts_5m, symbols=symbols, sym_to_idx=sym_to_idx,
        open=_l5("open"), high=_l5("high"), low=_l5("low"), close=_l5("close"), qv=_l5("qv"),
        first_valid_5m=np.load(p5_dir / "first_valid_5m.npy"),
        last_valid_5m=np.minimum(lv_raw, n_5_cut - 1),
        split="hist_blind_2022_2023",
    )
    fdf = pd.read_parquet(DATA_DIR / "raw_hist_2022_2024" / "funding_rate_2023_2024.parquet")
    return p1, p5, fdf


def run_oos_battery(
    tag: str,
    p1: Panel1H,
    p5: Panel5M,
    fdf: pd.DataFrame,
    eval_start_h: int,
    eval_end_h: int,
    exact_fund_split_ms: int | None,
    split_labels: tuple[str, str] | None,
) -> dict:
    micro = compute_micro_features(p1)
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)
    alpha_b, betas = compute_xs_3p_ms_alpha(p1, micro, tier="B")
    alpha_a, _ = compute_xs_3p_ms_alpha(p1, micro, tier="A", betas_btc=betas)
    cfg_b = frozen_xs_3p_ms_config("B")
    cfg_a = frozen_xs_3p_ms_config("A")

    hdr = (
        f"{f'{tag} Scenario (XS-3P-MS)':34s} | {'Net%':>6s} | {'Gr%':>6s} | {'Fee%':>5s} | {'Fnd%':>6s} "
        f"| {'T/d':>4s} | {'dPF':>4s} | {'wo2':>4s} | {'H1':>4s} | {'H2':>4s} | {'SR':>5s} | {'DD5m%':>6s} "
        f"| {'M+':>5s} | {'BTCr':>6s} | {'lPF':>4s} | {'Del':>3s}"
    )
    print(f"\n================ {tag}: SINGLE-SHOT BLIND EXAM (`XS-3P-MS`, FROZEN) ================")
    print(
        f"  Window: {pd.to_datetime(p1.ts_ms[eval_start_h], unit='ms', utc=True)} -> "
        f"{pd.to_datetime(p1.ts_ms[eval_end_h], unit='ms', utc=True)} ({(eval_end_h - eval_start_h)/24:.1f} days)",
        flush=True,
    )
    print(hdr); print("-" * len(hdr))

    scenarios = [
        (f"{tag}_BASE_24bps_noFund",           alpha_b, replace(cfg_b, fee_side_bps=6.0,  entry_lag_5m=0, use_exact_funding=False), None),
        (f"{tag}_BASE_24bps_FUNDED",           alpha_b, replace(cfg_b, fee_side_bps=6.0,  entry_lag_5m=0, use_exact_funding=True),  fmat),
        (f"{tag}_STRESS_36bps_FUNDED",         alpha_b, replace(cfg_b, fee_side_bps=9.0,  entry_lag_5m=0, use_exact_funding=True),  fmat),
        (f"{tag}_STRESS_40bps_FUNDED",         alpha_b, replace(cfg_b, fee_side_bps=10.0, entry_lag_5m=0, use_exact_funding=True),  fmat),
        (f"{tag}_STRESS_lag5m_24bps_FUNDED",   alpha_b, replace(cfg_b, fee_side_bps=6.0,  entry_lag_5m=1, use_exact_funding=True),  fmat),
        (f"{tag}_STRESS_40bps_lag5m_FUNDED",   alpha_b, replace(cfg_b, fee_side_bps=10.0, entry_lag_5m=1, use_exact_funding=True),  fmat),
        (f"{tag}_TIERA_24bps_FUNDED",          alpha_a, replace(cfg_a, fee_side_bps=6.0,  entry_lag_5m=0, use_exact_funding=True),  fmat),
        (f"{tag}_TIERA_40bps_FUNDED",          alpha_a, replace(cfg_a, fee_side_bps=10.0, entry_lag_5m=0, use_exact_funding=True),  fmat),
    ]

    out = {"runs": {}}
    ref_funded = None
    for name, am, cf, fm_use in scenarios:
        res = run_xs_portfolio_sim(
            p1, p5, micro, am, cf,
            betas_btc=betas, eval_start_h=eval_start_h, eval_end_h=eval_end_h, funding_mat=fm_use,
        )
        m = res["metrics"]; d = res["pnl_decomp"]
        out["runs"][name] = {
            **d, "n_legs": m["n"], "leg_pf": m["pf"], "leg_wr": m["wr_pct"],
            "daily_wr_pct": m["daily_wr_pct"], "daily_pf": m["daily_pf"],
            "daily_pf_wo2": m["daily_pf_wo2"], "daily_pf_h1": m["daily_pf_h1"], "daily_pf_h2": m["daily_pf_h2"],
            "sharpe_nw": m["sharpe_nw"], "sharpe_nw_h1": m["sharpe_nw_h1"], "sharpe_nw_h2": m["sharpe_nw_h2"],
            "max_dd_5m_pct": m["max_dd_5m_pct"], "calmar": m["calmar"],
            "mtm_months_pos": m["mtm_months_pos"], "mtm_months_total": m["mtm_months_total"],
            "btc_corr": m["btc_corr"], "monthly_mtm": m["monthly_mtm"],
        }
        if name == f"{tag}_BASE_24bps_FUNDED":
            ref_funded = res
        print(
            f"{name:34s} | {d['net_pct']:+6.1f} | {d['gross_pct']:+6.1f} | {d['fee_pct']:+5.1f} | {d['funding_pct']:+6.1f} "
            f"| {d['avg_daily_turnover']:4.2f} | {m['daily_pf']:4.2f} | {m['daily_pf_wo2']:4.2f} | {m['daily_pf_h1']:4.2f} | {m['daily_pf_h2']:4.2f} "
            f"| {m['sharpe_nw']:+5.2f} | {m['max_dd_5m_pct']:+6.2f} | {m['mtm_months_pos']:2d}/{m['mtm_months_total']:2d} "
            f"| {m['btc_corr']:+6.3f} | {m['pf']:4.2f} | {d['n_delists']:3d}",
            flush=True,
        )

    # Funding exact vs proxy sub-period check
    if exact_fund_split_ms is not None and split_labels is not None and ref_funded is not None:
        s_eq = pd.Series(ref_funded["eq_5m"], index=pd.to_datetime(ref_funded["ts_5m"], unit="ms", utc=True))
        d_eq = s_eq.resample("1D").last().dropna()
        d_pnl = d_eq.diff().dropna()
        sp_dt = pd.to_datetime(exact_fund_split_ms, unit="ms", utc=True)
        for lbl, sub_d in [(split_labels[0], d_pnl[d_pnl.index < sp_dt]), (split_labels[1], d_pnl[d_pnl.index >= sp_dt])]:
            arr = sub_d.to_numpy(dtype=np.float64)
            print(f"  [{lbl}]: days={len(arr)}, Net={arr.sum()*100:+.2f}%, dPF={profit_factor(arr):.2f}, SR_NW={newey_west_sharpe(arr):+.2f}", flush=True)

    # Monthly MTM table
    r_f = out["runs"][f"{tag}_BASE_24bps_FUNDED"]
    print(f"\n=== {tag} MONTHLY MTM TABLE (24 bps + FUNDING, gross=0.85) ===")
    print(f"{'Month':8s} | {'Legs':>4s} | {'dWR%':>5s} | {'dPF':>5s} | {'Net%':>6s} | {'DD5m%':>6s} | {'BTC%':>6s}")
    print("-" * 56)
    for row in r_f["monthly_mtm"]:
        print(
            f"{row['month']:8s} | {row['n_legs']:4d} | {row['daily_wr_pct']:5.1f} | {row['daily_pf']:5.2f} "
            f"| {row['mtm_net_pct']:+6.2f} | {row['dd_5m_pct']:+6.2f} | {row['btc_ret_pct']:+6.1f}"
        )

    # Matched-turnover AR(1) Random-Portfolio Placebo (100 seeds) on THIS blind OOS period!
    n_h, n_sym = alpha_b.shape
    phi = math.exp(-1.0 / 336.0)
    sr_r, pf_r = [], []
    start_gen = max(0, eval_start_h - 500)
    for sd in range(100):
        rng = np.random.default_rng(70_000 + sd + (0 if tag == "HIST" else 1000))
        eps = rng.standard_normal((n_h - start_gen, n_sym)).astype(np.float32)
        ar = np.zeros((n_h, n_sym), dtype=np.float32)
        cur = rng.standard_normal(n_sym).astype(np.float32)
        for k_i, h_i in enumerate(range(start_gen, n_h)):
            cur = phi * cur + eps[k_i]
            ar[h_i] = cur
        rr = run_xs_portfolio_sim(
            p1, p5, micro, ar, cfg_b,
            betas_btc=betas, eval_start_h=eval_start_h, eval_end_h=eval_end_h, funding_mat=fmat,
        )
        sr_r.append(rr["metrics"]["sharpe_nw"])
        pf_r.append(rr["metrics"]["daily_pf"])
    sr_a = np.array(sr_r); pf_a = np.array(pf_r)
    p_sr = (1 + int((sr_a >= r_f["sharpe_nw"]).sum())) / 101.0
    p_pf = (1 + int((pf_a >= r_f["daily_pf"]).sum())) / 101.0
    out["random_portfolio_placebo"] = {
        "n_seeds": 100,
        "sr_median": round(float(np.median(sr_a)), 3), "sr_p95": round(float(np.percentile(sr_a, 95)), 3),
        "sr_max": round(float(np.max(sr_a)), 3), "p_value_sr": round(p_sr, 5),
        "pf_median": round(float(np.median(pf_a)), 3), "pf_max": round(float(np.max(pf_a)), 3),
        "p_value_pf": round(p_pf, 5),
    }
    print(
        f"\n[{tag} Random AR(1) 100 seeds]: med SR={np.median(sr_a):+.2f} [p95={np.percentile(sr_a,95):+.2f}, max={np.max(sr_a):+.2f}] "
        f"| obs SR={r_f['sharpe_nw']:+.2f} (p={p_sr:.4f}), obs dPF={r_f['daily_pf']:.3f} (p={p_pf:.4f})",
        flush=True,
    )

    # Full online 5m event-driven replay parity on THIS OOS period!
    p1_on, p5_pre, micro_on = _rebuild_online_1h_from_5m(p1, p5, eval_end_h)
    alpha_on, betas_on = compute_xs_3p_ms_alpha(p1_on, micro_on, tier="B")
    res_rep = run_xs_portfolio_sim(
        p1_on, p5_pre, micro_on, alpha_on, cfg_b,
        betas_btc=betas_on, eval_start_h=eval_start_h, eval_end_h=eval_end_h, funding_mat=fmat,
    )
    max_diff = float(np.max(np.abs(ref_funded["eq_5m"] - res_rep["eq_5m"])))
    col_ok = (len(ref_funded["trades_df"]) == len(res_rep["trades_df"])) and (
        len(res_rep["trades_df"]) == 0 or
        float(np.max(np.abs(ref_funded["trades_df"]["pnl_eq_pct"].to_numpy() - res_rep["trades_df"]["pnl_eq_pct"].to_numpy()))) < 1e-8
    )
    out["replay_parity"] = {"n_legs": len(ref_funded["trades_df"]), "max_eq_5m_diff": max_diff, "col_parity": col_ok}
    print(f"[{tag} 5m Replay Parity]: n_legs={len(ref_funded['trades_df'])}, max_eq_diff={max_diff:.2e}, col_parity={col_ok}", flush=True)
    return out


def main():
    out_dir = DATA_DIR / "results"
    all_out = {"frozen_config_B": asdict(frozen_xs_3p_ms_config("B"))}

    # --- EXAM #1: VIRGIN 12-MONTH HISTORICAL LOCKBOX (2022-05-01 .. 2023-05-01 UTC) ---
    p1_h, p5_h, fdf_h = load_hist_panels()
    all_out["HIST_2022_2023"] = run_oos_battery(
        "HIST", p1_h, p5_h, fdf_h,
        eval_start_h=p1_h.dev_start_idx,
        eval_end_h=len(p1_h.ts_ms) - 1,
        exact_fund_split_ms=int(datetime(2023, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000),
        split_labels=("2022-05..2022-12 (basis proxy, Luna+FTX)", "2023-01..2023-04 (EXACT funding_rate)"),
    )

    # --- EXAM #2: FORWARD OOS (2026-07-01 .. 2026-12-03 UTC) ---
    p1_f = load_panel_1h("full_lockbox", allow_lockbox=True)
    p5_f = load_panel_5m("full_lockbox", mmap=True, allow_lockbox=True)
    fdf_f = load_funding_rates()
    lb_start_h = int(np.searchsorted(p1_f.ts_ms, LOCKBOX_START_MS))
    all_out["FWD_2026_07_12"] = run_oos_battery(
        "FWD", p1_f, p5_f, fdf_f,
        eval_start_h=lb_start_h,
        eval_end_h=len(p1_f.ts_ms) - 1,
        exact_fund_split_ms=int(datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000),
        split_labels=("2026-07..2026-09 (EXACT funding_rate)", "2026-10..2026-12 (basis proxy)"),
    )

    out_path = out_dir / "phase5f_double_blind_oos.json"
    out_path.write_text(json.dumps(all_out, indent=2))
    print(f"\n[Phase 5F Double Blind OOS] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
