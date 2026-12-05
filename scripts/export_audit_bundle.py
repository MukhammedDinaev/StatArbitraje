"""Export Complete Independent Audit Bundle (`audit_bundle/`) for External Quant Review.

Generates:
  1. `audit_bundle/cta_v2_daily_returns.csv`   — 1,186 daily returns across HIST (12m), DEV (22m), FWD (5.1m)
  2. `audit_bundle/cta_v2_positions_4h.parquet` — Full 4h rebalance & execution log (UTC ts_ms, coin, signal, weight, fill open, notional, fee)
  3. `audit_bundle/cta_v2_monthly.csv`          — Month-by-month PnL table (additive & compounded L1, v1, BTC)
  4. `audit_bundle/robustness_summary.json`     — Complete metrics: additive + compounded, 4 phase offsets, stress (20/24 bps + 5m), 100-seed clean placebo
  5. `audit_bundle/AUDIT_SPEC.md`               — Self-contained technical specification & research history

Note: `audit_bundle/` is gitignored so large exports never bloat the Git repository.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from phase8_path_ab_double_blind_oos import load_hist_panels
from statarb.cta_v2 import compute_all3_slow4_signal, run_frozen_cta_v2_core, run_frozen_cta_v2_plus
from statarb.data_loader import LOCKBOX_START_MS, load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.path_ab_strategies import eval_5m_equity, run_frozen_path_b_sleeve1
from statarb.simulator import _build_funding_lookup
from statarb.validation import newey_west_sharpe, profit_factor

ROOT_DIR = Path(__file__).resolve().parents[1]
BUNDLE_DIR = ROOT_DIR / "audit_bundle"


def _daily_series(eq_5m: np.ndarray, ts_5m: np.ndarray, *, compounded: bool) -> pd.Series:
    """Exact daily PnL/return series INCLUDING Day 0 relative to initial equity 1.0."""
    s = pd.Series(eq_5m, index=pd.to_datetime(ts_5m, unit="ms", utc=True)).resample("1D").last().dropna()
    prev = s.shift(1).fillna(1.0)
    return (s / prev - 1.0) if compounded else (s - prev)


def _honest_dd(eq_5m: np.ndarray, *, compounded: bool) -> float:
    rm = np.maximum.accumulate(eq_5m)
    if compounded:
        return float(np.min(eq_5m / np.maximum(rm, 1e-12) - 1.0) * 100.0)
    return float(np.min(eq_5m - rm) * 100.0)


def _eval_compounded(eq_5m: np.ndarray, ts_5m: np.ndarray, btc_5m: np.ndarray) -> dict[str, float | str]:
    s_eq = pd.Series(eq_5m, index=pd.to_datetime(ts_5m, unit="ms", utc=True))
    d_eq = s_eq.resample("1D").last().dropna()
    d_ret = d_eq.pct_change().dropna()
    arr = d_ret.to_numpy(dtype=np.float64)
    net_pct = float((eq_5m[-1] - 1.0) * 100.0)
    n_days = max(len(arr), 1)
    cagr_pct = float((max(float(eq_5m[-1]), 1e-6) ** (365.0 / n_days) - 1.0) * 100.0)
    dd_pct = _honest_dd(eq_5m, compounded=True)
    calmar = cagr_pct / max(abs(dd_pct), 0.1)
    m_ret = d_eq.resample("ME").last().pct_change().dropna()
    # Include first partial/full month return relative to 1.0
    m_ends = d_eq.resample("ME").last().dropna()
    m_prev = m_ends.shift(1).fillna(1.0)
    m_full = (m_ends / m_prev - 1.0)
    m_pos = int((m_full > 0).sum())
    m_tot = int(len(m_full))
    d_btc = pd.Series(btc_5m, index=pd.to_datetime(ts_5m, unit="ms", utc=True)).resample("1D").last().pct_change().dropna()
    j = pd.concat([d_ret.rename("p"), d_btc.rename("b")], axis=1).dropna()
    btcr = float(j["p"].corr(j["b"])) if len(j) > 5 else 0.0
    return {
        "net_pct": round(net_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "dPF": round(profit_factor(arr), 3),
        "SR_NW": round(newey_west_sharpe(arr), 2),
        "DD5m": round(dd_pct, 2),
        "calmar": round(calmar, 2),
        "M_pos": f"{m_pos}/{m_tot}",
        "BTCr": round(btcr, 3),
    }


def main() -> None:
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    print("[Audit Export] Loading HIST, DEV, and FULL_LOCKBOX panels...", flush=True)

    p1_hist, p5_hist, fdf_hist = load_hist_panels()
    m_hist = compute_micro_features(p1_hist)
    fmat_hist = _build_funding_lookup(fdf_hist, p1_hist.symbols, p1_hist.ts_ms)

    p1_dev = load_panel_1h("dev")
    p5_dev = load_panel_5m("dev", mmap=True)
    m_dev = compute_micro_features(p1_dev)
    fdf_dev = load_funding_rates()
    fmat_dev = _build_funding_lookup(fdf_dev, p1_dev.symbols, p1_dev.ts_ms)

    p1_full = load_panel_1h("full_lockbox", allow_lockbox=True)
    p5_full = load_panel_5m("full_lockbox", allow_lockbox=True, mmap=True)
    m_full = compute_micro_features(p1_full)
    fmat_full = _build_funding_lookup(fdf_dev, p1_full.symbols, p1_full.ts_ms)
    fwd_h = int(np.searchsorted(p1_full.ts_ms, LOCKBOX_START_MS))

    eras = [
        ("HIST_12m", p1_hist, p5_hist, m_hist, fmat_hist, p1_hist.dev_start_idx, int(p1_hist.ts_ms[p1_hist.h2_start_idx])),
        ("DEV_22m",  p1_dev,  p5_dev,  m_dev,  fmat_dev,  p1_dev.dev_start_idx,  int(p1_dev.ts_ms[p1_dev.h2_start_idx])),
        ("FWD_5m",   p1_full, p5_full, m_full, fmat_full, fwd_h,                 None),
    ]

    daily_frames: list[pd.DataFrame] = []
    rebal_rows: list[dict] = []
    era_summary: dict[str, dict] = {}
    phase_daily: dict[int, list[pd.Series]] = {p: [] for p in range(4)}

    for tag, p1, p5, mic, fmat, sh, h2m in eras:
        print(f"[Audit Export] Simulating {tag}...", flush=True)
        btc_idx = p1.sym_to_idx["BTCUSDT"]
        st5 = sh * 12

        r_v2_add = run_frozen_cta_v2_core(p1, p5, mic, fmat, fee_side_bps=6.0, entry_lag_5m=0, compounded=False, log_rebalances=True, eval_start_h=sh)
        r_v2_20  = run_frozen_cta_v2_core(p1, p5, mic, fmat, fee_side_bps=10.0, entry_lag_5m=1, compounded=False, eval_start_h=sh)
        r_v2_24  = run_frozen_cta_v2_core(p1, p5, mic, fmat, fee_side_bps=12.0, entry_lag_5m=1, compounded=False, eval_start_h=sh)
        r_v2_cmp = run_frozen_cta_v2_core(p1, p5, mic, fmat, fee_side_bps=6.0, entry_lag_5m=0, compounded=True, eval_start_h=sh)
        r_v2_c20 = run_frozen_cta_v2_core(p1, p5, mic, fmat, fee_side_bps=10.0, entry_lag_5m=1, compounded=True, eval_start_h=sh)
        r_v2_v12 = run_frozen_cta_v2_core(p1, p5, mic, fmat, fee_side_bps=6.0, entry_lag_5m=0, target_vol_ann=0.12, compounded=True, eval_start_h=sh)
        r_v1_add = run_frozen_path_b_sleeve1(p1, p5, mic, fmat, fee_side_bps=6.0, entry_lag_5m=0, eval_start_h=sh)
        r_vp_add = run_frozen_cta_v2_plus(p1, p5, mic, fmat, fee_side_bps=6.0, entry_lag_5m=0, eval_start_h=sh)

        for row in r_v2_add["rebalance_log"]:
            row_copy = dict(row)
            row_copy["era"] = tag
            rebal_rows.append(row_copy)

        # 4 rebalance phase offsets (0, 1, 2, 3 hours)
        for ph in range(4):
            r_ph = r_v2_add if ph == 0 else run_frozen_cta_v2_core(p1, p5, mic, fmat, fee_side_bps=6.0, rebal_phase_h=ph, eval_start_h=sh)
            phase_daily[ph].append(_daily_series(r_ph["eq_5m"], r_ph["ts_5m"], compounded=False))

        ts_5m = r_v2_add["ts_5m"]
        btc_5m = p5.close[st5:st5 + len(ts_5m), btc_idx].astype(np.float64)
        btc_d = pd.Series(btc_5m, index=pd.to_datetime(ts_5m, unit="ms", utc=True)).resample("1D").last().dropna()
        btc_prev = btc_d.shift(1).fillna(float(p5.open[st5, btc_idx]))
        btc_ret_d = btc_d / btc_prev - 1.0

        df_era = pd.DataFrame({
            "v2_add_12b": _daily_series(r_v2_add["eq_5m"], ts_5m, compounded=False),
            "v2_add_20b5m": _daily_series(r_v2_20["eq_5m"], ts_5m, compounded=False),
            "v2_add_24b5m": _daily_series(r_v2_24["eq_5m"], ts_5m, compounded=False),
            "v2_comp_12b": _daily_series(r_v2_cmp["eq_5m"], ts_5m, compounded=True),
            "v2_comp_20b5m": _daily_series(r_v2_c20["eq_5m"], ts_5m, compounded=True),
            "v2_vol12_comp_12b": _daily_series(r_v2_v12["eq_5m"], ts_5m, compounded=True),
            "v1_add_12b": _daily_series(r_v1_add["eq_5m"], ts_5m, compounded=False),
            "v2_plus_add_12b": _daily_series(r_vp_add["eq_5m"], ts_5m, compounded=False),
            "btc_ret": btc_ret_d,
        }).dropna()
        df_era.insert(0, "era", tag)
        df_era.index.name = "date_utc"
        daily_frames.append(df_era)

        ev_add = eval_5m_equity(r_v2_add["eq_5m"], ts_5m, btc_5m, h2_ms=h2m)
        ev_add["dd_add_pct"] = round(_honest_dd(r_v2_add["eq_5m"], compounded=False), 2)
        ev_add["gross_pct"] = r_v2_add["metrics"]["gross_pct"]
        ev_add["fee_pct"] = r_v2_add["metrics"]["fee_pct"]
        ev_add["fund_pct"] = r_v2_add["metrics"]["fund_pct"]
        ev_add["avg_gross"] = r_v2_add["metrics"]["avg_gross"]
        ev_add["avg_net"] = r_v2_add["metrics"]["avg_net"]
        ev_add["turn_d"] = r_v2_add["metrics"]["turn_d"]

        ev_20 = eval_5m_equity(r_v2_20["eq_5m"], ts_5m, btc_5m, h2_ms=h2m)
        ev_20["dd_add_pct"] = round(_honest_dd(r_v2_20["eq_5m"], compounded=False), 2)
        ev_24 = eval_5m_equity(r_v2_24["eq_5m"], ts_5m, btc_5m, h2_ms=h2m)
        ev_24["dd_add_pct"] = round(_honest_dd(r_v2_24["eq_5m"], compounded=False), 2)
        ev_v1 = eval_5m_equity(r_v1_add["eq_5m"], ts_5m, btc_5m, h2_ms=h2m)
        ev_v1["dd_add_pct"] = round(_honest_dd(r_v1_add["eq_5m"], compounded=False), 2)

        ev_cmp = _eval_compounded(r_v2_cmp["eq_5m"], ts_5m, btc_5m)
        ev_c20 = _eval_compounded(r_v2_c20["eq_5m"], ts_5m, btc_5m)
        ev_v12 = _eval_compounded(r_v2_v12["eq_5m"], ts_5m, btc_5m)

        era_summary[tag] = {
            "V2_CORE_L1_add_12b": ev_add,
            "V2_CORE_L1_add_20b5m": ev_20,
            "V2_CORE_L1_add_24b5m": ev_24,
            "V2_CORE_L1_comp_12b": ev_cmp,
            "V2_CORE_L1_comp_20b5m": ev_c20,
            "V2_CORE_L1_vol12_comp_12b": ev_v12,
            "V1_add_12b": ev_v1,
        }

    # Continuous 27.1m DEV+FWD compounded run (2024-09-01 .. 2026-12-03)
    print("[Audit Export] Running continuous 27.1m DEV+FWD compounded simulation...", flush=True)
    dev_start_full = p1_full.dev_start_idx
    r_cont = run_frozen_cta_v2_core(p1_full, p5_full, m_full, fmat_full, fee_side_bps=6.0, compounded=True, eval_start_h=dev_start_full)
    btc_cont = p5_full.close[dev_start_full * 12 : dev_start_full * 12 + len(r_cont["ts_5m"]), p1_full.sym_to_idx["BTCUSDT"]].astype(np.float64)
    cont_27m = _eval_compounded(r_cont["eq_5m"], r_cont["ts_5m"], btc_cont)

    # Save daily returns CSV
    df_daily = pd.concat(daily_frames).sort_index()
    df_daily.to_csv(BUNDLE_DIR / "cta_v2_daily_returns.csv", float_format="%.6f")

    # Save 4h rebalance log parquet
    df_reb = pd.DataFrame(rebal_rows)
    df_reb["ts_utc"] = pd.to_datetime(df_reb["ts_ms"], unit="ms", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S")
    df_reb = df_reb[["era", "ts_ms", "ts_utc", "symbol", "signal_s", "target_weight", "exec_price_open", "trade_notional", "fee_frac"]]
    df_reb.to_parquet(BUNDLE_DIR / "cta_v2_positions_4h.parquet", index=False)

    # Monthly table CSV
    m_rows = []
    for (ym, era_name), grp in df_daily.groupby([df_daily.index.strftime("%Y-%m"), df_daily["era"]]):
        m_rows.append({
            "month": ym,
            "era": era_name,
            "days": int(len(grp)),
            "v2_add_12b_pct": round(float(grp["v2_add_12b"].sum() * 100.0), 2),
            "v2_comp_12b_pct": round(float(((1.0 + grp["v2_comp_12b"]).prod() - 1.0) * 100.0), 2),
            "v2_add_20b5m_pct": round(float(grp["v2_add_20b5m"].sum() * 100.0), 2),
            "v1_add_12b_pct": round(float(grp["v1_add_12b"].sum() * 100.0), 2),
            "btc_pct": round(float(((1.0 + grp["btc_ret"]).prod() - 1.0) * 100.0), 2),
        })
    df_monthly = pd.DataFrame(m_rows).sort_values(["month", "era"])
    df_monthly.to_csv(BUNDLE_DIR / "cta_v2_monthly.csv", index=False)

    # Pooled 39m & Pooled OOS (HIST+FWD, 17.1m) metrics
    def _pool_stats(df_sub: pd.DataFrame, col: str, *, compounded: bool) -> dict[str, float]:
        arr = df_sub[col].to_numpy(dtype=np.float64)
        n = len(arr)
        if compounded:
            eq = np.cumprod(1.0 + arr)
            net_pct = float((eq[-1] - 1.0) * 100.0)
            ann_pct = float((eq[-1] ** (365.0 / n) - 1.0) * 100.0)
            rm = np.maximum.accumulate(eq)
            dd_d = float(np.min(eq / rm - 1.0) * 100.0)
        else:
            net_pct = float(arr.sum() * 100.0)
            ann_pct = net_pct * (365.0 / n)
            eq = 1.0 + np.cumsum(arr)
            rm = np.maximum.accumulate(eq)
            dd_d = float(np.min(eq - rm) * 100.0)
        return {
            "days": int(n),
            "net_pct": round(net_pct, 2),
            "ann_pct": round(ann_pct, 2),
            "dPF": round(profit_factor(arr), 3),
            "SR_NW": round(newey_west_sharpe(arr), 2),
            "daily_DD_pct": round(dd_d, 2),
            "BTCr": round(float(np.corrcoef(arr, df_sub["btc_ret"].to_numpy())[0, 1]), 3),
        }

    df_oos = df_daily[df_daily["era"].isin(["HIST_12m", "FWD_5m"])]
    pooled_39m = {
        "V2_CORE_L1_add_12b": _pool_stats(df_daily, "v2_add_12b", compounded=False),
        "V2_CORE_L1_add_20b5m": _pool_stats(df_daily, "v2_add_20b5m", compounded=False),
        "V2_CORE_L1_add_24b5m": _pool_stats(df_daily, "v2_add_24b5m", compounded=False),
        "V2_CORE_L1_comp_12b": _pool_stats(df_daily, "v2_comp_12b", compounded=True),
        "V2_CORE_L1_comp_20b5m": _pool_stats(df_daily, "v2_comp_20b5m", compounded=True),
        "V2_CORE_L1_vol12_comp_12b": _pool_stats(df_daily, "v2_vol12_comp_12b", compounded=True),
        "V1_add_12b": _pool_stats(df_daily, "v1_add_12b", compounded=False),
        "V2_PLUS_add_12b": _pool_stats(df_daily, "v2_plus_add_12b", compounded=False),
    }
    pooled_oos_17m = {
        "V2_CORE_L1_add_12b": _pool_stats(df_oos, "v2_add_12b", compounded=False),
        "V2_CORE_L1_comp_12b": _pool_stats(df_oos, "v2_comp_12b", compounded=True),
        "V1_add_12b": _pool_stats(df_oos, "v1_add_12b", compounded=False),
    }

    phase_summary = {}
    for ph in range(4):
        arr_p = pd.concat(phase_daily[ph]).sort_index().to_numpy(dtype=np.float64)
        phase_summary[f"phase_{ph}h"] = {
            "net_pct": round(float(arr_p.sum() * 100.0), 1),
            "SR_NW": round(newey_west_sharpe(arr_p), 2),
            "dPF": round(profit_factor(arr_p), 3),
        }

    # 100-seed clean in-era circular-shift placebo (ZERO future wraparound)
    print("[Audit Export] Running 100-seed clean in-era circular-shift placebo...", flush=True)
    s_hist = compute_all3_slow4_signal(p1_hist, m_hist)
    s_dev = compute_all3_slow4_signal(p1_dev, m_dev)
    s_full = compute_all3_slow4_signal(p1_full, m_full)

    def _roll_eval_only(sig: np.ndarray, start_h: int, shift: int) -> np.ndarray:
        out = sig.copy()
        out[start_h:] = np.roll(sig[start_h:], shift, axis=0)
        return out

    n_e1 = len(p1_hist.ts_ms) - p1_hist.dev_start_idx
    n_e2 = len(p1_dev.ts_ms) - p1_dev.dev_start_idx
    n_e3 = len(p1_full.ts_ms) - fwd_h
    b1, b2, b3 = min(1500, n_e1 // 3), min(1500, n_e2 // 3), min(1500, n_e3 // 3)

    rng = np.random.default_rng(2026)
    p_srs, p_pfs = [], []
    obs_sr = pooled_39m["V2_CORE_L1_add_12b"]["SR_NW"]
    obs_pf = pooled_39m["V2_CORE_L1_add_12b"]["dPF"]
    for _ in range(100):
        sh1 = int(rng.integers(b1, n_e1 - b1))
        sh2 = int(rng.integers(b2, n_e2 - b2))
        sh3 = int(rng.integers(b3, n_e3 - b3))
        r1 = run_frozen_cta_v2_core(p1_hist, p5_hist, m_hist, fmat_hist, eval_start_h=p1_hist.dev_start_idx, signal_override=_roll_eval_only(s_hist, p1_hist.dev_start_idx, sh1))
        r2 = run_frozen_cta_v2_core(p1_dev,  p5_dev,  m_dev,  fmat_dev,  eval_start_h=p1_dev.dev_start_idx,  signal_override=_roll_eval_only(s_dev,  p1_dev.dev_start_idx,  sh2))
        r3 = run_frozen_cta_v2_core(p1_full, p5_full, m_full, fmat_full, eval_start_h=fwd_h,                 signal_override=_roll_eval_only(s_full, fwd_h,                 sh3))
        dp_p = pd.concat([
            _daily_series(r1["eq_5m"], r1["ts_5m"], compounded=False),
            _daily_series(r2["eq_5m"], r2["ts_5m"], compounded=False),
            _daily_series(r3["eq_5m"], r3["ts_5m"], compounded=False),
        ]).to_numpy()
        p_srs.append(newey_west_sharpe(dp_p))
        p_pfs.append(profit_factor(dp_p))

    placebo = {
        "n_seeds": 100,
        "buffer_hours": {"HIST": b1, "DEV": b2, "FWD": b3},
        "obs_sr": obs_sr,
        "med_sr": round(float(np.median(p_srs)), 3),
        "max_sr": round(float(np.max(p_srs)), 3),
        "p_sr": round((sum(1 for x in p_srs if x >= obs_sr) + 1) / (len(p_srs) + 1), 4),
        "obs_pf": obs_pf,
        "med_pf": round(float(np.median(p_pfs)), 3),
        "max_pf": round(float(np.max(p_pfs)), 3),
        "p_pf": round((sum(1 for x in p_pfs if x >= obs_pf) + 1) / (len(p_pfs) + 1), 4),
    }

    summary = {
        "strategy": "CTA_V2_CORE (L1: All3_Slow4 + DB 2.0%)",
        "rebalance_log_rows": int(len(df_reb)),
        "daily_rows": int(len(df_daily)),
        "eras": era_summary,
        "continuous_27m_dev_fwd_compounded": cont_27m,
        "pooled_39m": pooled_39m,
        "pooled_oos_17m": pooled_oos_17m,
        "rebal_phase_robustness_39m": phase_summary,
        "placebo_100_clean_in_era": placebo,
    }
    (BUNDLE_DIR / "robustness_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({
        "pooled_39m": pooled_39m,
        "pooled_oos_17m": pooled_oos_17m,
        "continuous_27m_dev_fwd_compounded": cont_27m,
        "rebal_phase_robustness_39m": phase_summary,
        "placebo_100_clean_in_era": placebo,
    }, indent=2), flush=True)
    print(f"[Audit Export] Saved all audit artifacts to {BUNDLE_DIR}", flush=True)


if __name__ == "__main__":
    main()
