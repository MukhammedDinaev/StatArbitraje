"""Phase 10: SINGLE-SHOT OOS EXAM & 39-MONTH POOLED AUDIT — Frozen `CTA-v2` vs `v1` Baseline.

STRICT INTEGRITY PROTOCOL:
  - Uses the EXACT frozen `CTA_V2_CORE` and `CTA_V2_PLUS` in `src/statarb/cta_v2.py` locked strictly
    on DEV (`2024-09..2026-06`) in Phases 9A-9E. ZERO parameter edits after seeing HIST or FWD!
  - Runs IDENTICALLY across all 39 clean intact months (`1,186` trading days):
      1. `HIST` (`2022-05-01 .. 2023-05-01`, 12m): Luna crash, 3AC, FTX, 2023 Q1 short-squeeze
      2. `DEV`  (`2024-09-01 .. 2026-07-01`, 22m): 2024 Q4 rally, 2025 chop, 2026 bear
      3. `FWD`  (`2026-07-01 .. 2026-12-03`, 5.1m): late-2026 rally + Nov crash
  - Compares `v1` (`PATHB_S1_EWMAC_Slow`) vs `CTA_V2_CORE` vs `CTA_V2_PLUS` at:
      - `12 bps` RT standard Binance taker + exact historical `binance.funding_rate`
      - `20 bps + 5m lag` stress + `24 bps + 5m lag` stress
      - 100-seed pooled 39-month circular-shift placebo for `CTA_V2_CORE`!
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from phase8_path_ab_double_blind_oos import load_hist_panels
from statarb.ch import DATA_DIR
from statarb.cta_v2 import compute_all3_slow4_signal, run_frozen_cta_v2_core, run_frozen_cta_v2_plus
from statarb.data_loader import LOCKBOX_START_MS, load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.path_ab_strategies import eval_5m_equity, run_frozen_path_b_sleeve1
from statarb.simulator import _build_funding_lookup
from statarb.validation import newey_west_sharpe, profit_factor


def _daily_pnl(eq_5m: np.ndarray, ts_5m: np.ndarray) -> pd.Series:
    return pd.Series(eq_5m, index=pd.to_datetime(ts_5m, unit="ms", utc=True)).resample("1D").last().dropna().diff().dropna()


def main() -> None:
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

    hdr = (
        f"{'Strategy / Scenario':32s} | {'Net%':>6s} | {'Gr%':>6s} | {'Fee%':>5s} | {'Fnd%':>5s} "
        f"| {'dPF':>5s} | {'wo2':>4s} | {'H1  /H2  ':>9s} | {'SR':>5s} | {'DD5m%':>6s} | {'Calm':>5s} | {'M+':>5s} | {'BTCr':>5s}"
    )

    results = {}
    pooled_daily: dict[str, list[pd.Series]] = {
        "V1_12b": [], "V2_CORE_12b": [], "V2_CORE_20b5m": [], "V2_CORE_24b5m": [],
        "V2_PLUS_12b": [], "V2_PLUS_20b5m": [], "BTC_d": [],
    }
    worst_dd: dict[str, float] = {k: 0.0 for k in pooled_daily if k != "BTC_d"}
    mpos_sum: dict[str, list[int]] = {k: [0, 0] for k in worst_dd}
    decomp_sum: dict[str, list[float]] = {k: [0.0, 0.0, 0.0] for k in worst_dd}

    for tag, p1, p5, mic, fmat, sh, h2m in eras:
        print(f"\n==================== {tag} ====================")
        print(hdr)
        print("-" * len(hdr))
        btc_idx = p1.sym_to_idx["BTCUSDT"]
        st5 = sh * 12

        r_v1 = run_frozen_path_b_sleeve1(p1, p5, mic, fmat, fee_side_bps=6.0, entry_lag_5m=0, eval_start_h=sh)
        r_v2 = run_frozen_cta_v2_core(p1, p5, mic, fmat, fee_side_bps=6.0, entry_lag_5m=0, eval_start_h=sh)
        r_v2_20 = run_frozen_cta_v2_core(p1, p5, mic, fmat, fee_side_bps=10.0, entry_lag_5m=1, eval_start_h=sh)
        r_v2_24 = run_frozen_cta_v2_core(p1, p5, mic, fmat, fee_side_bps=12.0, entry_lag_5m=1, eval_start_h=sh)
        r_vp = run_frozen_cta_v2_plus(p1, p5, mic, fmat, fee_side_bps=6.0, entry_lag_5m=0, eval_start_h=sh)
        r_vp_20 = run_frozen_cta_v2_plus(p1, p5, mic, fmat, fee_side_bps=10.0, entry_lag_5m=1, eval_start_h=sh)

        ts_5m = r_v1["ts_5m"]
        btc_5m = p5.close[st5:st5 + len(ts_5m), btc_idx].astype(np.float64)
        pooled_daily["BTC_d"].append(pd.Series(btc_5m, index=pd.to_datetime(ts_5m, unit="ms", utc=True)).resample("1D").last().pct_change().dropna())

        era_dict = {}
        rows = [
            ("V1_12b",        r_v1["eq_5m"],    r_v1["metrics"]["gross_pct"],    r_v1["metrics"]["fee_pct"],    r_v1["metrics"]["fund_pct"]),
            ("V2_CORE_12b",   r_v2["eq_5m"],    r_v2["metrics"]["gross_pct"],    r_v2["metrics"]["fee_pct"],    r_v2["metrics"]["fund_pct"]),
            ("V2_CORE_20b5m", r_v2_20["eq_5m"], r_v2_20["metrics"]["gross_pct"], r_v2_20["metrics"]["fee_pct"], r_v2_20["metrics"]["fund_pct"]),
            ("V2_CORE_24b5m", r_v2_24["eq_5m"], r_v2_24["metrics"]["gross_pct"], r_v2_24["metrics"]["fee_pct"], r_v2_24["metrics"]["fund_pct"]),
            ("V2_PLUS_12b",   r_vp["eq_5m"],    r_vp["gross_pct"],               r_vp["fee_pct"],               r_vp["fund_pct"]),
            ("V2_PLUS_20b5m", r_vp_20["eq_5m"], r_vp_20["gross_pct"],            r_vp_20["fee_pct"],            r_vp_20["fund_pct"]),
        ]
        for kname, eqv, gr, fe, fn in rows:
            ev = eval_5m_equity(eqv, ts_5m, btc_5m, h2_ms=h2m)
            ev["gross_pct"] = gr; ev["fee_pct"] = fe; ev["fund_pct"] = fn
            era_dict[kname] = ev
            pooled_daily[kname].append(_daily_pnl(eqv, ts_5m))
            worst_dd[kname] = min(worst_dd[kname], ev["DD5m"])
            mp, mt = map(int, ev["M_pos"].split("/"))
            mpos_sum[kname][0] += mp; mpos_sum[kname][1] += mt
            decomp_sum[kname][0] += gr; decomp_sum[kname][1] += fe; decomp_sum[kname][2] += fn
            print(
                f"{kname:32s} | {ev['net_pct']:+6.1f} | {gr:+6.1f} | {fe:+5.1f} | {fn:+5.1f} "
                f"| {ev['dPF']:5.2f} | {ev['wo2']:4.2f} | {ev['H1']:4.2f}/{ev['H2']:4.2f} "
                f"| {ev['SR']:+5.2f} | {ev['DD5m']:+6.2f} | {ev['calmar']:+5.2f} | {ev['M_pos']:>5s} | {ev['BTCr']:+5.2f}",
                flush=True,
            )
        results[tag] = era_dict

    # Pooled 39-Month Summary & Exact % Improvement vs V1
    print("\n==================== POOLED 39-MONTH SUMMARY (1,186 DAYS, 2022-2026) ====================")
    db_all = pd.concat(pooled_daily["BTC_d"]).sort_index()
    pooled_out = {}
    for kname in ("V1_12b", "V2_CORE_12b", "V2_CORE_20b5m", "V2_CORE_24b5m", "V2_PLUS_12b", "V2_PLUS_20b5m"):
        dp = pd.concat(pooled_daily[kname]).sort_index()
        arr = dp.to_numpy(dtype=np.float64)
        net_s = float(arr.sum() * 100.0)
        ann_ret = net_s * (365.0 / len(arr))
        sr = newey_west_sharpe(arr)
        pf = profit_factor(arr)
        wdd = worst_dd[kname]
        calm = ann_ret / max(abs(wdd), 0.1)
        j = pd.concat([dp.rename("p"), db_all.rename("b")], axis=1).dropna()
        bc = float(j["p"].corr(j["b"]))
        rec = {
            "days": int(len(arr)),
            "net_pct": round(net_s, 1),
            "ann_ret_pct": round(ann_ret, 1),
            "gross_pct": round(decomp_sum[kname][0], 1),
            "fee_pct": round(decomp_sum[kname][1], 1),
            "fund_pct": round(decomp_sum[kname][2], 1),
            "dPF": round(pf, 3),
            "SR_NW": round(sr, 2),
            "worst_era_DD5m": round(wdd, 2),
            "calmar": round(calm, 2),
            "M_pos": f"{mpos_sum[kname][0]}/{mpos_sum[kname][1]}",
            "M_pos_pct": round(mpos_sum[kname][0] / mpos_sum[kname][1] * 100.0, 1),
            "BTCr": round(bc, 3),
        }
        pooled_out[kname] = rec
        print(
            f"{kname:18s} | Net {rec['net_pct']:+5.1f}% ({rec['ann_ret_pct']:+4.1f}%/yr) | Gr {rec['gross_pct']:+5.1f}% | Fee {rec['fee_pct']:+5.1f}% | Fnd {rec['fund_pct']:+5.1f}% "
            f"| dPF {rec['dPF']:.3f} | SR {rec['SR_NW']:+.2f} | MaxDD {rec['worst_era_DD5m']:+6.2f}% | Calm {rec['calmar']:+.2f} | M+ {rec['M_pos']} ({rec['M_pos_pct']}%) | BTCr {rec['BTCr']:+.3f}",
            flush=True,
        )

    # Print exact % Delta vs V1_12b
    v1p = pooled_out["V1_12b"]
    for cname in ("V2_CORE_12b", "V2_PLUS_12b"):
        cp = pooled_out[cname]
        print(f"\n--- EXACT POOLED 39-MONTH % IMPROVEMENT: {cname} vs V1_12b ---")
        print(f"  Net% / Ann%:    {v1p['net_pct']:+.1f}% -> {cp['net_pct']:+.1f}%  ({(cp['net_pct']/v1p['net_pct'] - 1)*100:+.1f}%)")
        print(f"  Sharpe (NW):    {v1p['SR_NW']:+.2f}  -> {cp['SR_NW']:+.2f}   ({(cp['SR_NW']/v1p['SR_NW'] - 1)*100:+.1f}%)")
        print(f"  Excess dPF-1:   {v1p['dPF']-1:.3f} -> {cp['dPF']-1:.3f} ({((cp['dPF']-1)/(v1p['dPF']-1) - 1)*100:+.1f}%)  [dPF {v1p['dPF']:.3f} -> {cp['dPF']:.3f}]")
        print(f"  Worst-Era DD:   {v1p['worst_era_DD5m']:+.2f}% -> {cp['worst_era_DD5m']:+.2f}% ({(1 - abs(cp['worst_era_DD5m'])/abs(v1p['worst_era_DD5m']))*100:+.1f}% DD reduction)")
        print(f"  Calmar:         {v1p['calmar']:+.2f}  -> {cp['calmar']:+.2f}   ({(cp['calmar']/v1p['calmar'] - 1)*100:+.1f}%)")
        print(f"  Months+:        {v1p['M_pos']} ({v1p['M_pos_pct']}%) -> {cp['M_pos']} ({cp['M_pos_pct']}%)  ({(cp['M_pos_pct']/v1p['M_pos_pct'] - 1)*100:+.1f}%)")

    # 100-Seed Pooled 39-Month Circular-Shift Placebo on CTA_V2_CORE (STRICT in-era rolling, zero future wraparound)
    s_hist = compute_all3_slow4_signal(p1_hist, m_hist)
    s_dev = compute_all3_slow4_signal(p1_dev, m_dev)
    s_full = compute_all3_slow4_signal(p1_full, m_full)
    obs_sr = pooled_out["V2_CORE_12b"]["SR_NW"]
    obs_pf = pooled_out["V2_CORE_12b"]["dPF"]

    def _roll_eval_only(sig: np.ndarray, start_h: int, shift: int) -> np.ndarray:
        out = sig.copy()
        out[start_h:] = np.roll(sig[start_h:], shift, axis=0)
        return out

    n_e1 = len(p1_hist.ts_ms) - p1_hist.dev_start_idx
    n_e2 = len(p1_dev.ts_ms) - p1_dev.dev_start_idx
    n_e3 = len(p1_full.ts_ms) - fwd_h
    b1, b2, b3 = min(1500, n_e1 // 3), min(1500, n_e2 // 3), min(1500, n_e3 // 3)

    rng = np.random.default_rng(2026)
    p_srs = []; p_pfs = []
    for _ in range(100):
        sh1 = int(rng.integers(b1, n_e1 - b1))
        sh2 = int(rng.integers(b2, n_e2 - b2))
        sh3 = int(rng.integers(b3, n_e3 - b3))
        r1 = run_frozen_cta_v2_core(p1_hist, p5_hist, m_hist, fmat_hist, eval_start_h=p1_hist.dev_start_idx, signal_override=_roll_eval_only(s_hist, p1_hist.dev_start_idx, sh1))
        r2 = run_frozen_cta_v2_core(p1_dev,  p5_dev,  m_dev,  fmat_dev,  eval_start_h=p1_dev.dev_start_idx,  signal_override=_roll_eval_only(s_dev,  p1_dev.dev_start_idx,  sh2))
        r3 = run_frozen_cta_v2_core(p1_full, p5_full, m_full, fmat_full, eval_start_h=fwd_h,                 signal_override=_roll_eval_only(s_full, fwd_h,                 sh3))
        dp_p = pd.concat([_daily_pnl(r1["eq_5m"], r1["ts_5m"]), _daily_pnl(r2["eq_5m"], r2["ts_5m"]), _daily_pnl(r3["eq_5m"], r3["ts_5m"])]).to_numpy()
        p_srs.append(newey_west_sharpe(dp_p))
        p_pfs.append(profit_factor(dp_p))
    p_sr = (sum(1 for x in p_srs if x >= obs_sr) + 1) / (len(p_srs) + 1)
    p_pf = (sum(1 for x in p_pfs if x >= obs_pf) + 1) / (len(p_pfs) + 1)
    print(f"\n=== 100-SEED POOLED 39-MONTH CIRCULAR-SHIFT PLACEBO (`CTA_V2_CORE`, STRICT IN-ERA BUFFER) ===")
    print(f"SR_NW: obs={obs_sr:+.2f} vs med={np.median(p_srs):+.2f}, max={np.max(p_srs):+.2f} -> p={p_sr:.4f}")
    print(f"dPF:   obs={obs_pf:.3f} vs med={np.median(p_pfs):.3f}, max={np.max(p_pfs):.3f} -> p={p_pf:.4f}")

    out_path = DATA_DIR / "results" / "phase10_cta_v2_full_oos_exam.json"
    out_path.write_text(json.dumps({
        "eras": results,
        "pooled_39m": pooled_out,
        "placebo_100_pooled_v2": {
            "obs_sr": obs_sr, "med_sr": round(float(np.median(p_srs)), 3), "max_sr": round(float(np.max(p_srs)), 3), "p_sr": round(p_sr, 4),
            "obs_pf": obs_pf, "med_pf": round(float(np.median(p_pfs)), 3), "max_pf": round(float(np.max(p_pfs)), 3), "p_pf": round(p_pf, 4),
        },
    }, indent=2))
    print(f"\n[Phase 10] Saved complete OOS & pooled audit to {out_path}", flush=True)


if __name__ == "__main__":
    main()
