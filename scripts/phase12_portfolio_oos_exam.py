"""Phase 12 (Spec 13): SINGLE-SHOT BLIND OOS EXAM — `CARRY_MAJORS_V1` & `CTA_V2_CORE + CARRY` Portfolio.

STRICT INTEGRITY PROTOCOL:
  - `CARRY_MAJORS_V1` (`src/statarb/carry_engine.py`) was frozen STRICTLY on DEV (Phase 11).
  - ZERO parameter edits after viewing `HIST` (`2022-05..2023-05`) or `FWD` (`2026-07..2026-12`).
  - Honest unlevered Portfolio Margin model (`1.0x` Spot-Perp Carry = ZERO USDT borrow cost;
    spot serves as collateral for short perp + CTA overlay, since CTA avg gross is only ~0.31x).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from phase8_path_ab_double_blind_oos import load_hist_panels
from statarb.carry_engine import frozen_carry_majors_config, run_spot_perp_carry_1h_sim
from statarb.ch import DATA_DIR
from statarb.cta_v2 import run_frozen_cta_v2_core
from statarb.data_loader import LOCKBOX_START_MS, load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.simulator import _build_funding_lookup
from statarb.validation import newey_west_sharpe, profit_factor


def _daily_comp(eq: np.ndarray, ts_ms: np.ndarray) -> pd.Series:
    s = pd.Series(eq, index=pd.to_datetime(ts_ms, unit="ms", utc=True)).resample("1D").last().dropna()
    prev = s.shift(1).fillna(1.0)
    return s / prev - 1.0


def _stats_from_daily(d: pd.Series, btc_d: pd.Series | None = None) -> dict[str, float | str]:
    arr = d.to_numpy(dtype=np.float64)
    n = max(len(arr), 1)
    eq = np.cumprod(1.0 + arr)
    rm = np.maximum.accumulate(eq)
    dd = float(np.min(eq / rm - 1.0) * 100.0)
    net = float((eq[-1] - 1.0) * 100.0)
    cagr = float((max(float(eq[-1]), 1e-6) ** (365.0 / n) - 1.0) * 100.0)
    m_r = (1.0 + d).resample("ME").prod() - 1.0
    m_pos = int((m_r > 0).sum())
    btcr = 0.0
    if btc_d is not None:
        j = pd.concat([d.rename("p"), btc_d.rename("b")], axis=1).dropna()
        if len(j) > 5:
            btcr = float(j["p"].corr(j["b"]))
    return {
        "days": int(n),
        "net_pct": round(net, 2),
        "cagr_pct": round(cagr, 2),
        "dPF": round(profit_factor(arr), 3),
        "SR_NW": round(newey_west_sharpe(arr), 2),
        "daily_DD": round(dd, 2),
        "calmar": round(cagr / max(abs(dd), 0.1), 2),
        "M_pos": f"{m_pos}/{len(m_r)}",
        "BTCr": round(btcr, 3),
    }


def main() -> None:
    print("[Phase 12] Loading HIST, DEV, and FULL_LOCKBOX panels (single-shot blind OOS exam)...", flush=True)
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
        ("HIST_12m", p1_hist, p5_hist, m_hist, fmat_hist, p1_hist.dev_start_idx),
        ("DEV_22m",  p1_dev,  p5_dev,  m_dev,  fmat_dev,  p1_dev.dev_start_idx),
        ("FWD_5m",   p1_full, p5_full, m_full, fmat_full, fwd_h),
    ]

    series_keys = [
        "CTA_L1_12b", "CARRY_32b", "CARRY_16bVIP", "CARRY_40bLag",
        "PM_CTA1_CARRY1_32b", "PM_CTA1_CARRY1_16bVIP", "PM_STRESS_20b5m_40b1h",
        "PM_LIVE_V12_CARRY1_32b", "BTC",
    ]
    pooled: dict[str, list[pd.Series]] = {k: [] for k in series_keys}
    era_out = {}

    for tag, p1, p5, mic, fmat, sh in eras:
        print(f"\n==================== {tag} ====================", flush=True)
        r_cta = run_frozen_cta_v2_core(p1, p5, mic, fmat, fee_side_bps=6.0, compounded=True, eval_start_h=sh)
        r_cta_s = run_frozen_cta_v2_core(p1, p5, mic, fmat, fee_side_bps=10.0, entry_lag_5m=1, compounded=True, eval_start_h=sh)
        r_cta_v12 = run_frozen_cta_v2_core(p1, p5, mic, fmat, fee_side_bps=6.0, target_vol_ann=0.12, compounded=True, eval_start_h=sh)

        r_c32 = run_spot_perp_carry_1h_sim(p1, fmat, frozen_carry_majors_config(fee_side_bps=16.0), eval_start_h=sh)
        r_c16 = run_spot_perp_carry_1h_sim(p1, fmat, frozen_carry_majors_config(fee_side_bps=8.0), eval_start_h=sh)
        r_c40 = run_spot_perp_carry_1h_sim(p1, fmat, frozen_carry_majors_config(fee_side_bps=20.0, entry_lag_h=1), eval_start_h=sh)

        d_cta = _daily_comp(r_cta["eq_5m"], r_cta["ts_5m"])
        d_cta_s = _daily_comp(r_cta_s["eq_5m"], r_cta_s["ts_5m"])
        d_cta_v12 = _daily_comp(r_cta_v12["eq_5m"], r_cta_v12["ts_5m"])

        d_c32 = r_c32["daily_ret"]
        d_c16 = r_c16["daily_ret"]
        d_c40 = r_c40["daily_ret"]

        btc_idx = p1.sym_to_idx["BTCUSDT"]
        st5 = sh * 12
        btc_5m = p5.close[st5 : st5 + len(r_cta["ts_5m"]), btc_idx].astype(np.float64)
        btc_s = pd.Series(btc_5m, index=pd.to_datetime(r_cta["ts_5m"], unit="ms", utc=True)).resample("1D").last().dropna()
        d_btc = btc_s / btc_s.shift(1).fillna(float(p5.open[st5, btc_idx])) - 1.0

        # Align on common UTC days
        df = pd.DataFrame({
            "CTA_L1_12b": d_cta,
            "CARRY_32b": d_c32,
            "CARRY_16bVIP": d_c16,
            "CARRY_40bLag": d_c40,
            "PM_CTA1_CARRY1_32b": d_cta + d_c32,
            "PM_CTA1_CARRY1_16bVIP": d_cta + d_c16,
            "PM_STRESS_20b5m_40b1h": d_cta_s + d_c40,
            "PM_LIVE_V12_CARRY1_32b": d_cta_v12 + d_c32,
            "BTC": d_btc,
        }).dropna()

        corr_cc = float(df["CTA_L1_12b"].corr(df["CARRY_32b"]))
        print(f"  Carry_32b decomp: {r_c32['metrics']}")
        print(f"  Corr(CTA_L1, CARRY_32b) = {corr_cc:+.3f}")

        era_dict = {"corr_cta_carry": round(corr_cc, 3), "carry_32b_detail": r_c32["metrics"]}
        for k in series_keys:
            pooled[k].append(df[k])
            if k == "BTC":
                continue
            st = _stats_from_daily(df[k], df["BTC"])
            era_dict[k] = st
            print(
                f"  {k:24s} | Net {st['net_pct']:+6.1f}% (CAGR {st['cagr_pct']:+5.1f}%) "
                f"| dPF {st['dPF']:.3f} | SR {st['SR_NW']:+5.2f} | DD {st['daily_DD']:+6.2f}% | Calm {st['calmar']:+5.2f} | M+ {st['M_pos']:>5s} | BTCr {st['BTCr']:+.3f}",
                flush=True,
            )
        era_out[tag] = era_dict

    print("\n==================== POOLED 39-MONTH SUMMARY (1,189 DAYS) ====================", flush=True)
    btc_all = pd.concat(pooled["BTC"]).sort_index()
    pooled_out = {}
    for k in series_keys:
        if k == "BTC":
            continue
        s_all = pd.concat(pooled[k]).sort_index()
        st = _stats_from_daily(s_all, btc_all)
        pooled_out[k] = st
        print(
            f"  {k:24s} | Net {st['net_pct']:+6.1f}% (CAGR {st['cagr_pct']:+5.1f}%) "
            f"| dPF {st['dPF']:.3f} | SR {st['SR_NW']:+5.2f} | DD {st['daily_DD']:+6.2f}% | Calm {st['calmar']:+5.2f} | M+ {st['M_pos']:>5s} | BTCr {st['BTCr']:+.3f}",
            flush=True,
        )

    print("\n==================== POOLED OOS ONLY (HIST + FWD = 17.1m) ====================", flush=True)
    btc_oos = pd.concat([pooled["BTC"][0], pooled["BTC"][2]]).sort_index()
    oos_out = {}
    for k in series_keys:
        if k == "BTC":
            continue
        s_oos = pd.concat([pooled[k][0], pooled[k][2]]).sort_index()
        st = _stats_from_daily(s_oos, btc_oos)
        oos_out[k] = st
        print(
            f"  {k:24s} | Net {st['net_pct']:+6.1f}% (CAGR {st['cagr_pct']:+5.1f}%) "
            f"| dPF {st['dPF']:.3f} | SR {st['SR_NW']:+5.2f} | DD {st['daily_DD']:+6.2f}% | Calm {st['calmar']:+5.2f} | M+ {st['M_pos']:>5s}",
            flush=True,
        )

    out_path = DATA_DIR / "results" / "phase12_portfolio_oos_exam.json"
    out_path.write_text(json.dumps({"eras": era_out, "pooled_39m": pooled_out, "pooled_oos_17m": oos_out}, indent=2))
    print(f"\n[Phase 12] Saved blind OOS portfolio audit to {out_path}", flush=True)


if __name__ == "__main__":
    main()
