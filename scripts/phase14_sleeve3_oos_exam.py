"""Phase 14 (Spec 14): SINGLE-SHOT BLIND OOS EXAM — `SPOTLEAD_FLOW_V1` (Sleeve 3) & 3-Sleeve Portfolio.

Frozen candidate from DEV plateau (`48..120h`, `r=24h` for low fee drag under 20 bps stress):
  - Signal: `tanh(0.6 * zscore_720h(EMA_96h(spot_taker_imb - perp_taker_imb)))`
  - Universe: Causal `Top-15 Tier A`, `rebalance_h = 24h`, `min_trade_delta = 2.0%`, `15%` vol target.
  - ZERO parameter edits after viewing `HIST` (`2022-05..2023-05`) or `FWD` (`2026-07..2026-12`).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from phase8_path_ab_double_blind_oos import load_hist_panels
from statarb.carry_engine import frozen_carry_majors_config, run_spot_perp_carry_1h_sim
from statarb.ch import DATA_DIR
from statarb.cta_engine import CTAConfig, _ema_2d, run_cta_5m_sim
from statarb.cta_v2 import run_frozen_cta_v2_core
from statarb.data_loader import LOCKBOX_START_MS, Panel1H, load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import _rolling_mean_std_2d, compute_micro_features
from statarb.simulator import _build_funding_lookup
from statarb.validation import newey_west_sharpe, profit_factor


def compute_spotlead_flow_v1(p1: Panel1H) -> np.ndarray:
    s_qv = p1.spot_qv.astype(np.float64)
    s_tb = p1.spot_tb_qv.astype(np.float64)
    p_qv = p1.qv.astype(np.float64)
    p_tb = p1.tb_qv.astype(np.float64)
    s_imb = np.where(s_qv > 1e3, 2.0 * s_tb / np.maximum(s_qv, 1e-9) - 1.0, np.nan)
    p_imb = np.where(p_qv > 1e3, 2.0 * p_tb / np.maximum(p_qv, 1e-9) - 1.0, np.nan)
    diff = _ema_2d(s_imb - p_imb, 96)
    mu, sd = _rolling_mean_std_2d(diff.astype(np.float32), 720, 168)
    z = (diff - mu.astype(np.float64)) / np.maximum(sd.astype(np.float64), 1e-4)
    return np.clip(np.tanh(z * 0.6), -1.0, 1.0).astype(np.float32)


def _daily_comp(eq: np.ndarray, ts_ms: np.ndarray) -> pd.Series:
    s = pd.Series(eq, index=pd.to_datetime(ts_ms, unit="ms", utc=True)).resample("1D").last().dropna()
    return s / s.shift(1).fillna(1.0) - 1.0


def _stats(d: pd.Series, btc: pd.Series) -> dict[str, float | str]:
    arr = d.to_numpy(dtype=np.float64)
    n = max(len(arr), 1)
    eq = np.cumprod(1.0 + arr)
    rm = np.maximum.accumulate(eq)
    dd = float(np.min(eq / rm - 1.0) * 100.0)
    cagr = float((max(float(eq[-1]), 1e-6) ** (365.0 / n) - 1.0) * 100.0)
    j = pd.concat([d.rename("p"), btc.rename("b")], axis=1).dropna()
    bc = float(j["p"].corr(j["b"])) if len(j) > 5 else 0.0
    return {
        "days": int(n),
        "net_pct": round(float((eq[-1] - 1.0) * 100.0), 2),
        "cagr_pct": round(cagr, 2),
        "dPF": round(profit_factor(arr), 3),
        "SR_NW": round(newey_west_sharpe(arr), 2),
        "daily_DD": round(dd, 2),
        "calmar": round(cagr / max(abs(dd), 0.1), 2),
        "BTCr": round(bc, 3),
    }


def main() -> None:
    print("[Phase 14] Loading HIST, DEV, and FULL_LOCKBOX (single-shot blind OOS exam for Sleeve 3)...", flush=True)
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

    keys = ["CTA_L1", "SPOTLEAD_12b", "SPOTLEAD_20b5m", "PM2_CTA_CARRY", "PM3_70CTA_30SL_CARRY", "PM3_STRESS", "BTC"]
    pooled: dict[str, list[pd.Series]] = {k: [] for k in keys}
    out = {"eras": {}}

    for tag, p1, p5, mic, fmat, sh in eras:
        print(f"\n==================== {tag} ====================", flush=True)
        sig_sl = compute_spotlead_flow_v1(p1)
        cfg_sl = CTAConfig(tier="A", top_n=15, include_btc=True, rebalance_h=24, short_scale=1.0,
                           target_vol_ann=0.15, max_gross_leverage=1.50, max_coin_weight=0.25,
                           vol_window_h=336, min_trade_delta=0.02, fee_side_bps=6.0, compounded=True)
        cfg_sl_s = CTAConfig(tier="A", top_n=15, include_btc=True, rebalance_h=24, short_scale=1.0,
                             target_vol_ann=0.15, max_gross_leverage=1.50, max_coin_weight=0.25,
                             vol_window_h=336, min_trade_delta=0.02, fee_side_bps=10.0, entry_lag_5m=1, compounded=True)

        r_cta = run_frozen_cta_v2_core(p1, p5, mic, fmat, fee_side_bps=6.0, compounded=True, eval_start_h=sh)
        r_cta_s = run_frozen_cta_v2_core(p1, p5, mic, fmat, fee_side_bps=10.0, entry_lag_5m=1, compounded=True, eval_start_h=sh)
        r_car = run_spot_perp_carry_1h_sim(p1, fmat, frozen_carry_majors_config(fee_side_bps=16.0), eval_start_h=sh)
        r_car_s = run_spot_perp_carry_1h_sim(p1, fmat, frozen_carry_majors_config(fee_side_bps=20.0, entry_lag_h=1), eval_start_h=sh)
        r_sl = run_cta_5m_sim(p1, p5, mic, sig_sl, fmat, cfg_sl, eval_start_h=sh)
        r_sl_s = run_cta_5m_sim(p1, p5, mic, sig_sl, fmat, cfg_sl_s, eval_start_h=sh)

        d_cta = _daily_comp(r_cta["eq_5m"], r_cta["ts_5m"])
        d_cta_s = _daily_comp(r_cta_s["eq_5m"], r_cta_s["ts_5m"])
        d_sl = _daily_comp(r_sl["eq_5m"], r_sl["ts_5m"])
        d_sl_s = _daily_comp(r_sl_s["eq_5m"], r_sl_s["ts_5m"])
        d_car = r_car["daily_ret"]
        d_car_s = r_car_s["daily_ret"]

        btc_idx = p1.sym_to_idx["BTCUSDT"]
        st5 = sh * 12
        btc_5m = p5.close[st5 : st5 + len(r_cta["ts_5m"]), btc_idx].astype(np.float64)
        btc_s = pd.Series(btc_5m, index=pd.to_datetime(r_cta["ts_5m"], unit="ms", utc=True)).resample("1D").last().dropna()
        d_btc = btc_s / btc_s.shift(1).fillna(float(p5.open[st5, btc_idx])) - 1.0

        df = pd.DataFrame({
            "CTA_L1": d_cta,
            "SPOTLEAD_12b": d_sl,
            "SPOTLEAD_20b5m": d_sl_s,
            "PM2_CTA_CARRY": d_cta + d_car,
            "PM3_70CTA_30SL_CARRY": 0.70 * d_cta + 0.30 * d_sl + d_car,
            "PM3_STRESS": 0.70 * d_cta_s + 0.30 * d_sl_s + d_car_s,
            "BTC": d_btc,
        }).dropna()

        corr_sl_cta = float(df["CTA_L1"].corr(df["SPOTLEAD_12b"]))
        print(f"  SPOTLEAD_12b detail: Gr {r_sl['metrics']['gross_pct']:+.1f}%, Fee {r_sl['metrics']['fee_pct']:+.1f}%, Fnd {r_sl['metrics']['fund_pct']:+.1f}%, DD5m {r_sl['metrics']['DD5m']:+.2f}%, AvgN {r_sl['metrics']['avg_net']:+.2f}, CorrCTA {corr_sl_cta:+.3f}")
        ed = {"corr_cta_spotlead": round(corr_sl_cta, 3)}
        for k in keys:
            pooled[k].append(df[k])
            if k == "BTC":
                continue
            st = _stats(df[k], df["BTC"])
            ed[k] = st
            print(f"  {k:22s} | Net {st['net_pct']:+6.1f}% (CAGR {st['cagr_pct']:+5.1f}%) | dPF {st['dPF']:.3f} | SR {st['SR_NW']:+5.2f} | DD {st['daily_DD']:+6.2f}% | Calm {st['calmar']:+5.2f} | BTCr {st['BTCr']:+.3f}", flush=True)
        out["eras"][tag] = ed

    print("\n==================== POOLED 39-MONTH SUMMARY (1,189 DAYS) ====================", flush=True)
    btc_all = pd.concat(pooled["BTC"]).sort_index()
    out["pooled_39m"] = {}
    for k in keys:
        if k == "BTC":
            continue
        st = _stats(pd.concat(pooled[k]).sort_index(), btc_all)
        out["pooled_39m"][k] = st
        print(f"  {k:22s} | Net {st['net_pct']:+6.1f}% (CAGR {st['cagr_pct']:+5.1f}%) | dPF {st['dPF']:.3f} | SR {st['SR_NW']:+5.2f} | DD {st['daily_DD']:+6.2f}% | Calm {st['calmar']:+5.2f}", flush=True)

    print("\n==================== POOLED OOS ONLY (HIST + FWD = 17.1m) ====================", flush=True)
    btc_oos = pd.concat([pooled["BTC"][0], pooled["BTC"][2]]).sort_index()
    out["pooled_oos_17m"] = {}
    for k in keys:
        if k == "BTC":
            continue
        st = _stats(pd.concat([pooled[k][0], pooled[k][2]]).sort_index(), btc_oos)
        out["pooled_oos_17m"][k] = st
        print(f"  {k:22s} | Net {st['net_pct']:+6.1f}% (CAGR {st['cagr_pct']:+5.1f}%) | dPF {st['dPF']:.3f} | SR {st['SR_NW']:+5.2f} | DD {st['daily_DD']:+6.2f}% | Calm {st['calmar']:+5.2f}", flush=True)

    out_path = DATA_DIR / "results" / "phase14_sleeve3_oos_exam.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[Phase 14] Saved Sleeve 3 OOS exam to {out_path}", flush=True)


if __name__ == "__main__":
    main()
