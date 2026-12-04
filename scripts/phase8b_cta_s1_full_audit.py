"""Phase 8B: Complete 39-Month Audit & Pooled 100-Seed Placebo for Frozen `PATHB_S1_EWMAC_Slow_12b`.

ZERO parameter changes — audits the exact frozen `run_frozen_path_b_sleeve1` across:
  - 12 bps RT taker (base) vs 20 bps RT + 5m lag stress across DEV, HIST, and FWD
  - Exact 39-month pooled daily series (`SR_NW`, `dPF`, `M+`, `BTCr`, `Calmar`)
  - 100-seed circular-shift placebo across the full 39-month pooled history (`p < 0.01` check!)
  - Exact monthly MTM breakdown for HIST (2022-05..2023-05), DEV (2024-09..2026-06), FWD (2026-07..2026-12)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from phase8_path_ab_double_blind_oos import load_hist_panels
from statarb.ch import DATA_DIR
from statarb.cta_engine import CTAConfig, compute_cta_signals, run_cta_5m_sim
from statarb.data_loader import LOCKBOX_START_MS, load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.path_ab_strategies import eval_5m_equity, run_frozen_path_b_sleeve1
from statarb.simulator import _build_funding_lookup
from statarb.validation import newey_west_sharpe, profit_factor


def _daily_pnl(eq_5m: np.ndarray, ts_5m: np.ndarray) -> pd.Series:
    s = pd.Series(eq_5m, index=pd.to_datetime(ts_5m, unit="ms", utc=True))
    return s.resample("1D").last().dropna().diff().dropna()


def main() -> None:
    p1_dev = load_panel_1h("dev")
    p5_dev = load_panel_5m("dev", mmap=True)
    m_dev = compute_micro_features(p1_dev)
    fdf_dev = load_funding_rates()
    fmat_dev = _build_funding_lookup(fdf_dev, p1_dev.symbols, p1_dev.ts_ms)

    p1_hist, p5_hist, fdf_hist = load_hist_panels()
    m_hist = compute_micro_features(p1_hist)
    fmat_hist = _build_funding_lookup(fdf_hist, p1_hist.symbols, p1_hist.ts_ms)

    p1_full = load_panel_1h("full_lockbox", allow_lockbox=True)
    p5_full = load_panel_5m("full_lockbox", allow_lockbox=True, mmap=True)
    m_full = compute_micro_features(p1_full)
    fmat_full = _build_funding_lookup(fdf_dev, p1_full.symbols, p1_full.ts_ms)
    fwd_h = int(np.searchsorted(p1_full.ts_ms, LOCKBOX_START_MS))

    # Base (12 bps) & Stress (20 bps + 5m lag) on all 3 eras
    print("=== PATHB_S1_EWMAC_Slow: 12bps vs 20bps+5m STRESS ACROSS ALL 3 ERAS ===")
    eras = [
        ("HIST (12m, BLIND)", p1_hist, p5_hist, m_hist, fmat_hist, p1_hist.dev_start_idx, int(p1_hist.ts_ms[p1_hist.h2_start_idx])),
        ("DEV  (22m, IS)",    p1_dev,  p5_dev,  m_dev,  fmat_dev,  p1_dev.dev_start_idx,  int(p1_dev.ts_ms[p1_dev.h2_start_idx])),
        ("FWD  (5.1m, BLIND)",p1_full, p5_full, m_full, fmat_full, fwd_h,                 None),
    ]

    d_base_all = []
    d_stress_all = []
    b_all = []
    stress_summary = {}

    for tag, p1, p5, mic, fmat, sh, h2m in eras:
        btc_idx = p1.sym_to_idx["BTCUSDT"]
        st5 = sh * 12
        r_b = run_frozen_path_b_sleeve1(p1, p5, mic, fmat, fee_side_bps=6.0, entry_lag_5m=0, eval_start_h=sh)
        r_s = run_frozen_path_b_sleeve1(p1, p5, mic, fmat, fee_side_bps=10.0, entry_lag_5m=1, eval_start_h=sh)
        btc_5m = p5.close[st5:st5 + len(r_b["eq_5m"]), btc_idx].astype(np.float64)
        ev_b = eval_5m_equity(r_b["eq_5m"], r_b["ts_5m"], btc_5m, h2_ms=h2m)
        ev_s = eval_5m_equity(r_s["eq_5m"], r_s["ts_5m"], btc_5m, h2_ms=h2m)
        print(f"{tag:18s} | BASE 12b: Net {ev_b['net_pct']:+5.1f}% | Gr {r_b['metrics']['gross_pct']:+5.1f}% | Fee {r_b['metrics']['fee_pct']:+5.1f}% | Fnd {r_b['metrics']['fund_pct']:+5.1f}% | dPF {ev_b['dPF']:.2f} | SR {ev_b['SR']:+.2f} | DD {ev_b['DD5m']:+6.2f}% | M+ {ev_b['M_pos']} | BTCr {ev_b['BTCr']:+.2f}")
        print(f"{'':18s} | STRS 20b+5m: Net {ev_s['net_pct']:+5.1f}% | Gr {r_s['metrics']['gross_pct']:+5.1f}% | Fee {r_s['metrics']['fee_pct']:+5.1f}% | Fnd {r_s['metrics']['fund_pct']:+5.1f}% | dPF {ev_s['dPF']:.2f} | SR {ev_s['SR']:+.2f} | DD {ev_s['DD5m']:+6.2f}% | M+ {ev_s['M_pos']}")
        d_base_all.append(_daily_pnl(r_b["eq_5m"], r_b["ts_5m"]))
        d_stress_all.append(_daily_pnl(r_s["eq_5m"], r_s["ts_5m"]))
        s_btc = pd.Series(btc_5m, index=pd.to_datetime(r_b["ts_5m"], unit="ms", utc=True)).resample("1D").last().pct_change().dropna()
        b_all.append(s_btc)
        stress_summary[tag] = {"base": {k: v for k, v in ev_b.items() if k != "monthly_mtm"}, "stress": {k: v for k, v in ev_s.items() if k != "monthly_mtm"}}

    # Pooled 39-month metrics
    dp_base = pd.concat(d_base_all).sort_index()
    dp_stress = pd.concat(d_stress_all).sort_index()
    db_all = pd.concat(b_all).sort_index()
    j = pd.concat([dp_base.rename("p"), db_all.rename("b")], axis=1).dropna()
    pooled_sr = newey_west_sharpe(dp_base.to_numpy())
    pooled_pf = profit_factor(dp_base.to_numpy())
    pooled_sr_st = newey_west_sharpe(dp_stress.to_numpy())
    pooled_pf_st = profit_factor(dp_stress.to_numpy())
    pooled_btc_r = float(j["p"].corr(j["b"]))
    print(f"\n=== POOLED 39-MONTH SUMMARY (`12bps` / `20bps+5m`) ===")
    print(f"Days={len(dp_base)} | Base: Net +{dp_base.sum()*100:.1f}%, dPF={pooled_pf:.3f}, SR_NW={pooled_sr:+.2f}, BTCr={pooled_btc_r:+.3f}")
    print(f"Days={len(dp_stress)} | Stress 20b+5m: Net +{dp_stress.sum()*100:.1f}%, dPF={pooled_pf_st:.3f}, SR_NW={pooled_sr_st:+.2f}")

    # 100-seed circular-shift placebo pooled across ALL 39 months (independent random shift in each era!)
    s_hist = compute_cta_signals(p1_hist, m_hist)["ewmac_slow"]
    s_dev = compute_cta_signals(p1_dev, m_dev)["ewmac_slow"]
    s_full = compute_cta_signals(p1_full, m_full)["ewmac_slow"]
    cfg_base = CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0, target_vol_ann=0.15, fee_side_bps=6.0)

    rng = np.random.default_rng(2026)
    plac_srs = []
    plac_pfs = []
    for i in range(100):
        sh1 = int(rng.integers(168, len(p1_hist.ts_ms) - 168))
        sh2 = int(rng.integers(168, len(p1_dev.ts_ms) - 168))
        sh3 = int(rng.integers(168, len(p1_full.ts_ms) - 168))
        r1 = run_cta_5m_sim(p1_hist, p5_hist, m_hist, np.roll(s_hist, sh1, axis=0), fmat_hist, cfg_base, eval_start_h=p1_hist.dev_start_idx)
        r2 = run_cta_5m_sim(p1_dev,  p5_dev,  m_dev,  np.roll(s_dev,  sh2, axis=0), fmat_dev,  cfg_base, eval_start_h=p1_dev.dev_start_idx)
        r3 = run_cta_5m_sim(p1_full, p5_full, m_full, np.roll(s_full, sh3, axis=0), fmat_full, cfg_base, eval_start_h=fwd_h)
        dp_p = pd.concat([_daily_pnl(r1["eq_5m"], r1["ts_5m"]), _daily_pnl(r2["eq_5m"], r2["ts_5m"]), _daily_pnl(r3["eq_5m"], r3["ts_5m"])]).to_numpy()
        plac_srs.append(newey_west_sharpe(dp_p))
        plac_pfs.append(profit_factor(dp_p))
    p_sr = (sum(1 for x in plac_srs if x >= pooled_sr) + 1) / (len(plac_srs) + 1)
    p_pf = (sum(1 for x in plac_pfs if x >= pooled_pf) + 1) / (len(plac_pfs) + 1)
    print(f"\n=== 100-SEED POOLED 39-MONTH CIRCULAR-SHIFT PLACEBO ===")
    print(f"SR_NW: obs={pooled_sr:+.2f} vs med={np.median(plac_srs):+.2f}, max={np.max(plac_srs):+.2f} -> p={p_sr:.4f}")
    print(f"dPF:   obs={pooled_pf:.3f} vs med={np.median(plac_pfs):.3f}, max={np.max(plac_pfs):.3f} -> p={p_pf:.4f}")

    # Print monthly MTM tables from phase8 JSON
    d8 = json.load(open(DATA_DIR / "results" / "phase8_path_ab_double_blind_oos.json"))
    for era_k in ["HIST_2022_05_2023_05", "DEV_2024_09_2026_07", "FWD_2026_07_2026_12"]:
        print(f"\n--- Monthly MTM for PATHB_S1_EWMAC_Slow_12b [{era_k}] ---")
        for row in d8[era_k]["PATHB_S1_EWMAC_Slow_12b"]["monthly_mtm"]:
            print(row)

    out = {
        "stress_summary": stress_summary,
        "pooled_39m": {
            "days": int(len(dp_base)),
            "base_net_pct": round(float(dp_base.sum() * 100.0), 1),
            "base_dPF": round(pooled_pf, 3),
            "base_SR_NW": round(pooled_sr, 2),
            "base_BTCr": round(pooled_btc_r, 3),
            "stress_net_pct": round(float(dp_stress.sum() * 100.0), 1),
            "stress_dPF": round(pooled_pf_st, 3),
            "stress_SR_NW": round(pooled_sr_st, 2),
        },
        "placebo_100_pooled": {
            "obs_sr": round(pooled_sr, 3),
            "med_sr": round(float(np.median(plac_srs)), 3),
            "max_sr": round(float(np.max(plac_srs)), 3),
            "p_sr": round(p_sr, 4),
            "obs_pf": round(pooled_pf, 3),
            "med_pf": round(float(np.median(plac_pfs)), 3),
            "max_pf": round(float(np.max(plac_pfs)), 3),
            "p_pf": round(p_pf, 4),
        },
    }
    (DATA_DIR / "results" / "phase8b_cta_s1_full_audit.json").write_text(json.dumps(out, indent=2))
    print("\n[Phase 8B] Saved audit!", flush=True)


if __name__ == "__main__":
    main()
