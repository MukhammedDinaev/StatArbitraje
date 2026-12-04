"""Phase 9D — Finalist Assembly, Wide Parameter Plateau Audit & DEV Placebo for `CTA-v2` (STRICTLY DEV ONLY!).

ZERO peeking at HIST (`2022-05..2023-05`) or FWD (`2026-07..2026-12`).
Builds directly on Phase 9A-9C winners (all strictly symmetric, `AvgN ~ 0.00`, zero regime traps):
  1. Signal: `All3_Slow4` = equal 1/3 blend of:
       - `EWMAC_Slow4` (`32/128, 64/256, 128/512, 192/768`)
       - `Carver ContBreakout` (`168, 336, 672h`)
       - `TSMOM_Slow4` (`168, 336, 504, 720h`)
  2. Optional anti-giveback: `RevTrim8` (when fast `8/32` opposes slow signal, trim by 50%).
  3. Portfolio construction: Causal Ledoit-Wolf `ShrinkMV` (`cov_shrink = 0.50`), causal `EWMA_240` vol,
     no-trade deadband `3.5%`, `Top-10 Tier A`.

Audits:
  - Clean incremental ablation ladder (`v1` -> `All3_Slow4` -> `+DB3.5` -> `+EWMA240` -> `+ShrinkMV` -> `+RevTrim8`)
  - Wide plateau sweeps across `cov_shrink`, `min_trade_delta`, `trim_mult`, `top_n`, `target_vol`
  - Stress tests (`20 bps + 5m lag`, `24 bps + 5m lag`)
  - 50-seed Circular-Shift Placebo strictly on DEV (`p < 0.01` verification before freezing!)
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from phase9c_cta_v2_composition_dev import run_cta_v2_sim
from statarb.ch import DATA_DIR
from statarb.cta_engine import _ema_2d
from statarb.data_loader import load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import _rolling_mean_std_2d, compute_micro_features
from statarb.simulator import _build_funding_lookup


def main() -> None:
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)
    n_h, n_sym = p1.close.shape

    close = p1.close.astype(np.float64)
    high = p1.high.astype(np.float64)
    low = p1.low.astype(np.float64)
    log_c = np.where(close > 0.0, np.log(close), np.nan)
    _, vol_14d = _rolling_mean_std_2d(micro.ret_1h, 336, 72)
    vol_14d = np.maximum(vol_14d.astype(np.float64), 1e-4)

    spans = (8, 16, 32, 64, 128, 192, 256, 512, 768)
    emas = {s: _ema_2d(log_c, s) for s in spans}

    def _ew(f: int, s: int) -> np.ndarray:
        raw = (emas[f] - emas[s]) / (vol_14d * math.sqrt(s * 0.25))
        return np.clip(np.tanh(raw * 0.8), -1.0, 1.0)

    ew_8_32 = _ew(8, 32)
    ew_slow3 = (_ew(32, 128) + _ew(64, 256) + _ew(128, 512)) / 3.0
    ew_slow4 = (_ew(32, 128) + _ew(64, 256) + _ew(128, 512) + _ew(192, 768)) / 4.0

    df_hi = pd.DataFrame(high); df_lo = pd.DataFrame(low)
    brk_parts = []
    for N in (168, 336, 672):
        hN = df_hi.rolling(N, min_periods=N // 2).max().to_numpy(dtype=np.float64)
        lN = df_lo.rolling(N, min_periods=N // 2).min().to_numpy(dtype=np.float64)
        raw_b = np.clip((close - 0.5 * (hN + lN)) / np.maximum(0.5 * (hN - lN), 1e-6), -1.0, 1.0)
        brk_parts.append(_ema_2d(raw_b, max(12, N // 16)))
    cont_brk = sum(brk_parts) / len(brk_parts)

    ts_slow = []
    for L in (168, 336, 504, 720):
        rL = np.full((n_h, n_sym), np.nan, dtype=np.float64)
        rL[L:] = log_c[L:] - log_c[:-L]
        ts_slow.append(np.clip(np.tanh((rL / (vol_14d * math.sqrt(L))) * 0.75), -1.0, 1.0))
    tsmom_slow4 = sum(ts_slow) / len(ts_slow)

    all3_s4 = (ew_slow4 + cont_brk + tsmom_slow4) / 3.0
    all3_s4_rt60 = np.where(all3_s4 * ew_8_32 < 0.0, all3_s4 * 0.60, all3_s4)
    all3_s4_rt50 = np.where(all3_s4 * ew_8_32 < 0.0, all3_s4 * 0.50, all3_s4)
    all3_s4_rt40 = np.where(all3_s4 * ew_8_32 < 0.0, all3_s4 * 0.40, all3_s4)

    hdr = (
        f"{'Phase 9D Finalist & Plateau (DEV 22m)':38s} | {'Net%':>6s} | {'Fee%':>5s} | {'Fnd%':>5s} | {'AvgN':>6s} "
        f"| {'dPF':>4s} | {'wo2':>4s} | {'H1  /H2  ':>9s} | {'SR':>5s} | {'sH1 /sH2 ':>11s} | {'DD5m%':>6s} | {'Calm':>5s} | {'M+':>5s} | {'BTCr':>5s}"
    )
    print("\n=== PHASE 9D: FINALIST ABLATION LADDER & PLATEAU VERIFICATION (DEV ONLY, 12bps TAKER + EXACT FUNDING) ===")
    print(hdr)
    print("-" * len(hdr))

    grid = [
        # 1. Exact Incremental Ladder from v1 -> CTA-v2A & CTA-v2B
        ("L0_V1_BASELINE (EWMAC_Slow3)",          ew_slow3,     {}),
        ("L1_All3_Slow4",                         all3_s4,      {}),
        ("L2_All3_Slow4 + DB3.5",                 all3_s4,      {"min_trade_delta": 0.035}),
        ("L3_All3_Slow4 + DB3.5 + EWMA240",       all3_s4,      {"min_trade_delta": 0.035, "vol_mode": "ewma_240"}),
        ("L4_V2A (+ ShrinkMV_050)",               all3_s4,      {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50}),
        ("L5_V2B (V2A + RevTrim8_50)",            all3_s4_rt50, {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50}),
        ("L5b_V2A + BasisShield_10b",             all3_s4,      {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50, "adverse_basis_shield_bps": 10.0}),
        ("L5c_V2B + BasisShield_10b",             all3_s4_rt50, {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50, "adverse_basis_shield_bps": 10.0}),
        ("L5d_V2B + DualEWMA_Vol",                all3_s4_rt50, {"min_trade_delta": 0.035, "vol_mode": "dual_ewma", "cov_mode": "shrink_mv", "cov_shrink": 0.50}),
        ("L5e_V2A + Rolling336_Vol",              all3_s4,      {"min_trade_delta": 0.035, "vol_mode": "rolling_336", "cov_mode": "shrink_mv", "cov_shrink": 0.50}),
        ("L5f_V2B + Rolling336_Vol",              all3_s4_rt50, {"min_trade_delta": 0.035, "vol_mode": "rolling_336", "cov_mode": "shrink_mv", "cov_shrink": 0.50}),

        # 2. Plateau Check on V2B: cov_shrink, deadband, trim_mult, top_n, target_vol
        ("P_V2B_shrink_035",                      all3_s4_rt50, {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.35}),
        ("P_V2B_shrink_065",                      all3_s4_rt50, {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.65}),
        ("P_V2B_shrink_080",                      all3_s4_rt50, {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.80}),
        ("P_V2B_db_2.5pct",                       all3_s4_rt50, {"min_trade_delta": 0.025, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50}),
        ("P_V2B_db_4.5pct",                       all3_s4_rt50, {"min_trade_delta": 0.045, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50}),
        ("P_V2B_trim_060",                        all3_s4_rt60, {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50}),
        ("P_V2B_trim_040",                        all3_s4_rt40, {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50}),
        ("P_V2B_top08",                           all3_s4_rt50, {"top_n": 8,  "min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50}),
        ("P_V2B_top12",                           all3_s4_rt50, {"top_n": 12, "min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50}),
        ("P_V2B_top15",                           all3_s4_rt50, {"top_n": 15, "min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50}),
        ("P_V2B_vol13pct (Ultra-Low DD)",         all3_s4_rt50, {"target_vol_ann": 0.13, "min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50}),
        ("P_V2A_vol13pct (Ultra-Low DD)",         all3_s4,      {"target_vol_ann": 0.13, "min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50}),

        # 3. Stress Tests (20 bps + 5m lag, 24 bps + 5m lag) on V2A and V2B
        ("STRESS_20b+5m_V2A",                     all3_s4,      {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50, "fee_side_bps": 10.0, "entry_lag_5m": 1}),
        ("STRESS_20b+5m_V2B",                     all3_s4_rt50, {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50, "fee_side_bps": 10.0, "entry_lag_5m": 1}),
        ("STRESS_24b+5m_V2B",                     all3_s4_rt50, {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50, "fee_side_bps": 12.0, "entry_lag_5m": 1}),
    ]

    out = []
    res_map = {}
    for nm, smat, kw in grid:
        res = run_cta_v2_sim(p1, p5, micro, smat.astype(np.float32), fmat, **kw)
        m = {k: v for k, v in res["metrics"].items() if k != "monthly_mtm"}
        m["name"] = nm
        out.append(m)
        res_map[nm] = m
        print(
            f"{nm:38s} | {m['net_pct']:+6.1f} | {m['fee_pct']:+5.1f} | {m['fund_pct']:+5.1f} | {m['avg_net']:+6.3f} "
            f"| {m['dPF']:4.2f} | {m['wo2']:4.2f} | {m['H1']:4.2f}/{m['H2']:4.2f} "
            f"| {m['SR']:+5.2f} | {m['sH1']:+5.2f}/{m['sH2']:+5.2f} | {m['DD5m']:+6.2f} | {m['calmar']:+5.2f} | {m['M_pos']:>5s} | {m['BTCr']:+5.2f}",
            flush=True,
        )

    # 4. 50-Seed Circular-Shift Placebo strictly on DEV for BOTH V2A and V2B
    rng = np.random.default_rng(123)
    kw_v2 = {"min_trade_delta": 0.035, "vol_mode": "ewma_240", "cov_mode": "shrink_mv", "cov_shrink": 0.50}
    placebos = {}
    for tag, smat, obs_key in [("V2A", all3_s4, "L4_V2A (+ ShrinkMV_050)"), ("V2B", all3_s4_rt50, "L5_V2B (V2A + RevTrim8_50)")]:
        obs_sr = res_map[obs_key]["SR"]
        obs_pf = res_map[obs_key]["dPF"]
        p_srs = []; p_pfs = []
        s32 = smat.astype(np.float32)
        for _ in range(50):
            sh = int(rng.integers(168, n_h - 168))
            rm = run_cta_v2_sim(p1, p5, micro, np.roll(s32, sh, axis=0), fmat, **kw_v2)["metrics"]
            p_srs.append(rm["SR"]); p_pfs.append(rm["dPF"])
        p_sr = (sum(1 for x in p_srs if x >= obs_sr) + 1) / (len(p_srs) + 1)
        p_pf = (sum(1 for x in p_pfs if x >= obs_pf) + 1) / (len(p_pfs) + 1)
        placebos[tag] = {"obs_sr": obs_sr, "med_sr": float(np.median(p_srs)), "max_sr": float(np.max(p_srs)), "p_sr": round(p_sr, 4), "p_pf": round(p_pf, 4)}
        print(f"\n[DEV 50-seed Placebo {tag}] obs SR={obs_sr:+.2f} vs med={np.median(p_srs):+.2f}, max={np.max(p_srs):+.2f} -> p_SR={p_sr:.4f}, p_PF={p_pf:.4f}", flush=True)

    out_path = DATA_DIR / "results" / "phase9d_cta_v2_finalists_dev.json"
    out_path.write_text(json.dumps({"grid": out, "placebos_dev": placebos}, indent=2))
    print(f"\n[Phase 9D] Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
