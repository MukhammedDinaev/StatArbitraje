"""Phase 9E — Deep Plateau, Stress & 100-Seed DEV Placebo Audit on `L2` (`All3_Slow4 + DB 3.5%`, STRICTLY DEV ONLY!).

ZERO peeking at HIST (`2022-05..2023-05`) or FWD (`2026-07..2026-12`).
Verifies that our ultra-clean Occam's-Razor winner `L2` (`1/3 EWMAC_Slow4 + 1/3 Carver ContBreakout
+ 1/3 Slow TSMOM4`, `Top-10 Tier A`, `rolling_336`, `inv_vol`, `min_trade_delta = 3.5%`):
  1. Sits in the middle of a wide, flat plateau across `min_trade_delta`, `top_n`, `rebalance_h`, `target_vol`.
  2. Survives `20 bps + 5m lag` and `24 bps + 5m lag` with minimal degradation.
  3. Checks 3 clean pairwise additions on `L2` (`BasisShield_10b`, `CarverHump`, `TS80_XS20`, `L2 + 25% S2_DualMom`).
  4. Passes a 100-seed Circular-Shift Placebo strictly on DEV (`p < 0.01`).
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
from statarb.path_ab_strategies import eval_5m_equity, run_frozen_path_b_sleeve2
from statarb.simulator import _build_funding_lookup


def main() -> None:
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)
    n_h, n_sym = p1.close.shape
    btc_idx = p1.sym_to_idx["BTCUSDT"]

    close = p1.close.astype(np.float64)
    high = p1.high.astype(np.float64)
    low = p1.low.astype(np.float64)
    log_c = np.where(close > 0.0, np.log(close), np.nan)
    _, vol_14d = _rolling_mean_std_2d(micro.ret_1h, 336, 72)
    vol_14d = np.maximum(vol_14d.astype(np.float64), 1e-4)

    spans = (32, 64, 128, 192, 256, 512, 768)
    emas = {s: _ema_2d(log_c, s) for s in spans}

    def _ew(f: int, s: int) -> np.ndarray:
        raw = (emas[f] - emas[s]) / (vol_14d * math.sqrt(s * 0.25))
        return np.clip(np.tanh(raw * 0.8), -1.0, 1.0)

    def _ew_hump(f: int, s: int) -> np.ndarray:
        z = (emas[f] - emas[s]) / (vol_14d * math.sqrt(s * 0.25))
        raw = z * np.exp(-0.12 * np.minimum(z * z, 25.0))
        return np.clip(np.tanh(raw * 0.9), -1.0, 1.0)

    ew_slow4 = (_ew(32, 128) + _ew(64, 256) + _ew(128, 512) + _ew(192, 768)) / 4.0
    ew_hump4 = (_ew_hump(32, 128) + _ew_hump(64, 256) + _ew_hump(128, 512) + _ew_hump(192, 768)) / 4.0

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
    all3_hump = (ew_hump4 + cont_brk + tsmom_slow4) / 3.0

    # Cross-sectional demeaned relative trend inside Tier A
    xs_all3 = np.zeros_like(all3_s4)
    for h in range(n_h):
        ok = p1.in_tier_a[h] & np.isfinite(all3_s4[h])
        if ok.sum() >= 10:
            v = all3_s4[h, ok]
            xs_all3[h, ok] = np.clip((v - float(np.mean(v))) / max(float(np.std(v)), 0.10) * 0.5, -1.0, 1.0)
    all3_ts80_xs20 = 0.80 * all3_s4 + 0.20 * xs_all3

    hdr = (
        f"{'Phase 9E L2 Deep Plateau (DEV 22m)':38s} | {'Net%':>6s} | {'Fee%':>5s} | {'Fnd%':>5s} | {'T/d':>4s} "
        f"| {'dPF':>4s} | {'wo2':>4s} | {'H1  /H2  ':>9s} | {'SR':>5s} | {'sH1 /sH2 ':>11s} | {'DD5m%':>6s} | {'Calm':>5s} | {'M+':>5s} | {'BTCr':>5s}"
    )
    print("\n=== PHASE 9E: L2 (`All3_Slow4 + DB 3.5%`) WIDE PLATEAU, STRESS & 100-SEED DEV PLACEBO ===")
    print(hdr)
    print("-" * len(hdr))

    grid = [
        # Deadband plateau (2.0% .. 5.0%)
        ("DB_2.0pct",                   all3_s4,       {"min_trade_delta": 0.020}),
        ("DB_2.5pct",                   all3_s4,       {"min_trade_delta": 0.025}),
        ("DB_3.0pct",                   all3_s4,       {"min_trade_delta": 0.030}),
        ("DB_3.5pct (CENTER)",          all3_s4,       {"min_trade_delta": 0.035}),
        ("DB_4.0pct",                   all3_s4,       {"min_trade_delta": 0.040}),
        ("DB_4.5pct",                   all3_s4,       {"min_trade_delta": 0.045}),
        ("DB_5.0pct",                   all3_s4,       {"min_trade_delta": 0.050}),

        # Universe Top-N plateau (8, 10, 12, 15)
        ("TOP_08_TierA",                all3_s4,       {"top_n": 8,  "min_trade_delta": 0.035}),
        ("TOP_10_TierA (CENTER)",       all3_s4,       {"top_n": 10, "min_trade_delta": 0.035}),
        ("TOP_12_TierA",                all3_s4,       {"top_n": 12, "min_trade_delta": 0.035}),
        ("TOP_15_TierA",                all3_s4,       {"top_n": 15, "min_trade_delta": 0.035}),

        # Rebalance cadence plateau (4h, 8h, 12h)
        ("REBAL_4h (CENTER)",           all3_s4,       {"rebalance_h": 4,  "min_trade_delta": 0.035}),
        ("REBAL_8h",                    all3_s4,       {"rebalance_h": 8,  "min_trade_delta": 0.035}),
        ("REBAL_12h",                   all3_s4,       {"rebalance_h": 12, "min_trade_delta": 0.035}),

        # Target Vol scaling (12%, 13%, 15% — check -30% DD simultaneous with +50% Net!)
        ("VOL_12pct (DD target <=6.5)", all3_s4,       {"target_vol_ann": 0.12, "min_trade_delta": 0.035}),
        ("VOL_13pct (DD target <=6.8)", all3_s4,       {"target_vol_ann": 0.13, "min_trade_delta": 0.035}),
        ("VOL_15pct (BASE)",            all3_s4,       {"target_vol_ann": 0.15, "min_trade_delta": 0.035}),

        # Pairwise additions on L2
        ("ADD_BasisShield_10b",         all3_s4,       {"min_trade_delta": 0.035, "adverse_basis_shield_bps": 10.0}),
        ("ADD_CarverHump_012",          all3_hump,     {"min_trade_delta": 0.035}),
        ("ADD_TS80_XS20",               all3_ts80_xs20,{"min_trade_delta": 0.035}),

        # Stress tests on L2 (15% vol and 13% vol)
        ("STRESS_20b+5m_L2_v15",        all3_s4,       {"min_trade_delta": 0.035, "fee_side_bps": 10.0, "entry_lag_5m": 1}),
        ("STRESS_24b+5m_L2_v15",        all3_s4,       {"min_trade_delta": 0.035, "fee_side_bps": 12.0, "entry_lag_5m": 1}),
        ("STRESS_20b+5m_L2_v13",        all3_s4,       {"target_vol_ann": 0.13, "min_trade_delta": 0.035, "fee_side_bps": 10.0, "entry_lag_5m": 1}),
    ]

    out = []
    eq_l2 = None
    ts_5m = None
    for nm, smat, kw in grid:
        res = run_cta_v2_sim(p1, p5, micro, smat.astype(np.float32), fmat, **kw)
        m = {k: v for k, v in res["metrics"].items() if k != "monthly_mtm"}
        m["name"] = nm
        out.append(m)
        if nm == "DB_3.5pct (CENTER)":
            eq_l2 = res["eq_5m"]; ts_5m = res["ts_5m"]
        print(
            f"{nm:38s} | {m['net_pct']:+6.1f} | {m['fee_pct']:+5.1f} | {m['fund_pct']:+5.1f} | {m['turn_d']:4.2f} "
            f"| {m['dPF']:4.2f} | {m['wo2']:4.2f} | {m['H1']:4.2f}/{m['H2']:4.2f} "
            f"| {m['SR']:+5.2f} | {m['sH1']:+5.2f}/{m['sH2']:+5.2f} | {m['DD5m']:+6.2f} | {m['calmar']:+5.2f} | {m['M_pos']:>5s} | {m['BTCr']:+5.2f}",
            flush=True,
        )

    # Also check L2 + 25% S2_DualMom blend strictly on DEV
    r_s2 = run_frozen_path_b_sleeve2(p1, p5, micro, fmat)
    btc_5m = p5.close[p1.dev_start_idx * 12:p1.dev_start_idx * 12 + len(ts_5m), btc_idx].astype(np.float64)
    h2_ms = int(p1.ts_ms[p1.h2_start_idx])
    for w_s2, sc in [(0.25, 1.0), (0.25, 1.15), (0.35, 1.15)]:
        eq_b = 1.0 + sc * ((1.0 - w_s2) * (eq_l2 - 1.0) + w_s2 * (r_s2["eq_5m"] - 1.0))
        ev = eval_5m_equity(eq_b, ts_5m, btc_5m, h2_ms=h2_ms)
        print(
            f"{f'BLEND_L2_{int((1-w_s2)*100)}_S2_{int(w_s2*100)}_x{sc:.2f}':38s} | {ev['net_pct']:+6.1f} |    -- |    -- |   -- "
            f"| {ev['dPF']:4.2f} | {ev['wo2']:4.2f} | {ev['H1']:4.2f}/{ev['H2']:4.2f} "
            f"| {ev['SR']:+5.2f} | {ev['sH1']:+5.2f}/{ev['sH2']:+5.2f} | {ev['DD5m']:+6.2f} | {ev['calmar']:+5.2f} | {ev['M_pos']:>5s} | {ev['BTCr']:+5.2f}",
            flush=True,
        )

    # 100-seed Circular-Shift Placebo strictly on DEV for L2 (`All3_Slow4 + DB 3.5%`)
    rng = np.random.default_rng(2026)
    s32 = all3_s4.astype(np.float32)
    obs_m = [x for x in out if x["name"] == "DB_3.5pct (CENTER)"][0]
    p_srs = []; p_pfs = []
    for _ in range(100):
        sh = int(rng.integers(168, n_h - 168))
        rm = run_cta_v2_sim(p1, p5, micro, np.roll(s32, sh, axis=0), fmat, min_trade_delta=0.035)["metrics"]
        p_srs.append(rm["SR"]); p_pfs.append(rm["dPF"])
    p_sr = (sum(1 for x in p_srs if x >= obs_m["SR"]) + 1) / (len(p_srs) + 1)
    p_pf = (sum(1 for x in p_pfs if x >= obs_m["dPF"]) + 1) / (len(p_pfs) + 1)
    print(f"\n[DEV 100-seed Placebo L2] obs SR={obs_m['SR']:+.2f} vs med={np.median(p_srs):+.2f}, max={np.max(p_srs):+.2f} -> p_SR={p_sr:.4f}, p_PF={p_pf:.4f}", flush=True)

    (DATA_DIR / "results" / "phase9e_l2_plateau_dev.json").write_text(json.dumps({"grid": out, "placebo_100": {"obs_sr": obs_m["SR"], "med_sr": float(np.median(p_srs)), "max_sr": float(np.max(p_srs)), "p_sr": round(p_sr, 4), "p_pf": round(p_pf, 4)}}, indent=2))
    print("[Phase 9E] Done!", flush=True)


if __name__ == "__main__":
    main()
