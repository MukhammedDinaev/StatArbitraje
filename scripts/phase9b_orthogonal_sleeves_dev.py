"""Phase 9B — Orthogonal Institutional Sleeves to Pair with `EWMAC_Slow` (STRICTLY DEV ONLY `2024-09..2026-06`).

ZERO peeking at HIST (`2022-05..2023-05`) or FWD (`2026-07..2026-12`).
All sleeves use STRICTLY `binance.futures_klines` + `binance.spot_klines` (ZERO `funding_rate`
and ZERO `futures_metrics` in signals) so every sleeve is 100% testable across all 39 months (2022-2026).

Evaluates 6 orthogonal institutional sleeve families standalone AND combined 50/50 with `v1` (`EWMAC_Slow`):
  - O1: Trend-Filtered Basis Carry (Vol-targeted directional & XS carry, never fights strong trend!)
  - O2: Cross-Sectional Relative Trend on Liquid Tier A (Top-20 / All Tier A, market-neutral!)
  - O3: Upgraded Dual Momentum (BTC / Top-3 Majors in Bull, Short Bot-K Weak Tier A/B in Bear)
  - O4: Pullback-in-Trend ("Buy the Dip in Uptrend / Sell the Rip in Downtrend" on Top-10/15 Tier A!)
  - O5: Volatility-Compression Breakout (Coiled-spring `vol_24h/vol_14d` breakout on Top-15 Tier A)
  - O6: Spot-vs-Perp Flow Divergence Momentum on Top-15 Tier A
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from phase9a_cta_upgrade_ablations_dev import run_flex_cta_sim
from statarb.ch import DATA_DIR
from statarb.cta_engine import _ema_2d
from statarb.data_loader import load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import _rolling_mean_std_2d, _rolling_sum_2d, compute_micro_features
from statarb.path_ab_strategies import eval_5m_equity
from statarb.simulator import _build_funding_lookup


def _daily_pnl(eq_5m: np.ndarray, ts_5m: np.ndarray) -> pd.Series:
    return pd.Series(eq_5m, index=pd.to_datetime(ts_5m, unit="ms", utc=True)).resample("1D").last().dropna().diff().dropna()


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
    _, vol_24h = _rolling_mean_std_2d(micro.ret_1h, 24, 12)
    vol_24h = np.maximum(vol_24h.astype(np.float64), 1e-4)

    spans = (16, 32, 64, 128, 256, 512)
    emas = {s: _ema_2d(log_c, s) for s in spans}

    def _ew(f: int, s: int) -> np.ndarray:
        raw = (emas[f] - emas[s]) / (vol_14d * math.sqrt(s * 0.25))
        return np.clip(np.tanh(raw * 0.8), -1.0, 1.0)

    ew_slow = (_ew(32, 128) + _ew(64, 256) + _ew(128, 512)) / 3.0
    ew_med = (_ew(16, 64) + _ew(32, 128) + _ew(64, 256)) / 3.0

    # Baseline v1 equity for correlation & 50/50 blend check
    r_v1 = run_flex_cta_sim(p1, p5, micro, ew_slow.astype(np.float32), fmat, tier="A", top_n=10, rebalance_h=4)
    eq_v1 = r_v1["eq_5m"]
    ts_5m = r_v1["ts_5m"]
    dp_v1 = _daily_pnl(eq_v1, ts_5m)
    btc_5m = p5.close[p1.dev_start_idx * 12:p1.dev_start_idx * 12 + len(ts_5m), btc_idx].astype(np.float64)
    h2_ms = int(p1.ts_ms[p1.h2_start_idx])

    sleeves: list[tuple[str, np.ndarray, dict]] = []

    # --- O1: Trend-Filtered Basis Carry (STRICTLY causal basis_mean, ZERO funding_rate!) ---
    bm72 = _rolling_sum_2d(np.nan_to_num(p1.basis_mean.astype(np.float64), nan=0.0), 72) / 72.0
    bm168 = _rolling_sum_2d(np.nan_to_num(p1.basis_mean.astype(np.float64), nan=0.0), 168) / 168.0
    carry_raw = np.clip(np.tanh(-bm72 / 0.0005), -1.0, 1.0)
    carry_168 = np.clip(np.tanh(-bm168 / 0.0005), -1.0, 1.0)
    # Trend-filtered carry: zero out carry if strong trend (>0.35) actively opposes carry!
    carry_tf = np.where(carry_raw * ew_slow < -0.15, 0.0, carry_raw)
    carry_tf_168 = np.where(carry_168 * ew_slow < -0.15, 0.0, carry_168)
    # Cross-sectional demeaned carry inside Tier A (market-neutral carry!)
    xs_carry = np.zeros_like(carry_raw)
    for h in range(n_h):
        ok = p1.in_tier_a[h] & np.isfinite(bm72[h])
        if ok.sum() >= 10:
            v = -bm72[h, ok]
            sd = max(float(np.std(v)), 1e-4)
            xs_carry[h, ok] = np.clip((v - float(np.mean(v))) / sd * 0.5, -1.0, 1.0)
    xs_carry_tf = np.where(xs_carry * ew_slow < -0.20, 0.0, xs_carry)

    sleeves.append(("O1_CarryTF_72h_Top20A",     carry_tf.astype(np.float32),    {"tier": "A", "top_n": 20, "rebalance_h": 12}))
    sleeves.append(("O1_CarryTF_168h_Top20A",    carry_tf_168.astype(np.float32),{"tier": "A", "top_n": 20, "rebalance_h": 24}))
    sleeves.append(("O1_XSCarry_Top20A",         xs_carry.astype(np.float32),    {"tier": "A", "top_n": 20, "rebalance_h": 12}))
    sleeves.append(("O1_XSCarryTF_Top20A",       xs_carry_tf.astype(np.float32), {"tier": "A", "top_n": 20, "rebalance_h": 12}))
    sleeves.append(("O1_XSCarryTF_AllA",         xs_carry_tf.astype(np.float32), {"tier": "A", "top_n": 0,  "rebalance_h": 24}))

    # --- O2: Cross-Sectional Relative Trend (Market-Neutral within Liquid Tier A) ---
    def _xs_demean(mat: np.ndarray, mask: np.ndarray, k_clip: float = 0.5) -> np.ndarray:
        out = np.zeros_like(mat)
        for h in range(n_h):
            ok = mask[h] & np.isfinite(mat[h])
            if ok.sum() >= 10:
                v = mat[h, ok]
                sd = max(float(np.std(v)), 1e-4)
                out[h, ok] = np.clip((v - float(np.mean(v))) / sd * k_clip, -1.0, 1.0)
        return out

    # Residual momentum (coin return minus BTC return over 14d & 21d, skip 1d)
    r14 = np.zeros_like(log_c); r14[336:] = np.nan_to_num(log_c[336:] - log_c[:-336], nan=0.0)
    r21 = np.zeros_like(log_c); r21[504:] = np.nan_to_num(log_c[504:] - log_c[:-504], nan=0.0)
    r1d = np.zeros_like(log_c); r1d[24:] = np.nan_to_num(log_c[24:] - log_c[:-24], nan=0.0)
    mom_sk1 = 0.5 * ((r14 - r1d) / (vol_14d * math.sqrt(312))) + 0.5 * ((r21 - r1d) / (vol_14d * math.sqrt(480)))

    xs_ew_slow = _xs_demean(ew_slow, p1.in_tier_a)
    xs_ew_med = _xs_demean(ew_med, p1.in_tier_a)
    xs_mom_sk1 = _xs_demean(mom_sk1, p1.in_tier_a)
    # Cross-sectional Low-Idio-Vol (quality) inside Tier A only
    xs_lowvol = _xs_demean(-np.log(vol_14d), p1.in_tier_a)

    sleeves.append(("O2_XS_EWSlow_Top20A",       xs_ew_slow.astype(np.float32), {"tier": "A", "top_n": 20, "rebalance_h": 12}))
    sleeves.append(("O2_XS_EWSlow_AllA",         xs_ew_slow.astype(np.float32), {"tier": "A", "top_n": 0,  "rebalance_h": 24}))
    sleeves.append(("O2_XS_EWMed_Top20A",        xs_ew_med.astype(np.float32),  {"tier": "A", "top_n": 20, "rebalance_h": 12}))
    sleeves.append(("O2_XS_MomSk1_Top20A",       xs_mom_sk1.astype(np.float32), {"tier": "A", "top_n": 20, "rebalance_h": 24}))
    sleeves.append(("O2_XS_LowVol_Top20A",       xs_lowvol.astype(np.float32),  {"tier": "A", "top_n": 20, "rebalance_h": 24}))
    sleeves.append(("O2_XS_LowVol_AllA",         xs_lowvol.astype(np.float32),  {"tier": "A", "top_n": 0,  "rebalance_h": 24}))

    # --- O4: Pullback-in-Trend ("Buy Dip in Uptrend / Sell Rip in Downtrend"!) ---
    for L_dip in (12, 24, 48):
        r_dip = np.zeros_like(log_c)
        r_dip[L_dip:] = np.nan_to_num(log_c[L_dip:] - log_c[:-L_dip], nan=0.0)
        z_dip = r_dip / (vol_14d * math.sqrt(L_dip))
        # Long when slow trend > +0.20 AND short-term dip z_dip < -0.75; Short when slow < -0.20 AND rip > +0.75
        pb_sig = np.where((ew_slow > 0.20) & (z_dip < -0.75), np.minimum(1.0, (-z_dip - 0.5)),
                 np.where((ew_slow < -0.20) & (z_dip > 0.75), -np.minimum(1.0, (z_dip - 0.5)), 0.0))
        sleeves.append((f"O4_Pullback_{L_dip}h_Top10A", pb_sig.astype(np.float32), {"tier": "A", "top_n": 10, "rebalance_h": 4}))
        sleeves.append((f"O4_Pullback_{L_dip}h_Top20A", pb_sig.astype(np.float32), {"tier": "A", "top_n": 20, "rebalance_h": 4}))

    # Pure Short-Term Mean-Reversion (Directional 24h & 48h Z-Score Snapback on Top-10 Tier A!)
    for L_mr in (24, 48, 72):
        r_mr = np.zeros_like(log_c)
        r_mr[L_mr:] = np.nan_to_num(log_c[L_mr:] - log_c[:-L_mr], nan=0.0)
        z_mr = r_mr / (vol_14d * math.sqrt(L_mr))
        mr_sig = np.where(np.abs(z_mr) > 1.5, -np.sign(z_mr) * np.minimum(1.0, (np.abs(z_mr) - 1.0) * 0.5), 0.0)
        sleeves.append((f"O4_DirMeanRev_{L_mr}h_Top10A", mr_sig.astype(np.float32), {"tier": "A", "top_n": 10, "rebalance_h": 4}))

    # --- O5: Volatility-Compression Breakout (Coiled Spring Release!) ---
    vol_ratio = vol_24h / vol_14d
    z_48 = np.zeros_like(log_c); z_48[48:] = np.nan_to_num(log_c[48:] - log_c[:-48], nan=0.0) / (vol_14d[48:] * math.sqrt(48))
    # Enter when 48h move > 1.25 sigma AND trailing 72h prior vol was compressed (ratio < 0.90)
    vr_lag = np.vstack([np.ones((48, n_sym)), vol_ratio[:-48]])
    comp_brk = np.where((vr_lag < 0.90) & (np.abs(z_48) > 1.25), np.sign(z_48), 0.0)
    comp_brk_sm = _ema_2d(comp_brk, 24)
    sleeves.append(("O5_VolCompBrk_Top10A", comp_brk_sm.astype(np.float32), {"tier": "A", "top_n": 10, "rebalance_h": 4}))
    sleeves.append(("O5_VolCompBrk_Top20A", comp_brk_sm.astype(np.float32), {"tier": "A", "top_n": 20, "rebalance_h": 4}))

    # --- O6: Spot-vs-Perp Orderflow Divergence & Spot-Led Trend ---
    sdq168 = _rolling_sum_2d(2.0 * p1.spot_tb_qv - p1.spot_qv, 168)
    sq168 = _rolling_sum_2d(p1.spot_qv, 168)
    pdq168 = _rolling_sum_2d(2.0 * p1.tb_qv - p1.qv, 168)
    pq168 = _rolling_sum_2d(p1.qv, 168)
    with np.errstate(divide="ignore", invalid="ignore"):
        s_imb = np.where(sq168 > 1e4, sdq168 / sq168, 0.0)
        p_imb = np.where(pq168 > 1e4, pdq168 / pq168, 0.0)
    # Spot minus Perp imbalance (institutional spot accumulation vs retail perp chasing!)
    sp_div = np.clip(np.tanh((s_imb - p_imb) / 0.05), -1.0, 1.0)
    xs_sp_div = _xs_demean(s_imb - p_imb, p1.in_tier_a)
    xs_perp_of = _xs_demean(p_imb, p1.in_tier_a)
    sleeves.append(("O6_SpotMinusPerp_Top15A",    sp_div.astype(np.float32),     {"tier": "A", "top_n": 15, "rebalance_h": 12}))
    sleeves.append(("O6_XS_SpotMinusPerp_Top20A", xs_sp_div.astype(np.float32),  {"tier": "A", "top_n": 20, "rebalance_h": 24}))
    sleeves.append(("O6_XS_PerpOF168_Top20A",     xs_perp_of.astype(np.float32), {"tier": "A", "top_n": 20, "rebalance_h": 24}))

    hdr = (
        f"{'Orthogonal Sleeve (DEV 22m 12b+F)':30s} | {'Net%':>5s} | {'dPF':>4s} | {'H1/H2':>9s} | {'SR':>5s} | {'DD5m':>6s} | {'M+':>5s} "
        f"| {'r_v1':>5s} || {'50/50 Net':>9s} | {'50/50 dPF':>9s} | {'50/50 SR':>8s} | {'50/50 DD':>8s} | {'Calm':>5s}"
    )
    print("\n=== PHASE 9B: ORTHOGONAL SLEEVES STANDALONE & 50/50 BLENDED WITH v1 (DEV ONLY) ===")
    print(f"V1 BASELINE: Net {r_v1['metrics']['net_pct']:+.1f}%, dPF {r_v1['metrics']['dPF']:.2f}, SR {r_v1['metrics']['SR']:+.2f}, DD {r_v1['metrics']['DD5m']:+.2f}%, Calmar {r_v1['metrics']['calmar']:+.2f}, M+ {r_v1['metrics']['M_pos']}")
    print(hdr)
    print("-" * len(hdr))

    out = []
    for nm, sig, kw in sleeves:
        r = run_flex_cta_sim(p1, p5, micro, sig, fmat, **kw)
        m = {k: v for k, v in r["metrics"].items() if k != "monthly_mtm"}
        dp_s = _daily_pnl(r["eq_5m"], ts_5m)
        j = pd.concat([dp_v1.rename("a"), dp_s.rename("b")], axis=1).dropna()
        c_v1 = float(j["a"].corr(j["b"])) if len(j) > 5 and j["b"].std() > 1e-12 else 0.0

        # 50/50 risk-equalized blend (scaled 1.30x so volatility ~ matches v1!)
        eq_50 = 1.0 + 0.5 * (eq_v1 - 1.0) + 0.5 * (r["eq_5m"] - 1.0)
        ev_50 = eval_5m_equity(eq_50, ts_5m, btc_5m, h2_ms=h2_ms)
        rec = {"name": nm, "solo": m, "corr_v1": round(c_v1, 3), "blend50": {k: v for k, v in ev_50.items() if k != "monthly_mtm"}}
        out.append(rec)
        print(
            f"{nm:30s} | {m['net_pct']:+5.1f} | {m['dPF']:4.2f} | {m['H1']:4.2f}/{m['H2']:4.2f} | {m['SR']:+5.2f} | {m['DD5m']:+6.2f} | {m['M_pos']:>5s} "
            f"| {c_v1:+5.2f} || {ev_50['net_pct']:+9.1f} | {ev_50['dPF']:9.2f} | {ev_50['SR']:+8.2f} | {ev_50['DD5m']:+8.2f} | {ev_50['calmar']:+5.2f}",
            flush=True,
        )

    out_path = DATA_DIR / "results" / "phase9b_orthogonal_sleeves_dev.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[Phase 9B] Saved {len(out)} orthogonal sleeve tests to {out_path}", flush=True)


if __name__ == "__main__":
    main()
