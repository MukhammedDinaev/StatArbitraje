"""Phase 13 (Spec 14): Sleeve 3 Discovery — STRICTLY ON DEV (2024-09 .. 2026-07).

ZERO peeking at HIST or FWD! Tests 12 pre-registered hypotheses across 4 distinct economic families:
  - Family C: Short-Horizon Extreme Mean-Reversion (24h-72h overextension fade)
  - Family D: Slow Cross-Sectional Short-Term Reversal (24h-72h, market-neutral)
  - Family E: Spot-Led Institutional Flow (`spot_imb - perp_imb`)
  - Family F: Volatility-Squeeze Breakout, XS Skewness, Low-Vol-Regime Momentum

Evaluates standalone DEV metrics AND portfolio impact on top of `PM (1.0x CTA_V2_CORE + 1.0x CARRY_MAJORS_V1)`.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from statarb.carry_engine import frozen_carry_majors_config, run_spot_perp_carry_1h_sim
from statarb.ch import DATA_DIR
from statarb.cta_engine import CTAConfig, _ema_2d, run_cta_5m_sim
from statarb.cta_v2 import run_frozen_cta_v2_core
from statarb.data_loader import Panel1H, load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import MicroFeatures1H, _rolling_mean_std_2d, compute_micro_features
from statarb.simulator import _build_funding_lookup
from statarb.validation import newey_west_sharpe, profit_factor


def _daily_comp(eq: np.ndarray, ts_ms: np.ndarray) -> pd.Series:
    s = pd.Series(eq, index=pd.to_datetime(ts_ms, unit="ms", utc=True)).resample("1D").last().dropna()
    prev = s.shift(1).fillna(1.0)
    return s / prev - 1.0


def _xs_rank(mat: np.ndarray, mask: np.ndarray, *, sign: float = 1.0) -> np.ndarray:
    n_h, n_sym = mat.shape
    out = np.full((n_h, n_sym), np.nan, dtype=np.float32)
    for h in range(n_h):
        elig = np.flatnonzero(mask[h] & np.isfinite(mat[h]))
        if len(elig) < 10:
            continue
        rk = pd.Series(mat[h, elig]).rank(pct=True).to_numpy(dtype=np.float64)
        out[h, elig] = sign * (2.0 * rk - 1.0)
    return out


def _sig_extreme_mr(p1: Panel1H, micro: MicroFeatures1H, win_h: int, z_thr: float = 1.5) -> np.ndarray:
    close = p1.close.astype(np.float64)
    log_c = np.where(close > 0.0, np.log(close), np.nan)
    _, vol_14d = _rolling_mean_std_2d(micro.ret_1h, 336, 72)
    vol_14d = np.maximum(vol_14d.astype(np.float64), 1e-4)
    r_w = np.full_like(log_c, np.nan)
    r_w[win_h:] = log_c[win_h:] - log_c[:-win_h]
    z = r_w / (vol_14d * math.sqrt(win_h))
    # Only fade extremes |z| > z_thr (keeps turnover low!)
    mag = np.maximum(np.abs(z) - z_thr, 0.0)
    sig = -np.sign(z) * np.tanh(mag * 0.8)
    return np.where(np.isfinite(z), sig, np.nan).astype(np.float32)


def _sig_xs_mr(p1: Panel1H, win_h: int, tier: str) -> np.ndarray:
    close = p1.close.astype(np.float64)
    log_c = np.where(close > 0.0, np.log(close), np.nan)
    r_w = np.full_like(log_c, np.nan)
    r_w[win_h:] = log_c[win_h:] - log_c[:-win_h]
    mask = p1.in_tier_a if tier == "A" else p1.in_tier_b
    return _xs_rank(r_w, mask, sign=-1.0)


def _sig_spot_lead(p1: Panel1H, ema_h: int, *, cross_sectional: bool = False, tier: str = "A") -> np.ndarray:
    # Causal spot taker buy share minus perp taker buy share
    s_qv = p1.spot_qv.astype(np.float64)
    s_tb = p1.spot_tb_qv.astype(np.float64)
    p_qv = p1.qv.astype(np.float64)
    p_tb = p1.tb_qv.astype(np.float64)
    s_imb = np.where(s_qv > 1e3, 2.0 * s_tb / np.maximum(s_qv, 1e-9) - 1.0, np.nan)
    p_imb = np.where(p_qv > 1e3, 2.0 * p_tb / np.maximum(p_qv, 1e-9) - 1.0, np.nan)
    diff = _ema_2d(s_imb - p_imb, ema_h)
    if cross_sectional:
        mask = p1.in_tier_a if tier == "A" else p1.in_tier_b
        return _xs_rank(diff, mask, sign=+1.0)
    mu, sd = _rolling_mean_std_2d(diff.astype(np.float32), 720, 168)
    z = (diff - mu.astype(np.float64)) / np.maximum(sd.astype(np.float64), 1e-4)
    return np.clip(np.tanh(z * 0.6), -1.0, 1.0).astype(np.float32)


def _sig_vol_squeeze_brk(p1: Panel1H, micro: MicroFeatures1H) -> np.ndarray:
    close = p1.close.astype(np.float64)
    log_c = np.where(close > 0.0, np.log(close), np.nan)
    _, v24 = _rolling_mean_std_2d(micro.ret_1h, 24, 12)
    _, v336 = _rolling_mean_std_2d(micro.ret_1h, 336, 72)
    ratio = v24.astype(np.float64) / np.maximum(v336.astype(np.float64), 1e-4)
    # 24h breakout direction gated by prior 24h volatility compression
    r24 = np.full_like(log_c, np.nan)
    r24[24:] = log_c[24:] - log_c[:-24]
    z24 = r24 / (np.maximum(v336.astype(np.float64), 1e-4) * math.sqrt(24.0))
    ratio_lag = np.full_like(ratio, np.nan)
    ratio_lag[24:] = ratio[:-24]
    compressed = np.clip((0.90 - ratio_lag) / 0.30, 0.0, 1.0)
    return np.clip(np.tanh(z24 * 0.8) * compressed, -1.0, 1.0).astype(np.float32)


def _sig_xs_skew(p1: Panel1H, micro: MicroFeatures1H, win_h: int = 168) -> np.ndarray:
    df_r = pd.DataFrame(micro.ret_1h.astype(np.float64))
    sk = df_r.rolling(win_h, min_periods=72).skew().to_numpy(dtype=np.float64)
    return _xs_rank(sk, p1.in_tier_a, sign=+1.0)


def _sig_lowvol_mom(p1: Panel1H, micro: MicroFeatures1H) -> np.ndarray:
    close = p1.close.astype(np.float64)
    log_c = np.where(close > 0.0, np.log(close), np.nan)
    _, v48 = _rolling_mean_std_2d(micro.ret_1h, 48, 24)
    _, v336 = _rolling_mean_std_2d(micro.ret_1h, 336, 72)
    quiet = np.where(v48 < v336, 1.0, 0.25)
    r72 = np.full_like(log_c, np.nan)
    r72[72:] = log_c[72:] - log_c[:-72]
    z72 = r72 / (np.maximum(v336.astype(np.float64), 1e-4) * math.sqrt(72.0))
    return np.clip(np.tanh(z72 * 0.7) * quiet, -1.0, 1.0).astype(np.float32)


def main() -> None:
    print("[Phase 13] Loading DEV panels ONLY (HIST & FWD sealed)...", flush=True)
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fmat = _build_funding_lookup(load_funding_rates(), p1.symbols, p1.ts_ms)

    # Current 2-sleeve baseline: PM (1.0x CTA_V2_CORE + 1.0x CARRY_MAJORS_V1)
    r_cta = run_frozen_cta_v2_core(p1, p5, micro, fmat, fee_side_bps=6.0, compounded=True)
    r_car = run_spot_perp_carry_1h_sim(p1, fmat, frozen_carry_majors_config(fee_side_bps=16.0))
    d_cta = _daily_comp(r_cta["eq_5m"], r_cta["ts_5m"])
    d_car = r_car["daily_ret"]
    df_base = pd.concat([d_cta.rename("cta"), d_car.rename("car")], axis=1).dropna()
    d_pm2 = df_base["cta"] + df_base["car"]
    sr_pm2 = newey_west_sharpe(d_pm2.to_numpy())
    eq_pm2 = np.cumprod(1.0 + d_pm2.to_numpy())
    dd_pm2 = float(np.min(eq_pm2 / np.maximum.accumulate(eq_pm2) - 1.0) * 100.0)
    print(f"Baseline 2-Sleeve PM (CTA + Carry, DEV 22m): Net {(eq_pm2[-1]-1)*100:+.1f}%, SR_NW {sr_pm2:+.2f}, daily DD {dd_pm2:+.2f}%\n", flush=True)

    candidates = [
        ("C1_MR_24h_Top15A",        _sig_extreme_mr(p1, micro, 24, 1.5),  "A", 15, 4),
        ("C2_MR_48h_Top15A",        _sig_extreme_mr(p1, micro, 48, 1.5),  "A", 15, 4),
        ("C3_MR_72h_Top20B",        _sig_extreme_mr(p1, micro, 72, 1.5),  "B", 20, 8),
        ("D1_XSMR_24h_Top20A",      _sig_xs_mr(p1, 24, "A"),              "A", 20, 8),
        ("D2_XSMR_48h_Top20A",      _sig_xs_mr(p1, 48, "A"),              "A", 20, 12),
        ("D3_XSMR_72h_Top30B",      _sig_xs_mr(p1, 72, "B"),              "B", 30, 24),
        ("E1_SpotLead_72h_Top15A",  _sig_spot_lead(p1, 72, cross_sectional=False), "A", 15, 8),
        ("E2_SpotLead_168h_Top20A", _sig_spot_lead(p1, 168, cross_sectional=False),"A", 20, 12),
        ("E3_XSSpotLead_72h_Top20A",_sig_spot_lead(p1, 72, cross_sectional=True),  "A", 20, 12),
        ("F1_VolSqueeze_Brk_Top15A",_sig_vol_squeeze_brk(p1, micro),      "A", 15, 4),
        ("F2_XSSkew_168h_Top20A",   _sig_xs_skew(p1, micro, 168),         "A", 20, 24),
        ("F3_LowVol_Mom72h_Top15A", _sig_lowvol_mom(p1, micro),           "A", 15, 8),
    ]

    hdr = f"{'Candidate':26s} | {'Net%':>6s} | {'Gr%':>6s} | {'Fee%':>5s} | {'SR':>5s} | {'H1/H2':>11s} | {'DD5m%':>6s} | {'M+':>5s} | {'CorrC':>6s} | {'PM3(75/25+C) SR/DD':>18s}"
    print(hdr)
    print("-" * len(hdr))
    out = {}
    for name, sig, tier, top_n, reb_h in candidates:
        cfg = CTAConfig(
            tier=tier, top_n=top_n, include_btc=True, rebalance_h=reb_h, short_scale=1.0,
            target_vol_ann=0.15, max_gross_leverage=1.50, max_coin_weight=0.25,
            vol_window_h=336, min_trade_delta=0.02, fee_side_bps=6.0, compounded=True,
        )
        res = run_cta_5m_sim(p1, p5, micro, sig, fmat, cfg)
        m = res["metrics"]
        d_s3 = _daily_comp(res["eq_5m"], res["ts_5m"])
        j = pd.concat([df_base, d_s3.rename("s3")], axis=1).dropna()
        corr_c = float(j["cta"].corr(j["s3"]))
        # 3-sleeve PM: 0.75 CTA + 0.25 Sleeve3 + 1.00 Carry (same ~15% total risk budget!)
        p3 = (0.75 * j["cta"] + 0.25 * j["s3"] + j["car"]).to_numpy()
        sr3 = newey_west_sharpe(p3)
        eq3 = np.cumprod(1.0 + p3)
        dd3 = float(np.min(eq3 / np.maximum.accumulate(eq3) - 1.0) * 100.0)
        out[name] = {
            "standalone": {k: v for k, v in m.items() if k != "monthly_mtm"},
            "corr_cta": round(corr_c, 3),
            "pm3_75_25_plus_carry": {"net_pct": round((eq3[-1]-1)*100, 1), "SR_NW": round(sr3, 2), "daily_DD": round(dd3, 2)},
        }
        print(
            f"{name:26s} | {m['net_pct']:+6.1f} | {m['gross_pct']:+6.1f} | {m['fee_pct']:+5.1f} "
            f"| {m['SR']:+5.2f} | {m['sH1']:+5.2f}/{m['sH2']:+5.2f} | {m['DD5m']:+6.2f} | {m['M_pos']:>5s} "
            f"| {corr_c:+6.3f} | SR {sr3:+.2f} DD {dd3:+6.2f}%",
            flush=True,
        )

    out_path = DATA_DIR / "results" / "phase13_sleeve3_scan_dev.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[Phase 13] Saved DEV scan to {out_path}", flush=True)


if __name__ == "__main__":
    main()
