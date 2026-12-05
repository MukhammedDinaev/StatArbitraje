"""Phase 11 (Spec 13): Orthogonal Alpha Sleeves Research — STRICTLY ON DEV (2024-09 .. 2026-07).

ZERO peeking at HIST or FWD! Tests <= 12 pre-registered configurations across:
  - Family A: Delta-Neutral Spot-Perp Cash-and-Carry (Long Spot + Short Perp, 1.0x unlevered Portfolio Margin)
  - Family B: Slow Pure-Perp Cross-Sectional Funding Carry (Long Low-Basis / Short High-Basis, 12 bps RT)

Evaluates standalone metrics AND portfolio combination with frozen `CTA_V2_CORE (L1)`.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from statarb.carry_engine import CarryConfig, compute_causal_implied_carry_ann, run_spot_perp_carry_1h_sim
from statarb.ch import DATA_DIR
from statarb.cta_engine import CTAConfig, run_cta_5m_sim
from statarb.cta_v2 import run_frozen_cta_v2_core
from statarb.data_loader import load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.simulator import _build_funding_lookup
from statarb.validation import newey_west_sharpe, profit_factor


def _daily_comp(eq: np.ndarray, ts_ms: np.ndarray) -> pd.Series:
    s = pd.Series(eq, index=pd.to_datetime(ts_ms, unit="ms", utc=True)).resample("1D").last().dropna()
    prev = s.shift(1).fillna(1.0)
    return s / prev - 1.0


def _combo_eval(d_cta: pd.Series, d_slv: pd.Series, w_cta: float, w_slv: float) -> dict[str, float]:
    j = pd.concat([d_cta.rename("c"), d_slv.rename("s")], axis=1).dropna()
    corr = float(j["c"].corr(j["s"]))
    p = (w_cta * j["c"] + w_slv * j["s"]).to_numpy(dtype=np.float64)
    eq = np.cumprod(1.0 + p)
    rm = np.maximum.accumulate(eq)
    dd = float(np.min(eq / rm - 1.0) * 100.0)
    cagr = float((eq[-1] ** (365.0 / len(p)) - 1.0) * 100.0)
    return {
        "corr_cta": round(corr, 3),
        "net_pct": round(float((eq[-1] - 1.0) * 100.0), 1),
        "cagr_pct": round(cagr, 1),
        "SR_NW": round(newey_west_sharpe(p), 2),
        "dPF": round(profit_factor(p), 3),
        "daily_DD": round(dd, 2),
        "calmar": round(cagr / max(abs(dd), 0.1), 2),
    }


def _xs_carry_signal(panel_1h, ema_h: int = 168, tier: str = "A") -> np.ndarray:
    """Strictly causal slow cross-sectional basis carry signal in [-1, +1] (short high basis, long low basis)."""
    c_ann = compute_causal_implied_carry_ann(panel_1h, ema_h)
    mask = panel_1h.in_tier_a if tier == "A" else panel_1h.in_tier_b
    n_h, n_sym = c_ann.shape
    sig = np.full((n_h, n_sym), np.nan, dtype=np.float32)
    for h in range(n_h):
        elig = np.flatnonzero(mask[h] & np.isfinite(c_ann[h]))
        if len(elig) < 10:
            continue
        vals = c_ann[h, elig]
        # Rank in [-1, +1], negated so SHORT highest positive funding (collect funding) and LONG lowest/negative
        rk = pd.Series(vals).rank(pct=True).to_numpy(dtype=np.float64)
        sig[h, elig] = -(2.0 * rk - 1.0)
    return sig


def main() -> None:
    print("[Phase 11] Loading DEV panels ONLY (LOCKBOX & HIST sealed)...", flush=True)
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)

    # Baseline frozen CTA_V2_CORE (L1, compounded, 12 bps) on DEV
    r_cta = run_frozen_cta_v2_core(p1, p5, micro, fmat, fee_side_bps=6.0, compounded=True)
    d_cta = _daily_comp(r_cta["eq_5m"], r_cta["ts_5m"])
    cta_sr = newey_west_sharpe(d_cta.to_numpy())
    print(f"Baseline CTA_V2_CORE (L1 Comp, DEV 22m): Net {(r_cta['eq_5m'][-1]-1)*100:+.1f}%, SR_NW {cta_sr:+.2f}\n", flush=True)

    # Family A: 8 pre-registered Spot-Perp Cash-and-Carry configs
    fam_a_specs = [
        ("A1_TierA_168h_12_4_32b",   CarryConfig(tier="A", ema_hours=168, entry_ann=0.12, exit_ann=0.04, fee_side_bps=16.0)),
        ("A2_TierA_168h_18_6_32b",   CarryConfig(tier="A", ema_hours=168, entry_ann=0.18, exit_ann=0.06, fee_side_bps=16.0)),
        ("A3_TierA_336h_12_4_32b",   CarryConfig(tier="A", ema_hours=336, entry_ann=0.12, exit_ann=0.04, fee_side_bps=16.0)),
        ("A4_TierB_168h_15_5_32b",   CarryConfig(tier="B", ema_hours=168, entry_ann=0.15, exit_ann=0.05, max_coins=15, max_coin_weight=0.15, fee_side_bps=16.0)),
        ("A5_TierB_336h_15_5_32b",   CarryConfig(tier="B", ema_hours=336, entry_ann=0.15, exit_ann=0.05, max_coins=15, max_coin_weight=0.15, fee_side_bps=16.0)),
        ("A6_TierA_168h_12_4_16bVIP",CarryConfig(tier="A", ema_hours=168, entry_ann=0.12, exit_ann=0.04, fee_side_bps=8.0)),
        ("A7_TierB_168h_15_5_16bVIP",CarryConfig(tier="B", ema_hours=168, entry_ann=0.15, exit_ann=0.05, max_coins=15, max_coin_weight=0.15, fee_side_bps=8.0)),
        ("A8_TierB_168h_15_5_40bLag",CarryConfig(tier="B", ema_hours=168, entry_ann=0.15, exit_ann=0.05, max_coins=15, max_coin_weight=0.15, fee_side_bps=20.0, entry_lag_h=1)),
    ]

    hdr = f"{'Config':28s} | {'Net%':>6s} | {'Ann%':>5s} | {'Bas%':>5s} | {'Fnd%':>5s} | {'Fee%':>5s} | {'SR':>5s} | {'H1/H2':>11s} | {'DD%':>6s} | {'M+':>5s} | {'Grs':>4s} | {'CorrC':>6s} | {'Combo(70/30) SR/DD':>18s}"
    print("=== FAMILY A: DELTA-NEUTRAL SPOT-PERP CASH-AND-CARRY (DEV 22m, 1.0x UNLEVERED) ===")
    print(hdr)
    print("-" * len(hdr))
    out = {"family_a": {}, "family_b": {}}
    for name, cfg in fam_a_specs:
        res = run_spot_perp_carry_1h_sim(p1, fmat, cfg)
        m = res["metrics"]
        # Portfolio margin overlay: 100% CTA (uses ~30% margin) + 100% Carry (uses spot collateral) OR 70/30 unlevered blend
        cmb_blend = _combo_eval(d_cta, res["daily_ret"], 0.60, 0.40)
        cmb_overlay = _combo_eval(d_cta, res["daily_ret"], 0.80, 0.80)
        out["family_a"][name] = {"standalone": m, "blend_60_40": cmb_blend, "overlay_80_80": cmb_overlay}
        print(
            f"{name:28s} | {m['net_pct']:+6.1f} | {m['ann_pct']:+5.1f} | {m['basis_pnl_pct']:+5.1f} | {m['fund_pnl_pct']:+5.1f} | {m['fee_pct']:+5.1f} "
            f"| {m['SR_NW']:+5.2f} | {m['sH1']:+5.2f}/{m['sH2']:+5.2f} | {m['DD1h']:+6.2f} | {m['M_pos']:>5s} | {m['avg_gross']:4.2f} "
            f"| {cmb_blend['corr_cta']:+6.3f} | SR {cmb_blend['SR_NW']:+.2f} DD {cmb_blend['daily_DD']:+6.2f}%",
            flush=True,
        )

    # Family B: 4 pre-registered Slow Pure-Perp XS Carry configs (12 bps RT taker, 5m MTM)
    print("\n=== FAMILY B: SLOW PURE-PERP XS FUNDING CARRY (DEV 22m, 12 bps RT TAKER, 5m MTM) ===")
    fam_b_specs = [
        ("B1_TierA_Top20_168h_rebal24h", "A", 20, 168, 24),
        ("B2_TierA_Top20_336h_rebal72h", "A", 20, 336, 72),
        ("B3_TierB_Top30_168h_rebal72h", "B", 30, 168, 72),
        ("B4_TierB_Top30_336h_rebal168h","B", 30, 336, 168),
    ]
    for name, tier, top_n, ema_h, reb_h in fam_b_specs:
        sig_b = _xs_carry_signal(p1, ema_h=ema_h, tier=tier)
        cfg_b = CTAConfig(
            tier=tier, top_n=top_n, include_btc=True, rebalance_h=reb_h, short_scale=1.0,
            target_vol_ann=0.15, max_gross_leverage=1.50, max_coin_weight=0.20,
            vol_window_h=336, min_trade_delta=0.02, fee_side_bps=6.0, compounded=True,
        )
        res_b = run_cta_5m_sim(p1, p5, micro, sig_b, fmat, cfg_b)
        mb = res_b["metrics"]
        d_b = _daily_comp(res_b["eq_5m"], res_b["ts_5m"])
        cmb = _combo_eval(d_cta, d_b, 0.70, 0.30)
        out["family_b"][name] = {"standalone": mb, "blend_70_30": cmb}
        print(
            f"{name:30s} | Net {mb['net_pct']:+6.1f}% | Gr {mb['gross_pct']:+5.1f}% | Fnd {mb['fund_pct']:+5.1f}% | Fee {mb['fee_pct']:+5.1f}% "
            f"| SR {mb['SR']:+5.2f} ({mb['sH1']:+.2f}/{mb['sH2']:+.2f}) | DD5m {mb['DD5m']:+6.2f}% | M+ {mb['M_pos']:>5s} "
            f"| CorrCTA {cmb['corr_cta']:+.3f} | Combo70/30 SR {cmb['SR_NW']:+.2f} DD {cmb['daily_DD']:+.2f}%",
            flush=True,
        )

    out_path = DATA_DIR / "results" / "phase11_orthogonal_sleeves_dev.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[Phase 11] Saved DEV results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
