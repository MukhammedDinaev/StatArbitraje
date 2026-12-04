"""Phase 5B: Clean Equal-Weight Multi-Factor Cross-Sectional Stat-Arb Architecture & Plateau Audit
strictly on DEV ONLY (2024-09-01 .. 2026-07-01 UTC).

Design Principles (Anti-Overfit):
  - ZERO optimized factor weights: ONLY canonical 1/N equal-weight cross-sectional rank-z blends
    of our 3-4 orthogonal textbook institutional pillars from Phase 5A:
      Pillar 1 (Orderflow):  perp_imb_168h (and smoothed 72h+168h / 336h check)
      Pillar 2 (Quality/LV): low_idio_vol_14d (and low_vol_14d check)
      Pillar 3 (Momentum):   mom_ir_30d_sk1d (and mom_res_30d_sk1d / 21d check)
      Pillar 4 (Carry):      basis_carry_long_backw_72h (optional funding-hedge pillar)
  - Every run audited at 24 bps + EXACT historical funding (plus 40 bps stress check!).
  - Tests wide flat plateaus across Tier A/B, K_side, rebalance_h, buffer_mult, weight_mode,
    beta_neutral, vol-targeting, and causal short-squeeze basis shield.
  - Both 2022-05..2024-07 (HIST-LOCKBOX) and 2026-07..2026-12 (FWD-OOS) remain 100% UNTOUCHED.
"""
from __future__ import annotations

import json
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from statarb.ch import DATA_DIR
from statarb.data_loader import load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features, _rolling_sum_2d
from statarb.simulator import _build_funding_lookup
from statarb.xs_engine import (
    XSPortfolioConfig,
    _cs_rank_z,
    compute_causal_btc_betas_1h,
    compute_xs_factor_library,
    run_xs_portfolio_sim,
)


def blend_rank_z(mats: list[np.ndarray], mask: np.ndarray) -> np.ndarray:
    """Strictly causal equal-weight (1/N) cross-sectional rank-normalized blend at each hour `h`."""
    z_list = [_cs_rank_z(m, mask) for m in mats]
    stack = np.stack(z_list, axis=0)  # [K, T, N]
    with np.errstate(invalid="ignore"):
        # Require ALL pillars finite (or mean over finite with >=2)
        cnt = np.isfinite(stack).sum(axis=0)
        s = np.nansum(stack, axis=0)
        out = np.where(cnt == len(mats), s / len(mats), np.nan)
    return out.astype(np.float32)


def main():
    out_dir = DATA_DIR / "results"
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)
    betas = compute_causal_btc_betas_1h(p1, micro, 504)
    facs = compute_xs_factor_library(p1, micro, betas)

    # Also add 14d (336h) perp_imb cleanly for horizon smoothness check
    perp_delta = (2.0 * p1.tb_qv.astype(np.float64) - p1.qv.astype(np.float64)).astype(np.float32)
    pd336 = _rolling_sum_2d(perp_delta, 336)
    pq336 = _rolling_sum_2d(p1.qv, 336)
    with np.errstate(divide="ignore", invalid="ignore"):
        facs["perp_imb_336h"] = np.where(pq336 > 1e3, pd336 / pq336, np.nan).astype(np.float32)
    facs["perp_minus_spot_168h"] = (-facs["spot_minus_perp_168h"]).astype(np.float32)

    # --- 1. Daily PnL Correlation Matrix of the 4 Textbook Pillars on DEV ---
    base_cfg = XSPortfolioConfig(
        tier="B", k_side=10, buffer_mult=1.75, rebalance_h=24,
        weight_mode="inv_vol", beta_neutral=True, target_gross_leverage=1.0,
        min_trade_delta=0.015, fee_side_bps=6.0, use_exact_funding=True,
    )
    pillar_keys = [
        ("OF_168h", "perp_imb_168h"),
        ("OF_336h", "perp_imb_336h"),
        ("LV_14d",  "low_idio_vol_14d"),
        ("MO_30d",  "mom_ir_30d_sk1d"),
        ("BC_72h",  "basis_carry_long_backw_72h"),
        ("PMS_168", "perp_minus_spot_168h"),
    ]
    daily_series = {}
    for short_k, fk in pillar_keys:
        res = run_xs_portfolio_sim(p1, p5, micro, facs[fk], base_cfg, betas_btc=betas, funding_mat=fmat)
        s = pd.Series(res["eq_5m"], index=pd.to_datetime(res["ts_5m"], unit="ms", utc=True)).resample("1D").last().diff().dropna()
        daily_series[short_k] = s
    corr_df = pd.DataFrame(daily_series).corr().round(3)
    print("\n=== 1. DAILY PnL CORRELATION MATRIX OF TEXTBOOK PILLARS (DEV 22m, 24bps + EXACT FUNDING) ===")
    print(corr_df.to_string(), flush=True)

    hdr = (
        f"{'Experiment (DEV 22m, EXACT_F)':36s} | {'Net%':>6s} | {'Gr%':>6s} | {'Fee%':>5s} | {'Fnd%':>6s} "
        f"| {'T/d':>4s} | {'dPF':>4s} | {'wo2':>4s} | {'H1':>4s} | {'H2':>4s} | {'SR':>5s} | {'sH1':>5s} | {'sH2':>5s} "
        f"| {'DD5m%':>6s} | {'M+':>5s} | {'BTCr':>6s} | {'lPF':>4s}"
    )
    all_res = []

    def run_exp(name: str, alpha_mat: np.ndarray, cfg: XSPortfolioConfig):
        res = run_xs_portfolio_sim(p1, p5, micro, alpha_mat, cfg, betas_btc=betas, funding_mat=fmat)
        m = res["metrics"]
        d = res["pnl_decomp"]
        rec = {
            "name": name, "config": asdict(cfg), **d,
            "n_legs": m["n"], "leg_pf": m["pf"], "leg_wr": m["wr_pct"],
            "daily_pf": m["daily_pf"], "daily_pf_wo2": m["daily_pf_wo2"],
            "daily_pf_h1": m["daily_pf_h1"], "daily_pf_h2": m["daily_pf_h2"],
            "sharpe_nw": m["sharpe_nw"], "sharpe_nw_h1": m["sharpe_nw_h1"], "sharpe_nw_h2": m["sharpe_nw_h2"],
            "max_dd_5m_pct": m["max_dd_5m_pct"], "calmar": m["calmar"],
            "mtm_months_pos": m["mtm_months_pos"], "mtm_months_total": m["mtm_months_total"],
            "btc_corr": m["btc_corr"],
        }
        all_res.append(rec)
        print(
            f"{name:36s} | {d['net_pct']:+6.1f} | {d['gross_pct']:+6.1f} | {d['fee_pct']:+5.1f} | {d['funding_pct']:+6.1f} "
            f"| {d['avg_daily_turnover']:4.2f} | {m['daily_pf']:4.2f} | {m['daily_pf_wo2']:4.2f} | {m['daily_pf_h1']:4.2f} | {m['daily_pf_h2']:4.2f} "
            f"| {m['sharpe_nw']:+5.2f} | {m['sharpe_nw_h1']:+5.2f} | {m['sharpe_nw_h2']:+5.2f} "
            f"| {m['max_dd_5m_pct']:+6.2f} | {m['mtm_months_pos']:2d}/{m['mtm_months_total']:2d} | {m['btc_corr']:+6.3f} | {m['pf']:4.2f}",
            flush=True,
        )
        return res

    # Precompute strictly causal 1/N equal-weight cross-sectional rank-z blends on Tier B & Tier A
    mask_b = p1.in_tier_b.copy()
    mask_b[:, p1.sym_to_idx["BTCUSDT"]] = False
    mask_a = p1.in_tier_a.copy()
    mask_a[:, p1.sym_to_idx["BTCUSDT"]] = False

    blends_b = {
        "B_1P_OF168":             facs["perp_imb_168h"],
        "B_1P_OF336":             facs["perp_imb_336h"],
        "B_2P_OF168_LV14":        blend_rank_z([facs["perp_imb_168h"], facs["low_idio_vol_14d"]], mask_b),
        "B_2P_OF168_MO30":        blend_rank_z([facs["perp_imb_168h"], facs["mom_ir_30d_sk1d"]], mask_b),
        "B_2P_LV14_MO30":         blend_rank_z([facs["low_idio_vol_14d"], facs["mom_ir_30d_sk1d"]], mask_b),
        "B_2P_LV14_BC72":         blend_rank_z([facs["low_idio_vol_14d"], facs["basis_carry_long_backw_72h"]], mask_b),
        "B_3P_OF168_LV14_MO30":   blend_rank_z([facs["perp_imb_168h"], facs["low_idio_vol_14d"], facs["mom_ir_30d_sk1d"]], mask_b),
        "B_3P_OF168_LV14_MOr30":  blend_rank_z([facs["perp_imb_168h"], facs["low_idio_vol_14d"], facs["mom_res_30d_sk1d"]], mask_b),
        "B_3P_OF336_LV14_MO30":   blend_rank_z([facs["perp_imb_336h"], facs["low_idio_vol_14d"], facs["mom_ir_30d_sk1d"]], mask_b),
        "B_3P_OF168_LV14_BC72":   blend_rank_z([facs["perp_imb_168h"], facs["low_idio_vol_14d"], facs["basis_carry_long_backw_72h"]], mask_b),
        "B_4P_OF168_LV14_MO30_BC72": blend_rank_z([facs["perp_imb_168h"], facs["low_idio_vol_14d"], facs["mom_ir_30d_sk1d"], facs["basis_carry_long_backw_72h"]], mask_b),
        "B_4P_OF336_LV14_MO30_BC72": blend_rank_z([facs["perp_imb_336h"], facs["low_idio_vol_14d"], facs["mom_ir_30d_sk1d"], facs["basis_carry_long_backw_72h"]], mask_b),
    }

    print("\n=== 2. EQUAL-WEIGHT (1/N) MULTI-FACTOR BLENDS ON TIER B (K=10, buf=1.75, 24h, gross=1.0, 24bps+EXACT_F) ===")
    print(hdr); print("-" * len(hdr))
    for nm, am in blends_b.items():
        run_exp(nm, am, base_cfg)

    print("\n=== 3. SAME EQUAL-WEIGHT BLENDS ON TIER A ($25M+, K=8, buf=1.75, 24h, gross=1.0, 24bps+EXACT_F) ===")
    print(hdr); print("-" * len(hdr))
    cfg_a = replace(base_cfg, tier="A", k_side=8)
    blends_a = {
        "A_2P_OF168_LV14":           blend_rank_z([facs["perp_imb_168h"], facs["low_idio_vol_14d"]], mask_a),
        "A_3P_OF168_LV14_MO30":      blend_rank_z([facs["perp_imb_168h"], facs["low_idio_vol_14d"], facs["mom_ir_30d_sk1d"]], mask_a),
        "A_3P_OF168_LV14_BC72":      blend_rank_z([facs["perp_imb_168h"], facs["low_idio_vol_14d"], facs["basis_carry_long_backw_72h"]], mask_a),
        "A_4P_OF168_LV14_MO30_BC72": blend_rank_z([facs["perp_imb_168h"], facs["low_idio_vol_14d"], facs["mom_ir_30d_sk1d"], facs["basis_carry_long_backw_72h"]], mask_a),
    }
    for nm, am in blends_a.items():
        run_exp(nm, am, cfg_a)

    # --- 4. Parameter Plateau & Execution Mechanics on 3P & 4P (STRICTLY DEV ONLY) ---
    print("\n=== 4. PLATEAU & EXECUTION MECHANICS ON B_3P_OF168_LV14_MO30 & B_4P_OF168_LV14_MO30_BC72 ===")
    print(hdr); print("-" * len(hdr))
    a3 = blends_b["B_3P_OF168_LV14_MO30"]
    a4 = blends_b["B_4P_OF168_LV14_MO30_BC72"]
    plateau_runs = [
        ("P_3P_K06",            a3, replace(base_cfg, k_side=6)),
        ("P_3P_K10",            a3, replace(base_cfg, k_side=10)),
        ("P_3P_K15",            a3, replace(base_cfg, k_side=15)),
        ("P_3P_K20",            a3, replace(base_cfg, k_side=20)),
        ("P_3P_reb12h",         a3, replace(base_cfg, rebalance_h=12)),
        ("P_3P_reb48h",         a3, replace(base_cfg, rebalance_h=48)),
        ("P_3P_reb72h",         a3, replace(base_cfg, rebalance_h=72)),
        ("P_3P_buf1.25",        a3, replace(base_cfg, buffer_mult=1.25)),
        ("P_3P_buf2.00",        a3, replace(base_cfg, buffer_mult=2.00)),
        ("P_3P_equalW",         a3, replace(base_cfg, weight_mode="equal")),
        ("P_3P_dollarNeut",     a3, replace(base_cfg, beta_neutral=False)),
        ("P_3P_shortShield30",  a3, replace(base_cfg, max_short_adverse_basis_bps=30.0)),
        ("P_3P_40bps_STRESS",   a3, replace(base_cfg, fee_side_bps=10.0)),
        ("P_3P_lag5m_STRESS",   a3, replace(base_cfg, entry_lag_5m=1)),
        ("P_4P_K08",            a4, replace(base_cfg, k_side=8)),
        ("P_4P_K12",            a4, replace(base_cfg, k_side=12)),
        ("P_4P_K15",            a4, replace(base_cfg, k_side=15)),
        ("P_4P_reb48h",         a4, replace(base_cfg, rebalance_h=48)),
        ("P_4P_equalW",         a4, replace(base_cfg, weight_mode="equal")),
        ("P_4P_shortShield30",  a4, replace(base_cfg, max_short_adverse_basis_bps=30.0)),
        ("P_4P_40bps_STRESS",   a4, replace(base_cfg, fee_side_bps=10.0)),
        ("P_4P_lag5m_STRESS",   a4, replace(base_cfg, entry_lag_5m=1)),
    ]
    for nm, am, cf in plateau_runs:
        run_exp(nm, am, cf)

    (out_dir / "phase5b_multifactor_xs.json").write_text(json.dumps({"corr": corr_df.to_dict(), "runs": all_res}, indent=2))
    print(f"\n[Phase 5B] Saved {len(all_res)} runs -> {out_dir / 'phase5b_multifactor_xs.json'}", flush=True)


if __name__ == "__main__":
    main()
