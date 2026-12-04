"""Frozen Multi-Factor Cross-Sectional Market-Neutral Stat-Arb Strategy: `XS-3P-MS`.

Single source of truth for alpha construction and frozen portfolio configuration, shared identically
by DEV validation, 5m event-driven replay, virgin Historical Blind Lockbox (2022-05..2024-07),
and Forward OOS (2026-07..2026-12).

Zero `funding_rate` dependency in signal; zero `futures_metrics` dependency in signal;
100% causal from `binance.futures_klines` (plus `binance.spot_klines` for active-spot universe gate).
"""
from __future__ import annotations

import math
import numpy as np

from statarb.data_loader import Panel1H
from statarb.microstructure import MicroFeatures1H, _rolling_mean_std_2d, _rolling_sum_2d
from statarb.xs_engine import XSPortfolioConfig, _cs_rank_z, compute_causal_btc_betas_1h


def frozen_xs_3p_ms_config(tier: str = "B") -> XSPortfolioConfig:
    """Canonical frozen configuration of `XS-3P-MS` locked BEFORE blind OOS exams."""
    return XSPortfolioConfig(
        tier=tier,
        k_side=10 if tier.upper() == "B" else 8,
        buffer_mult=1.75,
        rebalance_h=24,
        weight_mode="inv_vol",
        beta_neutral=True,
        max_beta_ratio=1.45,
        target_gross_leverage=0.85,
        vol_target_annual=0.0,
        max_gross_leverage=1.50,
        max_coin_weight=0.25,
        min_trade_delta=0.015,
        vol_window_h=168,
        beta_window_h=504,
        exclude_btc_as_leg=True,
        max_short_adverse_basis_bps=0.0,
        max_long_adverse_basis_bps=0.0,
        fee_side_bps=6.0,
        delist_penalty_bps=50.0,
        entry_lag_5m=0,
        use_exact_funding=True,
    )


def _blend_equal_rank_z(mats: list[np.ndarray], mask: np.ndarray) -> np.ndarray:
    zs = [_cs_rank_z(m, mask) for m in mats]
    st = np.stack(zs, axis=0)
    with np.errstate(invalid="ignore"):
        cnt = np.isfinite(st).sum(axis=0)
        out = np.where(cnt == len(mats), np.nansum(st, axis=0) / len(mats), np.nan)
    return out.astype(np.float32)


def compute_xs_3p_ms_alpha(
    panel_1h: Panel1H,
    micro: MicroFeatures1H,
    *,
    tier: str = "B",
    betas_btc: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal 3-pillar multi-scale equal-weight (`1/3 + 1/3 + 1/3`) alpha matrix.

    Pillars (each averaged across two canonical neighboring horizons to eliminate single-window luck):
      1. Orderflow (`OF`):           avg rank-z of 7d (168h) & 14d (336h) perp taker imbalance
      2. Low-Idio-Vol Quality (`LV`): avg rank-z of 14d & 21d negative log BTC-residual volatility
      3. Residual Momentum (`MO`):   avg rank-z of 21d & 30d skip-1d BTC-residual Information Ratio

    Returns:
      (alpha_1h [T_1h, N_sym], betas_btc [T_1h, N_sym])
    """
    n_h, n_sym = panel_1h.close.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    if betas_btc is None:
        betas_btc = compute_causal_btc_betas_1h(panel_1h, micro, 504)

    mask = (panel_1h.in_tier_a if tier.upper() == "A" else panel_1h.in_tier_b).copy()
    mask[:, btc_idx] = False

    r1 = micro.ret_1h.astype(np.float64)
    bb_lag = np.vstack([np.ones((1, n_sym)), betas_btc[:-1].astype(np.float64)])
    resid_1h = r1 - bb_lag * np.nan_to_num(r1[:, btc_idx], nan=0.0)[:, None]
    cs_res = np.vstack([np.zeros((1, n_sym)), np.cumsum(np.nan_to_num(resid_1h, nan=0.0), axis=0)])

    # Pillar 1: Perpetual Taker Orderflow Imbalance (7d & 14d)
    perp_delta = (2.0 * panel_1h.tb_qv.astype(np.float64) - panel_1h.qv.astype(np.float64)).astype(np.float32)

    def _of(L: int) -> np.ndarray:
        pdL = _rolling_sum_2d(perp_delta, L)
        pqL = _rolling_sum_2d(panel_1h.qv, L)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(pqL > 1e3, pdL / pqL, np.nan).astype(np.float32)

    p_of = _blend_equal_rank_z([_of(168), _of(336)], mask)

    # Pillar 2: Low Idiosyncratic Volatility (14d & 21d)
    _, rs_14 = _rolling_mean_std_2d(resid_1h.astype(np.float32), 336, 168)
    _, rs_21 = _rolling_mean_std_2d(resid_1h.astype(np.float32), 504, 252)
    lv_14 = (-np.log(np.maximum(rs_14.astype(np.float64), 1e-4))).astype(np.float32)
    lv_21 = (-np.log(np.maximum(rs_21.astype(np.float64), 1e-4))).astype(np.float32)
    p_lv = _blend_equal_rank_z([lv_14, lv_21], mask)

    # Pillar 3: Skip-1d BTC-Residual Momentum Information Ratio (21d & 30d)
    rs_den = np.maximum(rs_14.astype(np.float64), 1e-4)

    def _mo(days: int) -> np.ndarray:
        skip = 24
        L = days * 24 - skip
        out = np.full((n_h, n_sym), np.nan, dtype=np.float64)
        idx = np.arange(L + skip, n_h)
        out[idx] = cs_res[idx + 1 - skip] - cs_res[idx + 1 - skip - L]
        return (out / (rs_den * math.sqrt(L))).astype(np.float32)

    p_mo = _blend_equal_rank_z([_mo(21), _mo(30)], mask)

    alpha = _blend_equal_rank_z([p_of, p_lv, p_mo], mask)
    return alpha, betas_btc
