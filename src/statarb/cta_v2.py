"""Frozen Single-Source-of-Truth Implementation of `CTA-v2` (`CTA_V2_CORE` & `CTA_V2_PLUS`).

Designed on DEV (`2024-09-01 .. 2026-07-01` UTC) in Phases 9A-9E and finalized after the
independent adversarial audit (`specs/10-carbon-audit-report.md`):
  1. Multi-Style Slow CTA Signal (`All3_Slow4`): pure equal `1/3 + 1/3 + 1/3` ensemble of:
       - `EWMAC_Slow4`: vol-normalized log-EMA crossovers `(32/128, 64/256, 128/512, 192/768)`
       - `ContBreakout`: Carver smoothed channel position `(C - mid(H_N,L_N)) / (0.5*(H_N-L_N))`
         over `(168h, 336h, 672h)`
       - `TSMOM_Slow4`: Moskowitz-Ooi-Pedersen vol-scaled returns over `(168h, 336h, 504h, 720h)`
  2. Standard No-Trade Deadband `min_trade_delta = 2.0%` (`L1`, identical to `v1`): avoids the
     over-wide `3.5%` deadband that exceeded average single-coin weights (`~3.0%`) and blocked
     risk-reducing trims during reversals; strictly dominates `DB 3.5%` on both OOS eras.
  3. Optional `CTA_V2_PLUS`: `75% CTA_V2_CORE + 25% S2_DualMom_BTC_Bot12B` defensive blend.

Data dependencies: `binance.futures_klines` + `binance.spot_klines` ONLY
(ZERO `funding_rate` and ZERO `futures_metrics` in live signals).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from statarb.cta_engine import CTAConfig, _ema_2d, run_cta_5m_sim
from statarb.data_loader import Panel1H, Panel5M
from statarb.microstructure import MicroFeatures1H, _rolling_mean_std_2d
from statarb.path_ab_strategies import run_frozen_path_b_sleeve2


def compute_all3_slow4_signal(panel_1h: Panel1H, micro: MicroFeatures1H) -> np.ndarray:
    """Strictly causal `All3_Slow4` multi-style slow CTA forecast in `[-1, +1]`."""
    close = panel_1h.close.astype(np.float64)
    high = panel_1h.high.astype(np.float64)
    low = panel_1h.low.astype(np.float64)
    n_h, n_sym = close.shape
    log_c = np.where(close > 0.0, np.log(close), np.nan)

    # Causal 14d (336h) hourly return volatility
    _, vol_14d = _rolling_mean_std_2d(micro.ret_1h, 336, 72)
    vol_14d = np.maximum(vol_14d.astype(np.float64), 1e-4)

    # Style 1: 4-Horizon Slow EWMAC (32/128, 64/256, 128/512, 192/768)
    spans = (32, 64, 128, 192, 256, 512, 768)
    emas = {s: _ema_2d(log_c, s) for s in spans}

    def _ew(fast: int, slow: int) -> np.ndarray:
        raw = (emas[fast] - emas[slow]) / (vol_14d * math.sqrt(slow * 0.25))
        return np.clip(np.tanh(raw * 0.8), -1.0, 1.0)

    ew_slow4 = (_ew(32, 128) + _ew(64, 256) + _ew(128, 512) + _ew(192, 768)) / 4.0

    # Style 2: Carver Continuous Channel Breakout (168h, 336h, 672h)
    df_hi = pd.DataFrame(high)
    df_lo = pd.DataFrame(low)
    brk_parts = []
    for win_n in (168, 336, 672):
        h_n = df_hi.rolling(win_n, min_periods=win_n // 2).max().to_numpy(dtype=np.float64)
        l_n = df_lo.rolling(win_n, min_periods=win_n // 2).min().to_numpy(dtype=np.float64)
        raw_b = np.clip((close - 0.5 * (h_n + l_n)) / np.maximum(0.5 * (h_n - l_n), 1e-6), -1.0, 1.0)
        brk_parts.append(_ema_2d(raw_b, max(12, win_n // 16)))
    cont_brk = sum(brk_parts) / len(brk_parts)

    # Style 3: Slow 4-Horizon TSMOM (168h, 336h, 504h, 720h)
    ts_parts = []
    for win_l in (168, 336, 504, 720):
        r_l = np.full((n_h, n_sym), np.nan, dtype=np.float64)
        r_l[win_l:] = log_c[win_l:] - log_c[:-win_l]
        z_l = r_l / (vol_14d * math.sqrt(win_l))
        ts_parts.append(np.clip(np.tanh(z_l * 0.75), -1.0, 1.0))
    tsmom_slow4 = sum(ts_parts) / len(ts_parts)

    return ((ew_slow4 + cont_brk + tsmom_slow4) / 3.0).astype(np.float32)


def frozen_cta_v2_config(
    *,
    fee_side_bps: float = 6.0,
    entry_lag_5m: int = 0,
    use_exact_funding: bool = True,
    target_vol_ann: float = 0.15,
    min_trade_delta: float = 0.020,
    compounded: bool = False,
    rebal_phase_h: int = 0,
) -> CTAConfig:
    """Exact frozen configuration for `CTA_V2_CORE` (`L1: All3_Slow4 + DB 2.0%`)."""
    return CTAConfig(
        tier="A",
        top_n=10,
        include_btc=True,
        rebalance_h=4,
        short_scale=1.0,
        target_vol_ann=target_vol_ann,
        max_gross_leverage=1.50,
        max_coin_weight=0.35,
        vol_window_h=336,
        min_trade_delta=min_trade_delta,
        fee_side_bps=fee_side_bps,
        delist_penalty_bps=50.0,
        entry_lag_5m=entry_lag_5m,
        use_exact_funding=use_exact_funding,
        compounded=compounded,
        rebal_phase_h=rebal_phase_h,
    )


def run_frozen_cta_v2_core(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    micro: MicroFeatures1H,
    funding_mat: np.ndarray | None,
    *,
    fee_side_bps: float = 6.0,
    entry_lag_5m: int = 0,
    use_exact_funding: bool = True,
    target_vol_ann: float = 0.15,
    min_trade_delta: float = 0.020,
    compounded: bool = False,
    rebal_phase_h: int = 0,
    log_rebalances: bool = False,
    eval_start_h: int | None = None,
    eval_end_h: int | None = None,
    signal_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run exact frozen `CTA_V2_CORE` (`L1: All3_Slow4 + DB 2.0%` on Causal Top-10 Tier A)."""
    sig = compute_all3_slow4_signal(panel_1h, micro) if signal_override is None else signal_override
    cfg = frozen_cta_v2_config(
        fee_side_bps=fee_side_bps,
        entry_lag_5m=entry_lag_5m,
        use_exact_funding=use_exact_funding,
        target_vol_ann=target_vol_ann,
        min_trade_delta=min_trade_delta,
        compounded=compounded,
        rebal_phase_h=rebal_phase_h,
    )
    return run_cta_5m_sim(
        panel_1h, panel_5m, micro, sig, funding_mat, cfg,
        eval_start_h=eval_start_h, eval_end_h=eval_end_h,
        log_rebalances=log_rebalances,
    )


def run_frozen_cta_v2_plus(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    micro: MicroFeatures1H,
    funding_mat: np.ndarray | None,
    *,
    fee_side_bps: float = 6.0,
    entry_lag_5m: int = 0,
    use_exact_funding: bool = True,
    eval_start_h: int | None = None,
    eval_end_h: int | None = None,
) -> dict[str, Any]:
    """Run exact frozen `CTA_V2_PLUS` (`75% CTA_V2_CORE + 25% S2_DualMom_BTC_Bot12B`, 1.0x)."""
    r_core = run_frozen_cta_v2_core(
        panel_1h, panel_5m, micro, funding_mat,
        fee_side_bps=fee_side_bps, entry_lag_5m=entry_lag_5m, use_exact_funding=use_exact_funding,
        eval_start_h=eval_start_h, eval_end_h=eval_end_h,
    )
    r_s2 = run_frozen_path_b_sleeve2(
        panel_1h, panel_5m, micro, funding_mat,
        fee_side_bps=fee_side_bps, entry_lag_5m=entry_lag_5m, use_exact_funding=use_exact_funding,
        eval_start_h=eval_start_h, eval_end_h=eval_end_h,
    )
    eq_plus = 1.0 + 0.75 * (r_core["eq_5m"] - 1.0) + 0.25 * (r_s2["eq_5m"] - 1.0)
    return {
        "eq_5m": eq_plus,
        "ts_5m": r_core["ts_5m"],
        "gross_pct": round(0.75 * r_core["metrics"]["gross_pct"] + 0.25 * r_s2["gross_pct"], 1),
        "fee_pct": round(0.75 * r_core["metrics"]["fee_pct"] + 0.25 * r_s2["fee_pct"], 1),
        "fund_pct": round(0.75 * r_core["metrics"]["fund_pct"] + 0.25 * r_s2["fund_pct"], 1),
        "core": r_core,
        "s2": r_s2,
    }
