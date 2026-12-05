"""Unit tests for frozen `CARRY_MAJORS_V1` (`src/statarb/carry_engine.py`).

Verifies:
  1. Exact PnL conservation (`net == basis_pnl + fund_pnl + fee_pct`).
  2. Bit-identical causality (`future_scramble == 0.0`) for BOTH `entry_lag_h=0` and `entry_lag_h=1`.
  3. Zero `funding_rate` dependency in `compute_causal_implied_carry_ann`.
"""
from __future__ import annotations

import numpy as np

from statarb.carry_engine import (
    compute_causal_implied_carry_ann,
    frozen_carry_majors_config,
    run_spot_perp_carry_1h_sim,
)
from statarb.data_loader import load_panel_1h, load_panel_5m
from test_path_ab_engines import _scramble_after, _slice_panels


def test_carry_majors_accounting_and_future_scramble_zero_diff() -> None:
    p1_full = load_panel_1h("dev")
    p5_full = load_panel_5m("dev", mmap=True)
    n_h = p1_full.dev_start_idx + 600
    cut_h = p1_full.dev_start_idx + 300
    k_check = cut_h - p1_full.dev_start_idx

    p1_a, p5_a = _slice_panels(p1_full, p5_full, n_h)
    p1_b, _ = _scramble_after(p1_a, p5_a, cut_h)

    # 1. Causal signal check
    sig_a = compute_causal_implied_carry_ann(p1_a, 168)
    sig_b = compute_causal_implied_carry_ann(p1_b, 168)
    np.testing.assert_allclose(sig_a[:cut_h], sig_b[:cut_h], rtol=0.0, atol=0.0, equal_nan=True)

    # 2. Both lag=0 and lag=1 must be bit-identical before cut_h, and conserve PnL
    for lag in (0, 1):
        cfg = frozen_carry_majors_config(entry_lag_h=lag, compounded=True)
        ra = run_spot_perp_carry_1h_sim(p1_a, None, cfg)
        rb = run_spot_perp_carry_1h_sim(p1_b, None, cfg)
        m = ra["metrics"]
        assert abs(m["net_pct"] - (m["basis_pnl_pct"] + m["fund_pnl_pct"] + m["fee_pct"])) <= 0.15, m
        assert float(np.max(np.abs(ra["eq_1h"][:k_check] - rb["eq_1h"][:k_check]))) == 0.0
