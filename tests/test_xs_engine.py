"""Unit, accounting conservation, anti-leakage (future_scramble == 0), and 5m replay parity tests
for the Cross-Sectional Market-Neutral Stat-Arb Engine (`src/statarb/xs_engine.py`)."""
from __future__ import annotations

import copy
import numpy as np
import pandas as pd

from statarb.data_loader import load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.replay import _rebuild_online_1h_from_5m
from statarb.xs_engine import (
    XSPortfolioConfig,
    compute_causal_btc_betas_1h,
    compute_xs_factor_library,
    run_xs_portfolio_sim,
)


def test_xs_accounting_conservation_and_no_tail_jump():
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    betas = compute_causal_btc_betas_1h(p1, micro, 504)
    facs = compute_xs_factor_library(p1, micro, betas)

    start_h = p1.dev_start_idx + 200
    end_h = start_h + 720  # 30 days
    cfg = XSPortfolioConfig(
        tier="B", k_side=6, buffer_mult=1.5, rebalance_h=12,
        target_gross_leverage=1.0, fee_side_bps=6.0, use_exact_funding=True,
    )
    res = run_xs_portfolio_sim(
        p1, p5, micro, facs["mom_ir_14d"], cfg,
        betas_btc=betas, eval_start_h=start_h, eval_end_h=end_h, funding_df=fdf,
    )
    d = res["pnl_decomp"]
    # 1. Exact accounting conservation: gross + fee + funding == net
    assert abs((d["gross_pct"] + d["fee_pct"] + d["funding_pct"]) - d["net_pct"]) < 0.05
    # 2. Exact match between trade ledger sum and eq_5m[-1]
    tdf = res["trades_df"]
    assert len(tdf) > 20
    assert abs(tdf["pnl_eq_pct"].sum() - d["net_pct"]) < 0.02
    # 3. Final hour populated cleanly (no tail jump back to 1.0)
    assert np.max(np.abs(np.diff(res["eq_5m"][-24:]))) < 0.05


def test_xs_factors_and_sim_future_scramble_bit_identical():
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    betas = compute_causal_btc_betas_1h(p1, micro, 504)
    facs = compute_xs_factor_library(p1, micro, betas)

    start_h = p1.dev_start_idx + 200
    cut_h = start_h + 500
    end_h = start_h + 800
    cut_t5 = cut_h * 12

    rng = np.random.default_rng(1234)
    p1_sc = copy.copy(p1)
    perm_1h = rng.permutation(len(p1.ts_ms) - cut_h) + cut_h
    for fld in [
        "open", "high", "low", "close", "qv", "tb_qv", "spot_close", "spot_qv",
        "spot_tb_qv", "basis_last", "basis_mean", "oi_contracts", "oi_value",
        "ls_top_pos", "ls_global_cnt", "ls_taker",
    ]:
        arr = getattr(p1, fld).copy()
        arr[cut_h:] = arr[perm_1h] * 1.41
        setattr(p1_sc, fld, arr)

    p5_sc = copy.copy(p5)
    perm_5m = rng.permutation(len(p5.ts_ms) - cut_t5) + cut_t5
    for fld in ["open", "high", "low", "close", "qv"]:
        arr = np.array(getattr(p5, fld), copy=True)
        arr[cut_t5:] = arr[perm_5m] * 1.41
        setattr(p5_sc, fld, arr)

    micro_sc = compute_micro_features(p1_sc)
    betas_sc = compute_causal_btc_betas_1h(p1_sc, micro_sc, 504)
    facs_sc = compute_xs_factor_library(p1_sc, micro_sc, betas_sc)

    # Every single factor strictly before cut_h must be bit-identical!
    np.testing.assert_allclose(betas[:cut_h], betas_sc[:cut_h], rtol=0.0, atol=0.0, equal_nan=True)
    for k in facs:
        np.testing.assert_allclose(facs[k][:cut_h], facs_sc[k][:cut_h], rtol=0.0, atol=0.0, equal_nan=True)

    cfg = XSPortfolioConfig(
        tier="B", k_side=6, buffer_mult=1.5, rebalance_h=12,
        target_gross_leverage=1.0, fee_side_bps=6.0, use_exact_funding=False,
    )
    r_orig = run_xs_portfolio_sim(p1, p5, micro, facs["mom_ir_14d"], cfg, betas_btc=betas, eval_start_h=start_h, eval_end_h=end_h)
    r_sc = run_xs_portfolio_sim(p1_sc, p5_sc, micro_sc, facs_sc["mom_ir_14d"], cfg, betas_btc=betas_sc, eval_start_h=start_h, eval_end_h=end_h)

    cut_ts_ms = int(p1.ts_ms[cut_h])
    m_pre = r_orig["ts_5m"] < cut_ts_ms
    assert m_pre.sum() > 1000
    np.testing.assert_array_equal(r_orig["eq_5m"][m_pre], r_sc["eq_5m"][m_pre])


def test_xs_batch_equals_online_5m_replay():
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    betas = compute_causal_btc_betas_1h(p1, micro, 504)
    facs = compute_xs_factor_library(p1, micro, betas)

    start_h = p1.dev_start_idx + 400
    end_h = start_h + 480
    cfg = XSPortfolioConfig(
        tier="B", k_side=6, buffer_mult=1.5, rebalance_h=24,
        target_gross_leverage=1.0, fee_side_bps=6.0, use_exact_funding=True,
    )
    r_batch = run_xs_portfolio_sim(
        p1, p5, micro, facs["spot_imb_72h"], cfg,
        betas_btc=betas, eval_start_h=start_h, eval_end_h=end_h, funding_df=fdf,
    )

    # Independent online 1h rebuild from 5m bars up to end_h only!
    p1_on, p5_pre, micro_on = _rebuild_online_1h_from_5m(p1, p5, end_h)
    betas_on = compute_causal_btc_betas_1h(p1_on, micro_on, 504)
    facs_on = compute_xs_factor_library(p1_on, micro_on, betas_on)
    r_rep = run_xs_portfolio_sim(
        p1_on, p5_pre, micro_on, facs_on["spot_imb_72h"], cfg,
        betas_btc=betas_on, eval_start_h=start_h, eval_end_h=end_h, funding_df=fdf,
    )

    np.testing.assert_array_equal(r_batch["ts_5m"], r_rep["ts_5m"])
    np.testing.assert_allclose(r_batch["eq_5m"], r_rep["eq_5m"], rtol=1e-9, atol=1e-9)
    pd.testing.assert_frame_equal(r_batch["trades_df"], r_rep["trades_df"], check_exact=False, rtol=1e-7, atol=1e-7)
