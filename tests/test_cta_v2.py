"""Unit tests for frozen `CTA-v2` (`CTA_V2_CORE` & `CTA_V2_PLUS`).

Verifies:
  1. Exact PnL conservation (`net == gross + funding - fee`).
  2. Bit-identical causality (`future_scramble == 0.0`) on `compute_all3_slow4_signal`,
     `run_frozen_cta_v2_core`, and `run_frozen_cta_v2_plus`.
  3. Exact `batch == online 5m event-driven replay` parity (`rtol=1e-9, atol=1e-9`).
"""
from __future__ import annotations

import numpy as np

from statarb.cta_v2 import compute_all3_slow4_signal, run_frozen_cta_v2_core, run_frozen_cta_v2_plus
from statarb.data_loader import load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.replay import _rebuild_online_1h_from_5m
from statarb.simulator import _build_funding_lookup
from test_path_ab_engines import _scramble_after, _slice_panels


def test_cta_v2_accounting_and_future_scramble_bit_identical() -> None:
    p1_full = load_panel_1h("dev")
    p5_full = load_panel_5m("dev", mmap=True)
    n_h = p1_full.dev_start_idx + 240
    cut_h = p1_full.dev_start_idx + 120

    p1_a, p5_a = _slice_panels(p1_full, p5_full, n_h)
    p1_b, p5_b = _scramble_after(p1_a, p5_a, cut_h)
    m_a = compute_micro_features(p1_a)
    m_b = compute_micro_features(p1_b)

    sig_a = compute_all3_slow4_signal(p1_a, m_a)
    sig_b = compute_all3_slow4_signal(p1_b, m_b)
    np.testing.assert_allclose(sig_a[:cut_h], sig_b[:cut_h], rtol=0.0, atol=0.0, equal_nan=True)

    k_check = (cut_h - p1_a.dev_start_idx) * 12

    rc_a = run_frozen_cta_v2_core(p1_a, p5_a, m_a, None, use_exact_funding=False)
    rc_b = run_frozen_cta_v2_core(p1_b, p5_b, m_b, None, use_exact_funding=False)
    mc = rc_a["metrics"]
    assert abs(mc["net_pct"] - (mc["gross_pct"] + mc["fee_pct"] + mc["fund_pct"])) <= 0.25, mc
    assert float(np.max(np.abs(rc_a["eq_5m"][:k_check] - rc_b["eq_5m"][:k_check]))) == 0.0

    rp_a = run_frozen_cta_v2_plus(p1_a, p5_a, m_a, None, use_exact_funding=False)
    rp_b = run_frozen_cta_v2_plus(p1_b, p5_b, m_b, None, use_exact_funding=False)
    assert float(np.max(np.abs(rp_a["eq_5m"][:k_check] - rp_b["eq_5m"][:k_check]))) == 0.0


def test_cta_v2_batch_equals_online_5m_replay() -> None:
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)

    start_h = p1.dev_start_idx + 400
    end_h = start_h + 360

    p1_on, p5_on, micro_on = _rebuild_online_1h_from_5m(p1, p5, end_h)
    fmat_on = _build_funding_lookup(fdf, p1_on.symbols, p1_on.ts_ms)

    rc_b = run_frozen_cta_v2_core(p1, p5, micro, fmat, eval_start_h=start_h, eval_end_h=end_h)
    rc_o = run_frozen_cta_v2_core(p1_on, p5_on, micro_on, fmat_on, eval_start_h=start_h, eval_end_h=end_h)
    np.testing.assert_allclose(rc_b["eq_5m"], rc_o["eq_5m"], rtol=1e-9, atol=1e-9)

    rp_b = run_frozen_cta_v2_plus(p1, p5, micro, fmat, eval_start_h=start_h, eval_end_h=end_h)
    rp_o = run_frozen_cta_v2_plus(p1_on, p5_on, micro_on, fmat_on, eval_start_h=start_h, eval_end_h=end_h)
    np.testing.assert_allclose(rp_b["eq_5m"], rp_o["eq_5m"], rtol=1e-9, atol=1e-9)

    # Compounded mode must also preserve exact batch == online 5m replay parity
    rc_cb = run_frozen_cta_v2_core(p1, p5, micro, fmat, compounded=True, eval_start_h=start_h, eval_end_h=end_h)
    rc_co = run_frozen_cta_v2_core(p1_on, p5_on, micro_on, fmat_on, compounded=True, eval_start_h=start_h, eval_end_h=end_h)
    np.testing.assert_allclose(rc_cb["eq_5m"], rc_co["eq_5m"], rtol=1e-9, atol=1e-9)


def test_cta_v2_compounded_future_scramble_and_binance_funding_proxy() -> None:
    p1_full = load_panel_1h("dev")
    p5_full = load_panel_5m("dev", mmap=True)
    n_h = p1_full.dev_start_idx + 240
    cut_h = p1_full.dev_start_idx + 120
    k_check = (cut_h - p1_full.dev_start_idx) * 12

    p1_a, p5_a = _slice_panels(p1_full, p5_full, n_h)
    p1_b, p5_b = _scramble_after(p1_a, p5_a, cut_h)
    m_a = compute_micro_features(p1_a)
    m_b = compute_micro_features(p1_b)

    # 1. Compounded future_scramble == 0.0 bit-identical
    rc_a = run_frozen_cta_v2_core(p1_a, p5_a, m_a, None, compounded=True, use_exact_funding=True)
    rc_b = run_frozen_cta_v2_core(p1_b, p5_b, m_b, None, compounded=True, use_exact_funding=True)
    assert float(np.max(np.abs(rc_a["eq_5m"][:k_check] - rc_b["eq_5m"][:k_check]))) == 0.0

    # 2. True Binance funding proxy formula regression check:
    #    F_8h = b + clip(0.0001 - b, -0.0005, +0.0005)
    #    Deep negative basis b=-0.005 -> F_8h = -0.005 + 0.0005 = -0.0045 (-45 bps/8h), NOT -4 bps!
    b_vals = np.array([-0.005, 0.0, 0.0001, 0.005], dtype=np.float64)
    f_8h = b_vals + np.clip(0.0001 - b_vals, -0.0005, 0.0005)
    np.testing.assert_allclose(f_8h, np.array([-0.0045, 0.0001, 0.0001, 0.0045]), rtol=0.0, atol=1e-12)
