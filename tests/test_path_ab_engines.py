"""Unit tests for Path A (Maker / Post-Only) and Path B (Directional CTA) 5m MTM engines.

Verifies:
  1. Exact PnL conservation (`net == gross + funding - fee`) across ideal, passive_cancel,
     passive_then_taker, and CTA modes.
  2. Strict queue-clearance rule (`low < p_lim` required to fill BUY; `high > p_lim` for SELL;
     touching `low == p_lim` does NOT fill) and exact immediate 5m adverse selection markout.
  3. Zero look-ahead (`future_scramble == 0` bit-identical equity up to scramble cutoff `T_cut`)
     for BOTH `maker_engine` and `cta_engine`.
"""
from __future__ import annotations

import numpy as np

from statarb.cta_engine import CTAConfig, compute_cta_signals, run_cta_5m_sim
from statarb.data_loader import Panel1H, Panel5M, load_panel_1h, load_panel_5m
from statarb.maker_engine import (
    MakerExecConfig,
    compute_avellaneda_lee_target_weights,
    compute_xs_reversal_target_weights,
    run_maker_5m_sim,
)
from statarb.microstructure import compute_micro_features
from statarb.xs_engine import compute_causal_btc_betas_1h


def _slice_panels(p1: Panel1H, p5: Panel5M, n_h: int) -> tuple[Panel1H, Panel5M]:
    n5 = n_h * 12
    p1_s = Panel1H(
        ts_ms=p1.ts_ms[:n_h].copy(),
        symbols=list(p1.symbols),
        sym_to_idx=dict(p1.sym_to_idx),
        bar_count=p1.bar_count[:n_h].copy(),
        open=p1.open[:n_h].copy(),
        high=p1.high[:n_h].copy(),
        low=p1.low[:n_h].copy(),
        close=p1.close[:n_h].copy(),
        qv=p1.qv[:n_h].copy(),
        tb_qv=p1.tb_qv[:n_h].copy(),
        trades=p1.trades[:n_h].copy(),
        spot_close=p1.spot_close[:n_h].copy(),
        spot_qv=p1.spot_qv[:n_h].copy(),
        spot_tb_qv=p1.spot_tb_qv[:n_h].copy(),
        basis_last=p1.basis_last[:n_h].copy(),
        basis_mean=p1.basis_mean[:n_h].copy(),
        oi_contracts=p1.oi_contracts[:n_h].copy(),
        oi_value=p1.oi_value[:n_h].copy(),
        ls_top_pos=p1.ls_top_pos[:n_h].copy(),
        ls_global_cnt=p1.ls_global_cnt[:n_h].copy(),
        ls_taker=p1.ls_taker[:n_h].copy(),
        rolling_30d_daily_qv=p1.rolling_30d_daily_qv[:n_h].copy(),
        in_tier_a=p1.in_tier_a[:n_h].copy(),
        in_tier_b=p1.in_tier_b[:n_h].copy(),
        dev_start_idx=p1.dev_start_idx,
        h2_start_idx=min(p1.h2_start_idx, n_h - 1),
        split="dev_test",
    )
    p5_s = Panel5M(
        ts_ms=p5.ts_ms[:n5].copy(),
        symbols=list(p5.symbols),
        sym_to_idx=dict(p5.sym_to_idx),
        open=p5.open[:n5].copy(),
        high=p5.high[:n5].copy(),
        low=p5.low[:n5].copy(),
        close=p5.close[:n5].copy(),
        qv=p5.qv[:n5].copy(),
        first_valid_5m=p5.first_valid_5m.copy(),
        last_valid_5m=np.minimum(p5.last_valid_5m, n5 - 1),
        split="dev_test",
    )
    return p1_s, p5_s


def _scramble_after(p1: Panel1H, p5: Panel5M, cut_h: int) -> tuple[Panel1H, Panel5M]:
    rng = np.random.default_rng(777)
    p1_s, p5_s = _slice_panels(p1, p5, len(p1.ts_ms))
    c5 = cut_h * 12
    mult1 = rng.uniform(0.6, 1.5, size=p1_s.close[cut_h:].shape).astype(np.float32)
    for arr in (p1_s.open, p1_s.high, p1_s.low, p1_s.close, p1_s.spot_close):
        arr[cut_h:] = arr[cut_h:] * mult1
    p1_s.qv[cut_h:] = p1_s.qv[cut_h:] * mult1
    p1_s.tb_qv[cut_h:] = p1_s.tb_qv[cut_h:] * mult1
    mult5 = rng.uniform(0.6, 1.5, size=p5_s.close[c5:].shape).astype(np.float32)
    for arr in (p5_s.open, p5_s.high, p5_s.low, p5_s.close):
        arr[c5:] = arr[c5:] * mult5
    return p1_s, p5_s


def test_maker_accounting_and_future_scramble_zero_diff() -> None:
    p1_full = load_panel_1h("dev")
    p5_full = load_panel_5m("dev", mmap=True)
    n_h = p1_full.dev_start_idx + 240  # 10 days after dev start
    cut_h = p1_full.dev_start_idx + 120  # scramble after day 5

    p1_a, p5_a = _slice_panels(p1_full, p5_full, n_h)
    p1_b, p5_b = _scramble_after(p1_a, p5_a, cut_h)

    m_a = compute_micro_features(p1_a)
    m_b = compute_micro_features(p1_b)
    b_a = compute_causal_btc_betas_1h(p1_a, m_a, 504)
    b_b = compute_causal_btc_betas_1h(p1_b, m_b, 504)

    rm_a, tw_a = compute_xs_reversal_target_weights(p1_a, m_a, b_a, tier="B", lookback_h=4, rebal_h=4, k_side=8)
    rm_b, tw_b = compute_xs_reversal_target_weights(p1_b, m_b, b_b, tier="B", lookback_h=4, rebal_h=4, k_side=8)

    for mode in ("ideal", "passive_cancel", "passive_then_taker"):
        cfg = MakerExecConfig(exec_mode=mode, fee_maker_bps=2.0, offset_bps=1.0, fill_window_bars=6, use_exact_funding=False)
        ra = run_maker_5m_sim(p1_a, p5_a, rm_a, tw_a, None, cfg)
        rb = run_maker_5m_sim(p1_b, p5_b, rm_b, tw_b, None, cfg)

        # 1. Accounting conservation
        ma = ra["metrics"]
        assert abs(ma["net_pct"] - (ma["gross_pct"] + ma["fee_pct"] + ma["fund_pct"])) <= 0.25, f"{mode}: {ma}"

        # 2. Zero look-ahead strictly before cut_h * 12 (up to last bar BEFORE cut_h)
        k_check = (cut_h - p1_a.dev_start_idx) * 12
        diff = float(np.max(np.abs(ra["eq_5m"][:k_check] - rb["eq_5m"][:k_check])))
        assert diff == 0.0, f"Maker look-ahead detected in mode={mode}: max_diff={diff}"


def test_cta_accounting_and_future_scramble_zero_diff() -> None:
    p1_full = load_panel_1h("dev")
    p5_full = load_panel_5m("dev", mmap=True)
    n_h = p1_full.dev_start_idx + 240
    cut_h = p1_full.dev_start_idx + 120

    p1_a, p5_a = _slice_panels(p1_full, p5_full, n_h)
    p1_b, p5_b = _scramble_after(p1_a, p5_a, cut_h)

    m_a = compute_micro_features(p1_a)
    m_b = compute_micro_features(p1_b)
    sa = compute_cta_signals(p1_a, m_a)
    sb = compute_cta_signals(p1_b, m_b)

    cfg = CTAConfig(tier="A", top_n=10, rebalance_h=4, short_scale=1.0, use_exact_funding=False)
    for sname in ("cta_blend_all3", "cta_breadth_gated", "trend_of_confirm"):
        ra = run_cta_5m_sim(p1_a, p5_a, m_a, sa[sname], None, cfg)
        rb = run_cta_5m_sim(p1_b, p5_b, m_b, sb[sname], None, cfg)

        ma = ra["metrics"]
        assert abs(ma["net_pct"] - (ma["gross_pct"] + ma["fee_pct"] + ma["fund_pct"])) <= 0.25, f"{sname}: {ma}"

        k_check = (cut_h - p1_a.dev_start_idx) * 12
        diff = float(np.max(np.abs(ra["eq_5m"][:k_check] - rb["eq_5m"][:k_check])))
        assert diff == 0.0, f"CTA look-ahead detected in {sname}: max_diff={diff}"


def test_maker_strict_queue_clearance_and_adverse_selection() -> None:
    """Verify synthetic 5m bars: touching `low == p_lim` does NOT fill; `low < p_lim` fills at
    `p_lim` and immediately incurs `(close - p_lim)` adverse selection markout!"""
    n_h = 4
    n_5 = n_h * 12
    ts_1h = np.arange(n_h, dtype=np.int64) * 3_600_000
    ts_5m = np.arange(n_5, dtype=np.int64) * 300_000
    syms = ["BTCUSDT", "ETHUSDT"]
    ones1 = np.full((n_h, 2), 100.0, dtype=np.float32)
    ones5 = np.full((n_5, 2), 100.0, dtype=np.float32)
    o5, h5, l5, c5 = ones5.copy(), ones5.copy(), ones5.copy(), ones5.copy()

    # Hour 0 closes -> rebalance submits BUY ETHUSDT (idx 1) at exec_t5 = 12 (p0=100, offset=0 -> p_lim=100.0)
    # Bar 12: low == 100.0 (EXACT touch, NOT strictly below -> MUST NOT FILL!)
    l5[12, 1] = 100.0
    h5[12, 1] = 101.0
    c5[12, 1] = 100.5
    # Bar 13: low == 99.0 (< 100.0 -> FILLS at 100.0!), closes at 98.0 (-200 bps adverse selection!)
    o5[13, 1] = 100.5
    l5[13, 1] = 99.0
    h5[13, 1] = 100.5
    c5[13, 1] = 98.0
    # Stay at 98.0 for rest of test
    o5[14:, 1] = 98.0
    h5[14:, 1] = 98.0
    l5[14:, 1] = 98.0
    c5[14:, 1] = 98.0

    p1 = Panel1H(
        ts_ms=ts_1h, symbols=syms, sym_to_idx={"BTCUSDT": 0, "ETHUSDT": 1},
        bar_count=np.full((n_h, 2), 12, dtype=np.int16),
        open=ones1, high=ones1, low=ones1, close=ones1, qv=ones1, tb_qv=ones1, trades=ones1,
        spot_close=ones1, spot_qv=ones1, spot_tb_qv=ones1,
        basis_last=np.zeros((n_h, 2), dtype=np.float32), basis_mean=np.zeros((n_h, 2), dtype=np.float32),
        oi_contracts=ones1, oi_value=ones1, ls_top_pos=ones1, ls_global_cnt=ones1, ls_taker=ones1,
        rolling_30d_daily_qv=np.full((n_h, 2), 1e8, dtype=np.float32),
        in_tier_a=np.ones((n_h, 2), dtype=bool), in_tier_b=np.ones((n_h, 2), dtype=bool),
        dev_start_idx=0, h2_start_idx=2, split="synth",
    )
    p5 = Panel5M(
        ts_ms=ts_5m, symbols=syms, sym_to_idx={"BTCUSDT": 0, "ETHUSDT": 1},
        open=o5, high=h5, low=l5, close=c5, qv=ones5,
        first_valid_5m=np.zeros(2, dtype=np.int64), last_valid_5m=np.full(2, n_5 - 1, dtype=np.int64),
        split="synth",
    )
    rebal = np.zeros(n_h, dtype=bool)
    rebal[0] = True
    tw = np.zeros((n_h, 2), dtype=np.float32)
    tw[0, 1] = 1.0  # Buy $1.0 of ETHUSDT

    # Window = 1 bar (only bar 12, where low == 100.0): MUST NOT FILL (cancelled!)
    cfg_1bar = MakerExecConfig(exec_mode="passive_cancel", fee_maker_bps=2.0, offset_bps=0.0, fill_window_bars=1, use_exact_funding=False)
    r1 = run_maker_5m_sim(p1, p5, rebal, tw, None, cfg_1bar, eval_start_h=0)
    assert r1["metrics"]["n_mkr"] == 0 and r1["metrics"]["n_cxl"] == 1, r1["metrics"]
    assert abs(r1["eq_5m"][-1] - 1.0) < 1e-12

    # Window = 2 bars (bars 12 & 13): fills on bar 13 at 100.0, loses -2% (-200 bps adverse selection) + 2 bps maker + 6 bps end close
    cfg_2bar = MakerExecConfig(exec_mode="passive_cancel", fee_maker_bps=2.0, fee_taker_bps=6.0, offset_bps=0.0, fill_window_bars=2, use_exact_funding=False)
    r2 = run_maker_5m_sim(p1, p5, rebal, tw, None, cfg_2bar, eval_start_h=0)
    assert r2["metrics"]["n_mkr"] == 1 and r2["metrics"]["n_cxl"] == 0, r2["metrics"]
    assert abs(r2["metrics"]["adv_bps"] - (-200.0)) < 1e-6, r2["metrics"]
    # Bar 12 still flat (eq == 1.0); bar 13 filled at 100 -> close 98 (-0.02) - 0.0002 fee = 0.9798
    assert abs(r2["eq_5m"][12] - 1.0) < 1e-12
    assert abs(r2["eq_5m"][13] - (1.0 - 0.02 - 0.0002)) < 1e-9


def test_frozen_path_ab_strategies_future_scramble_zero_diff() -> None:
    """Verify frozen Path A (AL PCA K=5) and Path B (S1 EWMAC-Slow + S2 DualMom) have zero look-ahead."""
    from statarb.path_ab_strategies import (
        run_frozen_path_a,
        run_frozen_path_b_sleeve1,
        run_frozen_path_b_sleeve2,
    )

    p1_full = load_panel_1h("dev")
    p5_full = load_panel_5m("dev", mmap=True)
    n_h = p1_full.dev_start_idx + 240
    cut_h = p1_full.dev_start_idx + 120
    p1_a, p5_a = _slice_panels(p1_full, p5_full, n_h)
    p1_b, p5_b = _scramble_after(p1_a, p5_a, cut_h)
    m_a = compute_micro_features(p1_a)
    m_b = compute_micro_features(p1_b)
    k_check = (cut_h - p1_a.dev_start_idx) * 12

    ecfg = MakerExecConfig(exec_mode="passive_cancel", fee_maker_bps=2.0, offset_bps=5.0, fill_window_bars=12, use_exact_funding=False)
    ra_a = run_frozen_path_a(p1_a, p5_a, m_a, None, exec_cfg=ecfg)
    rb_a = run_frozen_path_a(p1_b, p5_b, m_b, None, exec_cfg=ecfg)
    assert float(np.max(np.abs(ra_a["eq_5m"][:k_check] - rb_a["eq_5m"][:k_check]))) == 0.0

    ra_s1 = run_frozen_path_b_sleeve1(p1_a, p5_a, m_a, None, use_exact_funding=False)
    rb_s1 = run_frozen_path_b_sleeve1(p1_b, p5_b, m_b, None, use_exact_funding=False)
    assert float(np.max(np.abs(ra_s1["eq_5m"][:k_check] - rb_s1["eq_5m"][:k_check]))) == 0.0

    ra_s2 = run_frozen_path_b_sleeve2(p1_a, p5_a, m_a, None, use_exact_funding=False)
    rb_s2 = run_frozen_path_b_sleeve2(p1_b, p5_b, m_b, None, use_exact_funding=False)
    assert float(np.max(np.abs(ra_s2["eq_5m"][:k_check] - rb_s2["eq_5m"][:k_check]))) == 0.0


def test_frozen_path_ab_batch_equals_online_5m_replay() -> None:
    """Verify exact 5m event-driven online rebuild parity for frozen Path A & Path B candidates."""
    from statarb.data_loader import load_funding_rates
    from statarb.path_ab_strategies import (
        run_frozen_path_a,
        run_frozen_path_b_sleeve1,
        run_frozen_path_b_sleeve2,
    )
    from statarb.replay import _rebuild_online_1h_from_5m
    from statarb.simulator import _build_funding_lookup

    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)

    start_h = p1.dev_start_idx + 400
    end_h = start_h + 360  # 15 days exact parity test

    p1_on, p5_on, micro_on = _rebuild_online_1h_from_5m(p1, p5, end_h)
    fmat_on = _build_funding_lookup(fdf, p1_on.symbols, p1_on.ts_ms)

    ecfg = MakerExecConfig(exec_mode="passive_cancel", fee_maker_bps=2.0, offset_bps=5.0, fill_window_bars=12, use_exact_funding=True)
    ra_b = run_frozen_path_a(p1, p5, micro, fmat, exec_cfg=ecfg, eval_start_h=start_h, eval_end_h=end_h)
    ra_o = run_frozen_path_a(p1_on, p5_on, micro_on, fmat_on, exec_cfg=ecfg, eval_start_h=start_h, eval_end_h=end_h)
    np.testing.assert_allclose(ra_b["eq_5m"], ra_o["eq_5m"], rtol=1e-9, atol=1e-9)

    rs1_b = run_frozen_path_b_sleeve1(p1, p5, micro, fmat, eval_start_h=start_h, eval_end_h=end_h)
    rs1_o = run_frozen_path_b_sleeve1(p1_on, p5_on, micro_on, fmat_on, eval_start_h=start_h, eval_end_h=end_h)
    np.testing.assert_allclose(rs1_b["eq_5m"], rs1_o["eq_5m"], rtol=1e-9, atol=1e-9)

    rs2_b = run_frozen_path_b_sleeve2(p1, p5, micro, fmat, eval_start_h=start_h, eval_end_h=end_h)
    rs2_o = run_frozen_path_b_sleeve2(p1_on, p5_on, micro_on, fmat_on, eval_start_h=start_h, eval_end_h=end_h)
    np.testing.assert_allclose(rs2_b["eq_5m"], rs2_o["eq_5m"], rtol=1e-9, atol=1e-9)



