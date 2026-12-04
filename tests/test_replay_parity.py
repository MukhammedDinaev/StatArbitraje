"""Tests for 5m event-driven replay parity, fee accounting, hub-coin caps, and Kalman freeze."""
from __future__ import annotations

import numpy as np
import pandas as pd

from statarb.data_loader import load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.rel_reversal_pairs import RelRevConfig, run_rel_reversal_sim
from statarb.replay import run_event_driven_5m_replay, run_event_driven_5m_replay_rel_rev
from statarb.simulator import SimConfig, run_simulation
from statarb.spread import kalman_step_1d, mad_scale, tls_beta


def test_kalman_freeze_does_not_update_beta_while_open():
    innov, s_var, new_b, new_p = kalman_step_1d(
        y=5.0, x=2.0, beta=1.2, alpha=0.1, p_var=1e-4, q_beta=1e-5, r_obs=1e-3, freeze=True
    )
    assert new_b == 1.2
    assert new_p == 1e-4
    assert abs(innov - (5.0 - (0.1 + 1.2 * 2.0))) < 1e-12


def test_tls_beta_is_symmetric():
    rng = np.random.default_rng(7)
    x = np.cumsum(rng.normal(0, 0.01, 500))
    y = 1.6 * x + rng.normal(0, 0.005, 500)
    b_yx = tls_beta(x, y)
    b_xy = tls_beta(y, x)
    assert abs(b_yx * b_xy - 1.0) < 1e-9


def test_mad_scale_resists_fat_tail_spike():
    rng = np.random.default_rng(42)
    arr = rng.normal(0.0, 0.01, 200)
    _, s_clean = mad_scale(arr)
    arr_spike = arr.copy()
    arr_spike[50] = 0.50  # 50-sigma outlier!
    _, s_mad = mad_scale(arr_spike)
    s_std = float(np.std(arr_spike))
    assert s_std > 3.0 * s_clean
    assert abs(s_mad - s_clean) / s_clean < 0.05


def test_batch_equals_event_driven_5m_replay_column_by_column():
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)

    start_h = p1.dev_start_idx + 500
    end_h = start_h + 720  # 30 days
    cfg = SimConfig(
        tier="B",
        architecture="1v1",
        formation_method="cluster_coint",
        use_kalman=True,
        partial_tp1_z=0.75,
        circuit_breaker_csd=True,
    )

    t_batch, ts_batch, eq_batch, _ = run_simulation(p1, p5, micro, cfg, eval_start_h=start_h, eval_end_h=end_h)
    t_rep, ts_rep, eq_rep = run_event_driven_5m_replay(p1, p5, cfg, eval_start_h=start_h, eval_end_h=end_h)

    np.testing.assert_array_equal(ts_batch, ts_rep)
    np.testing.assert_allclose(eq_batch, eq_rep, rtol=1e-9, atol=1e-9)
    assert len(t_batch) == len(t_rep)
    if len(t_batch) > 0:
        pd.testing.assert_frame_equal(t_batch, t_rep, check_exact=False, rtol=1e-7, atol=1e-7)

    # Verify hub-coin invariant: no coin simultaneously open in > 1 active pair
    # Check pairwise time overlap for every coin
    if len(t_batch) > 0:
        events = []
        for _, r in t_batch.iterrows():
            for sym in [r["leg_a"]] + str(r["legs_b"]).split("+"):
                events.append((int(r["entry_ts_ms"]), 1, sym))
                events.append((int(r["exit_ts_ms"]), -1, sym))
        # Process exits before entries at identical timestamp
        events.sort(key=lambda x: (x[0], x[1]))
        counts = {}
        for _, delta, sym in events:
            counts[sym] = counts.get(sym, 0) + delta
            assert counts[sym] <= cfg.max_pairs_per_coin, f"Hub-coin cap violated for {sym}: {counts[sym]}"


def test_rel_reversal_batch_equals_event_driven_5m_replay():
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)

    start_h = p1.dev_start_idx + 500
    end_h = start_h + 720
    cfg = RelRevConfig(
        tier="B",
        direction_mode="pump_fade",
        lookback_h=24,
        z_entry=2.8,
        min_spread_pct=0.06,
        tp1_frac=0.35,
    )
    t_b, ts_b, eq_b, _ = run_rel_reversal_sim(p1, p5, micro, cfg, eval_start_h=start_h, eval_end_h=end_h)
    t_r, ts_r, eq_r = run_event_driven_5m_replay_rel_rev(p1, p5, cfg, eval_start_h=start_h, eval_end_h=end_h)

    np.testing.assert_array_equal(ts_b, ts_r)
    np.testing.assert_allclose(eq_b, eq_r, rtol=1e-9, atol=1e-9)
    # Regression guard: final hour of eq_5m must be populated (no fake jump back to 1.0 at tail)
    assert np.max(np.abs(np.diff(eq_b[-24:]))) < 0.05, f"Unexpected tail jump in eq_5m: {eq_b[-15:]}"
    assert len(t_b) == len(t_r)
    if len(t_b) > 0:
        pd.testing.assert_frame_equal(t_b, t_r, check_exact=False, rtol=1e-7, atol=1e-7)
