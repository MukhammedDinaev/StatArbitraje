"""Anti-leakage (future_scramble == 0) and hub-coin invariant tests for Track 2 (rel_reversal_pairs)."""
from __future__ import annotations

import numpy as np

from statarb.data_loader import load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.rel_reversal_pairs import RelRevConfig, run_rel_reversal_sim
from test_causal_no_leakage import _scramble_future_1h, _scramble_future_5m


def test_rel_reversal_future_scramble_bit_identical():
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    start_h = p1.dev_start_idx + 100
    eval_end_h = start_h + 720  # 30 days
    cut_h = eval_end_h + 5

    p1_sc = _scramble_future_1h(p1, cut_h)
    p5_sc = _scramble_future_5m(p5, (cut_h + 1) * 12)

    m1 = compute_micro_features(p1)
    m2 = compute_micro_features(p1_sc)

    cfg = RelRevConfig(
        tier="A",
        direction_mode="pump_fade",
        lookback_h=24,
        z_entry=2.8,
        min_spread_pct=0.06,
        tp1_frac=0.35,
    )
    t1, ts1, eq1, _ = run_rel_reversal_sim(p1, p5, m1, cfg, eval_start_h=start_h, eval_end_h=eval_end_h)
    t2, ts2, eq2, _ = run_rel_reversal_sim(p1_sc, p5_sc, m2, cfg, eval_start_h=start_h, eval_end_h=eval_end_h)

    np.testing.assert_array_equal(ts1, ts2)
    np.testing.assert_allclose(eq1, eq2, rtol=0.0, atol=0.0)
    assert len(t1) == len(t2)
    if len(t1) > 0:
        assert t1.equals(t2)

    # Verify hub-coin invariant (max 1 active pair per coin)
    if len(t1) > 0:
        events = []
        for _, r in t1.iterrows():
            for sym in [r["leg_a"]] + str(r["legs_b"]).split("+"):
                events.append((int(r["entry_ts_ms"]), 1, sym))
                events.append((int(r["exit_ts_ms"]), -1, sym))
        events.sort(key=lambda x: (x[0], x[1]))
        counts = {}
        for _, delta, sym in events:
            counts[sym] = counts.get(sym, 0) + delta
            assert counts[sym] <= cfg.max_pairs_per_coin, f"Hub-coin cap violated for {sym}: {counts[sym]}"
