"""Strict anti-leakage (future_scramble == 0) tests for features, formations, and simulation."""
from __future__ import annotations

import copy
import numpy as np

from statarb.data_loader import Panel1H, Panel5M, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.simulator import SimConfig, run_simulation


def _scramble_future_1h(panel: Panel1H, cut_h: int, seed: int = 123) -> Panel1H:
    rng = np.random.default_rng(seed)
    p = copy.copy(panel)
    for field in [
        "open", "high", "low", "close", "qv", "tb_qv", "spot_close", "spot_qv",
        "spot_tb_qv", "basis_last", "basis_mean", "oi_contracts", "oi_value",
        "ls_top_pos", "ls_global_cnt", "ls_taker",
    ]:
        arr = getattr(panel, field).copy()
        tail = arr[cut_h + 1:]
        noise = rng.uniform(0.5, 1.5, size=tail.shape).astype(arr.dtype)
        arr[cut_h + 1:] = tail * noise
        setattr(p, field, arr)
    return p


def _scramble_future_5m(panel: Panel5M, cut_t5: int, seed: int = 123) -> Panel5M:
    rng = np.random.default_rng(seed)
    p = copy.copy(panel)
    for field in ["open", "high", "low", "close", "qv"]:
        arr = np.array(getattr(panel, field), copy=True)
        tail = arr[cut_t5 + 1:]
        noise = rng.uniform(0.5, 1.5, size=tail.shape).astype(arr.dtype)
        arr[cut_t5 + 1:] = tail * noise
        setattr(p, field, arr)
    return p


def test_micro_features_future_scramble_zero_diff():
    p1 = load_panel_1h("dev")
    cut_h = p1.dev_start_idx + 1200  # ~50 days into DEV
    p1_sc = _scramble_future_1h(p1, cut_h)

    m1 = compute_micro_features(p1)
    m2 = compute_micro_features(p1_sc)

    for fld in [
        "log_close", "ret_1h", "perp_imb_4h", "spot_imb_4h",
        "perp_minus_spot_imb_4h", "spot_vol_share_4h", "basis_z_168h",
        "funding_proxy_8h", "oi_chg_4h", "oi_z_4h", "ls_retail_z_168h",
        "ls_top_z_168h", "vol_shock_ratio", "csd_1h", "csd_p95", "btc_ret_1h",
    ]:
        a = getattr(m1, fld)[:cut_h + 1]
        b = getattr(m2, fld)[:cut_h + 1]
        np.testing.assert_allclose(a, b, rtol=0.0, atol=0.0, equal_nan=True, err_msg=f"Leakage in {fld}")


def test_simulation_future_scramble_bit_identical():
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    start_h = p1.dev_start_idx + 100
    eval_end_h = start_h + 720  # 30 days
    cut_h = eval_end_h + 5      # scramble strictly after eval_end_h

    p1_sc = _scramble_future_1h(p1, cut_h)
    p5_sc = _scramble_future_5m(p5, (cut_h + 1) * 12)

    m1 = compute_micro_features(p1)
    m2 = compute_micro_features(p1_sc)

    cfg = SimConfig(
        tier="A",
        architecture="1v1",
        formation_method="cluster_coint",
        use_kalman=True,
        veto_spot_breakout=0.10,
        circuit_breaker_csd=True,
    )
    t1, ts1, eq1, _ = run_simulation(p1, p5, m1, cfg, eval_start_h=start_h, eval_end_h=eval_end_h)
    t2, ts2, eq2, _ = run_simulation(p1_sc, p5_sc, m2, cfg, eval_start_h=start_h, eval_end_h=eval_end_h)

    np.testing.assert_array_equal(ts1, ts2)
    np.testing.assert_allclose(eq1, eq2, rtol=0.0, atol=0.0)
    assert len(t1) == len(t2)
    if len(t1) > 0:
        assert t1.equals(t2)
