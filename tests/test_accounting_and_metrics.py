"""Unit tests for OU half-life, Hurst, ADF, Newey-West Sharpe, DSR, and fee accounting."""
from __future__ import annotations

import math
import numpy as np
import pytest

from statarb.spread import fast_adf_ou, fast_hurst_ghe
from statarb.validation import deflated_sharpe_ratio, newey_west_sharpe, profit_factor


def test_ou_process_recovered_accurately():
    rng = np.random.default_rng(1234)
    n = 720
    true_hl = 16.0
    phi = math.exp(-math.log(2.0) / true_hl)
    s = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        s[i] = phi * s[i - 1] + rng.normal(0.0, 0.01)

    adf_t, hl, vr24, zc = fast_adf_ou(s)
    h = fast_hurst_ghe(s)
    assert adf_t < -3.0, f"Expected stationary ADF t < -3, got {adf_t}"
    assert 8.0 < hl < 32.0, f"Expected HL near 16h, got {hl}"
    assert vr24 < 0.85, f"Expected VR(24) < 0.85 for HL=16h OU, got {vr24}"
    assert h < 0.42, f"Expected Hurst < 0.42 for OU, got {h}"
    assert zc >= 10


def test_random_walk_rejected_by_stationarity_filters():
    rng = np.random.default_rng(42)
    rw = np.cumsum(rng.normal(0.0, 0.01, 720))
    adf_t, hl, vr12, _ = fast_adf_ou(rw)
    h = fast_hurst_ghe(rw)
    assert adf_t > -2.86 or h > 0.42


def test_dsr_penalizes_multiple_testing():
    rng = np.random.default_rng(7)
    r = rng.normal(0.001, 0.01, 600)
    dsr_1 = deflated_sharpe_ratio(r, n_trials=1)
    dsr_50 = deflated_sharpe_ratio(r, n_trials=50)
    dsr_500 = deflated_sharpe_ratio(r, n_trials=500)
    assert dsr_1 > dsr_50 > dsr_500


def test_newey_west_sharpe_and_pf():
    r = np.array([0.01, -0.005, 0.02, -0.005, 0.01] * 20)
    sr = newey_west_sharpe(r)
    assert sr > 0
    assert abs(profit_factor(np.array([2.0, -1.0, 1.0, -0.5])) - 2.0) < 1e-9
