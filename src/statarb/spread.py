"""Spread construction, hedge-ratio estimation, stationarity tests, and robust scaling.

All functions operate strictly on historical windows (no look-ahead).
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit


@njit(cache=True)
def tls_beta(x: np.ndarray, y: np.ndarray) -> float:
    """Symmetric orthogonal regression (Total Least Squares) slope for y ~ beta * x."""
    n = len(x)
    if n < 5:
        return 1.0
    mx = 0.0
    my = 0.0
    for i in range(n):
        mx += x[i]
        my += y[i]
    mx /= n
    my /= n
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    for i in range(n):
        dx = x[i] - mx
        dy = y[i] - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    if abs(sxy) < 1e-15:
        return 1.0
    diff = syy - sxx
    beta = (diff + math.sqrt(diff * diff + 4.0 * sxy * sxy)) / (2.0 * sxy)
    return beta


@njit(cache=True)
def ols_beta(x: np.ndarray, y: np.ndarray) -> float:
    """Standard OLS slope for y ~ alpha + beta * x."""
    n = len(x)
    if n < 5:
        return 1.0
    mx = 0.0
    my = 0.0
    for i in range(n):
        mx += x[i]
        my += y[i]
    mx /= n
    my /= n
    sxx = 0.0
    sxy = 0.0
    for i in range(n):
        dx = x[i] - mx
        dy = y[i] - my
        sxx += dx * dx
        sxy += dx * dy
    if sxx < 1e-15:
        return 1.0
    return sxy / sxx


@njit(cache=True)
def inv_vol_beta(ret_x: np.ndarray, ret_y: np.ndarray) -> float:
    """Inverse-volatility scaling ratio sigma_y / sigma_x."""
    sx = np.std(ret_x)
    sy = np.std(ret_y)
    if sx < 1e-12 or sy < 1e-12:
        return 1.0
    return sy / sx


@njit(cache=True)
def mad_scale(arr: np.ndarray) -> tuple[float, float]:
    """Robust location (median) and scale (1.4826 * MAD) immune to fat-tail volatility ghosting."""
    med = np.median(arr)
    abs_dev = np.empty(len(arr), dtype=np.float64)
    for i in range(len(arr)):
        abs_dev[i] = abs(arr[i] - med)
    mad = np.median(abs_dev)
    sigma = 1.4826 * mad
    if sigma < 1e-12:
        sigma = np.std(arr)
    return med, sigma


@njit(cache=True)
def fast_adf_ou(spread: np.ndarray) -> tuple[float, float, float, int]:
    """Fast ADF t-stat (lag=0, with constant), OU half-life (bars), Variance Ratio (q=12), zero-crossings.

    Returns (adf_t, half_life_bars, vr_12, zero_crossings).
    """
    n = len(spread)
    if n < 30:
        return 0.0, 9999.0, 2.0, 0

    # 1. AR(1) / DF regression: ds_t = c + gamma * s_{t-1} + eps_t
    m = n - 1
    sx = 0.0
    sy = 0.0
    for i in range(m):
        sx += spread[i]
        sy += spread[i + 1] - spread[i]
    mx = sx / m
    my = sy / m

    sxx = 0.0
    sxy = 0.0
    for i in range(m):
        dx = spread[i] - mx
        dy = (spread[i + 1] - spread[i]) - my
        sxx += dx * dx
        sxy += dx * dy

    if sxx < 1e-15:
        return 0.0, 9999.0, 2.0, 0

    gamma = sxy / sxx
    c = my - gamma * mx

    # Residual variance & t-stat of gamma
    sse = 0.0
    for i in range(m):
        pred = c + gamma * spread[i]
        err = (spread[i + 1] - spread[i]) - pred
        sse += err * err
    dof = m - 2
    if dof <= 0 or sse <= 1e-18:
        return 0.0, 9999.0, 2.0, 0
    se_gamma = math.sqrt((sse / dof) / sxx)
    adf_t = gamma / se_gamma if se_gamma > 1e-15 else 0.0

    # OU half-life from phi = 1 + gamma
    phi = 1.0 + gamma
    if 0.0 < phi < 0.9999:
        half_life = -math.log(2.0) / math.log(phi)
    else:
        half_life = 9999.0

    # Variance Ratio q = 24 bars (24 hours on 1h grid — appropriate for HL in [4h, 48h])
    q = 24
    if n > q + 10:
        d1 = np.empty(n - 1, dtype=np.float64)
        for i in range(n - 1):
            d1[i] = spread[i + 1] - spread[i]
        v1 = np.var(d1)
        dq = np.empty(n - q, dtype=np.float64)
        for i in range(n - q):
            dq[i] = spread[i + q] - spread[i]
        vq = np.var(dq)
        vr_12 = (vq / (q * v1)) if v1 > 1e-15 else 2.0
    else:
        vr_12 = 2.0

    # Zero-crossings around median
    med = np.median(spread)
    zc = 0
    prev_sign = 1 if spread[0] >= med else -1
    for i in range(1, n):
        cur_sign = 1 if spread[i] >= med else -1
        if cur_sign != prev_sign:
            zc += 1
            prev_sign = cur_sign

    return adf_t, half_life, vr_12, zc


@njit(cache=True)
def fast_hurst_ghe(spread: np.ndarray) -> float:
    """Generalized Hurst Exponent H(2) over lags [2, 4, 8, 16, 32, 64] via log-log slope."""
    n = len(spread)
    if n < 100:
        return 0.5
    lags = np.array([2, 4, 8, 16, 32, 64], dtype=np.int64)
    lx = np.empty(6, dtype=np.float64)
    ly = np.empty(6, dtype=np.float64)
    cnt = 0
    for k in range(6):
        lag = lags[k]
        if lag >= n // 3:
            continue
        acc = 0.0
        m = n - lag
        for i in range(m):
            d = spread[i + lag] - spread[i]
            acc += d * d
        mean_sq = acc / m
        if mean_sq > 1e-18:
            lx[cnt] = math.log(float(lag))
            ly[cnt] = 0.5 * math.log(mean_sq)
            cnt += 1
    if cnt < 3:
        return 0.5
    mx = 0.0
    my = 0.0
    for i in range(cnt):
        mx += lx[i]
        my += ly[i]
    mx /= cnt
    my /= cnt
    sxx = 0.0
    sxy = 0.0
    for i in range(cnt):
        dx = lx[i] - mx
        dy = ly[i] - my
        sxx += dx * dx
        sxy += dx * dy
    return sxy / sxx if sxx > 1e-15 else 0.5


@njit(cache=True)
def kalman_step_1d(
    y: float,
    x: float,
    beta: float,
    alpha: float,
    p_var: float,
    q_beta: float,
    r_obs: float,
    freeze: bool,
    beta_min: float = 0.25,
    beta_max: float = 4.0,
) -> tuple[float, float, float, float]:
    """Single causal step of constrained 1D Kalman filter (fixed alpha, adapting beta only).

    When `freeze=True` (an active trade is open), Q is forced to 0 and state is NOT updated,
    preventing Kalman over-adaptation from absorbing an open divergence or disguising a loss.

    Returns (innovation, pred_var, new_beta, new_p_var).
    """
    pred = alpha + beta * x
    innov = y - pred
    p_pred = p_var if freeze else (p_var + q_beta)
    s_var = x * x * p_pred + r_obs
    if freeze or s_var <= 1e-15:
        return innov, max(s_var, r_obs), beta, p_var
    k_gain = (p_pred * x) / s_var
    new_beta = beta + k_gain * innov
    if new_beta < beta_min:
        new_beta = beta_min
    elif new_beta > beta_max:
        new_beta = beta_max
    new_p = (1.0 - k_gain * x) * p_pred
    if new_p < 1e-12:
        new_p = 1e-12
    return innov, s_var, new_beta, new_p
