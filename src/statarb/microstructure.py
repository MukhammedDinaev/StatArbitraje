"""Strictly causal 1h microstructure & structural-break features from our 3 ClickHouse tables.

Inputs: Panel1H (derived ONLY from binance.futures_klines, binance.spot_klines, binance.futures_metrics).
Every feature at hour `h` depends ONLY on bars `<= h` (zero look-ahead).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numba import njit

from statarb.data_loader import Panel1H


@njit(cache=True)
def _rolling_sum_2d(arr: np.ndarray, win: int) -> np.ndarray:
    t_len, n_sym = arr.shape
    out = np.full((t_len, n_sym), np.nan, dtype=np.float32)
    for j in range(n_sym):
        acc = 0.0
        cnt = 0
        for i in range(t_len):
            v = arr[i, j]
            if np.isfinite(v):
                acc += v
                cnt += 1
            if i >= win:
                old = arr[i - win, j]
                if np.isfinite(old):
                    acc -= old
                    cnt -= 1
            if cnt >= max(1, win // 2):
                out[i, j] = acc
    return out


@njit(cache=True)
def _rolling_mean_std_2d(arr: np.ndarray, win: int, min_periods: int) -> tuple[np.ndarray, np.ndarray]:
    t_len, n_sym = arr.shape
    mean_out = np.full((t_len, n_sym), np.nan, dtype=np.float32)
    std_out = np.full((t_len, n_sym), np.nan, dtype=np.float32)
    for j in range(n_sym):
        s1 = 0.0
        s2 = 0.0
        cnt = 0
        for i in range(t_len):
            v = arr[i, j]
            if np.isfinite(v):
                s1 += v
                s2 += v * v
                cnt += 1
            if i >= win:
                old = arr[i - win, j]
                if np.isfinite(old):
                    s1 -= old
                    s2 -= old * old
                    cnt -= 1
            if cnt >= min_periods:
                mu = s1 / cnt
                var = s2 / cnt - mu * mu
                if var < 0.0:
                    var = 0.0
                mean_out[i, j] = mu
                std_out[i, j] = np.sqrt(var)
    return mean_out, std_out


@dataclass
class MicroFeatures1H:
    """Precomputed strictly causal 1h microstructure tensors [T_1h, N_sym]."""
    log_close: np.ndarray           # log(perp_close)
    ret_1h: np.ndarray              # 1h log return
    perp_imb_4h: np.ndarray         # 4h perp taker imbalance in [-1, 1]
    spot_imb_4h: np.ndarray         # 4h spot taker imbalance in [-1, 1]
    perp_minus_spot_imb_4h: np.ndarray  # perp_imb_4h - spot_imb_4h
    spot_vol_share_4h: np.ndarray   # spot_qv_4h / (spot_qv_4h + perp_qv_4h)
    basis_z_168h: np.ndarray        # 7d z-score of perp-spot basis
    funding_proxy_8h: np.ndarray    # Binance funding proxy from 8h TWAP basis_mean
    oi_chg_4h: np.ndarray           # 4h log change of oi_contracts
    oi_chg_12h: np.ndarray          # 12h log change of oi_contracts
    oi_z_4h: np.ndarray             # 7d z-score of oi_chg_4h
    ls_retail_z_168h: np.ndarray    # 7d z-score of log(ls_global_cnt)
    ls_top_z_168h: np.ndarray       # 7d z-score of log(ls_top_pos)
    whale_minus_retail_z: np.ndarray  # ls_top_z - ls_retail_z
    vol_shock_ratio: np.ndarray     # std_24h(ret) / std_336h(ret)
    csd_1h: np.ndarray              # [T_1h] cross-sectional dispersion of 1h returns across Tier B
    csd_p95: np.ndarray             # [T_1h] trailing 30d 95th percentile of csd_1h
    btc_ret_1h: np.ndarray          # [T_1h] BTC 1h log return
    btc_ret_4h: np.ndarray          # [T_1h] BTC 4h log return


def compute_micro_features(panel: Panel1H) -> MicroFeatures1H:
    """Compute all causal 1h microstructure features from Panel1H."""
    t_len, n_sym = panel.close.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        log_close = np.where(panel.close > 0, np.log(panel.close.astype(np.float64)), np.nan)

    ret_1h = np.full((t_len, n_sym), np.nan, dtype=np.float32)
    ret_1h[1:] = (log_close[1:] - log_close[:-1]).astype(np.float32)
    # Clip extreme single-bar data glitches only for vol estimators? No, keep honest ret_1h!

    # Taker flow deltas (strictly from klines: 2*tb_qv - qv)
    perp_delta = (2.0 * panel.tb_qv.astype(np.float64) - panel.qv.astype(np.float64)).astype(np.float32)
    spot_delta = (2.0 * panel.spot_tb_qv.astype(np.float64) - panel.spot_qv.astype(np.float64)).astype(np.float32)

    p_d4 = _rolling_sum_2d(perp_delta, 4)
    p_q4 = _rolling_sum_2d(panel.qv, 4)
    s_d4 = _rolling_sum_2d(spot_delta, 4)
    s_q4 = _rolling_sum_2d(panel.spot_qv, 4)

    with np.errstate(divide="ignore", invalid="ignore"):
        perp_imb_4h = np.where(p_q4 > 1e3, p_d4 / p_q4, np.nan).astype(np.float32)
        spot_imb_4h = np.where(s_q4 > 1e3, s_d4 / s_q4, np.nan).astype(np.float32)
        perp_minus_spot_imb_4h = (perp_imb_4h - spot_imb_4h).astype(np.float32)
        tot_q4 = p_q4 + np.where(np.isfinite(s_q4), s_q4, 0.0)
        spot_vol_share_4h = np.where(tot_q4 > 1e3, s_q4 / tot_q4, np.nan).astype(np.float32)

    # Basis z-score (7d = 168h) & Binance 8h funding proxy
    b_mu, b_sd = _rolling_mean_std_2d(panel.basis_last, 168, 48)
    with np.errstate(divide="ignore", invalid="ignore"):
        basis_z_168h = np.where(b_sd > 1e-6, (panel.basis_last - b_mu) / b_sd, 0.0).astype(np.float32)

    # Exact Binance funding formula proxy (clamped to Binance's ±2% funding cap against delist squeezes)
    b8_sum = _rolling_sum_2d(panel.basis_mean, 8)
    b8_mean = (b8_sum / 8.0).astype(np.float64)
    funding_proxy_8h = np.clip(b8_mean + np.clip(0.0001 - b8_mean, -0.0005, 0.0005), -0.02, 0.02).astype(np.float32)

    # OI changes (in contracts, price-independent!)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_oi = np.where(panel.oi_contracts > 0, np.log(panel.oi_contracts.astype(np.float64)), np.nan)
    oi_chg_4h = np.full((t_len, n_sym), np.nan, dtype=np.float32)
    oi_chg_12h = np.full((t_len, n_sym), np.nan, dtype=np.float32)
    oi_chg_4h[4:] = (log_oi[4:] - log_oi[:-4]).astype(np.float32)
    oi_chg_12h[12:] = (log_oi[12:] - log_oi[:-12]).astype(np.float32)
    oi_mu, oi_sd = _rolling_mean_std_2d(oi_chg_4h, 168, 48)
    with np.errstate(divide="ignore", invalid="ignore"):
        oi_z_4h = np.where(oi_sd > 1e-5, (oi_chg_4h - oi_mu) / oi_sd, 0.0).astype(np.float32)

    # L/S positioning z-scores (7d = 168h)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ls_g = np.where(panel.ls_global_cnt > 0, np.log(panel.ls_global_cnt.astype(np.float64)), np.nan).astype(np.float32)
        log_ls_t = np.where(panel.ls_top_pos > 0, np.log(panel.ls_top_pos.astype(np.float64)), np.nan).astype(np.float32)
    lg_mu, lg_sd = _rolling_mean_std_2d(log_ls_g, 168, 48)
    lt_mu, lt_sd = _rolling_mean_std_2d(log_ls_t, 168, 48)
    with np.errstate(divide="ignore", invalid="ignore"):
        ls_retail_z_168h = np.where(lg_sd > 1e-5, (log_ls_g - lg_mu) / lg_sd, 0.0).astype(np.float32)
        ls_top_z_168h = np.where(lt_sd > 1e-5, (log_ls_t - lt_mu) / lt_sd, 0.0).astype(np.float32)
    whale_minus_retail_z = (ls_top_z_168h - ls_retail_z_168h).astype(np.float32)

    # Volatility shock ratio: std_24h / std_336h
    _, vol_24h = _rolling_mean_std_2d(ret_1h, 24, 16)
    _, vol_336h = _rolling_mean_std_2d(ret_1h, 336, 120)
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_shock_ratio = np.where(vol_336h > 1e-6, vol_24h / vol_336h, 1.0).astype(np.float32)

    # Cross-sectional dispersion (CSD) across active Tier B coins + causal trailing 30d P95
    csd_1h = np.full(t_len, np.nan, dtype=np.float32)
    for i in range(t_len):
        mask = panel.in_tier_b[i] & np.isfinite(ret_1h[i])
        if mask.sum() >= 10:
            csd_1h[i] = float(np.std(ret_1h[i, mask]))

    csd_p95 = np.full(t_len, np.nan, dtype=np.float32)
    for i in range(48, t_len):
        win = csd_1h[max(0, i - 720):i + 1]
        win = win[np.isfinite(win)]
        if len(win) >= 48:
            csd_p95[i] = float(np.percentile(win, 95))

    btc_i = panel.sym_to_idx["BTCUSDT"]
    btc_ret_1h = ret_1h[:, btc_i].copy()
    btc_ret_4h = np.full(t_len, np.nan, dtype=np.float32)
    btc_ret_4h[4:] = (log_close[4:, btc_i] - log_close[:-4, btc_i]).astype(np.float32)

    return MicroFeatures1H(
        log_close=log_close.astype(np.float64),
        ret_1h=ret_1h,
        perp_imb_4h=perp_imb_4h,
        spot_imb_4h=spot_imb_4h,
        perp_minus_spot_imb_4h=perp_minus_spot_imb_4h,
        spot_vol_share_4h=spot_vol_share_4h,
        basis_z_168h=basis_z_168h,
        funding_proxy_8h=funding_proxy_8h,
        oi_chg_4h=oi_chg_4h,
        oi_chg_12h=oi_chg_12h,
        oi_z_4h=oi_z_4h,
        ls_retail_z_168h=ls_retail_z_168h,
        ls_top_z_168h=ls_top_z_168h,
        whale_minus_retail_z=whale_minus_retail_z,
        vol_shock_ratio=vol_shock_ratio,
        csd_1h=csd_1h,
        csd_p95=csd_p95,
        btc_ret_1h=btc_ret_1h,
        btc_ret_4h=btc_ret_4h,
    )
