"""Causal pair & peer-twin formation engines.

All formation routines consume ONLY historical windows `[t - W, t]` (inclusive of closed bar `t`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import networkx as nx

from statarb.spread import (
    fast_adf_ou,
    fast_hurst_ghe,
    inv_vol_beta,
    mad_scale,
    ols_beta,
    tls_beta,
)


@dataclass
class PairSpec:
    """A single causal pair (1-vs-1 or Synthetic Peer-Twin 1-vs-K)."""
    leg_a: int                  # primary asset index
    legs_b: tuple[int, ...]     # partner index (len=1 for 1-vs-1, len=2..3 for Peer-Twin)
    weights_b: tuple[float, ...]  # positive relative weights summing to 1.0 across legs_b
    beta: float                 # hedge ratio: S = log(P_a) - beta * sum(w_j * log(P_{b_j}))
    alpha: float                # formation median/mean level
    sigma: float                # robust MAD spread scale on formation window
    half_life: float            # OU half-life in hours
    adf_t: float
    hurst: float
    vr_12: float
    zero_crossings: int
    corr_resid: float           # correlation of residualized returns (or raw)
    beta_btc_a: float
    beta_btc_b: float           # weighted BTC beta of B leg(s)
    residual_btc_beta: float    # beta_btc_a - beta * beta_btc_b
    r_obs: float                # formation innovation variance (for Kalman R)
    score: float                # ranking quality score


def compute_btc_betas_and_residuals(
    log_prices: np.ndarray,
    active_idx: np.ndarray,
    btc_idx: int,
    n_pca: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal rolling BTC betas and residualized returns on formation window.

    log_prices: shape [W, N_all]
    Returns:
      betas_btc: shape [len(active_idx)]
      raw_rets: shape [W-1, len(active_idx)]
      resid_rets: shape [W-1, len(active_idx)]
    """
    lp = log_prices[:, active_idx].astype(np.float64)
    raw_rets = np.diff(lp, axis=0)
    raw_rets = np.nan_to_num(raw_rets, nan=0.0, posinf=0.0, neginf=0.0)

    btc_lp = log_prices[:, btc_idx].astype(np.float64)
    btc_ret = np.diff(btc_lp)
    btc_ret = np.nan_to_num(btc_ret, nan=0.0, posinf=0.0, neginf=0.0)

    vb = float(np.var(btc_ret))
    mb = float(np.mean(btc_ret))
    bc = btc_ret - mb
    rm = raw_rets - np.mean(raw_rets, axis=0, keepdims=True)

    if vb > 1e-14:
        betas_btc = (bc @ rm) / (len(bc) * vb)
    else:
        betas_btc = np.ones(len(active_idx), dtype=np.float64)

    resid = raw_rets - np.outer(btc_ret, betas_btc)

    if n_pca > 0 and resid.shape[1] > n_pca + 2:
        # Causal SVD on standardized residuals strictly inside formation window
        stds = np.std(resid, axis=0, keepdims=True)
        stds = np.where(stds < 1e-10, 1.0, stds)
        z_res = (resid - np.mean(resid, axis=0, keepdims=True)) / stds
        u, s, vt = np.linalg.svd(z_res, full_matrices=False)
        k = min(n_pca, vt.shape[0])
        factors = u[:, :k] * s[:k]  # [W-1, k]
        # Regress raw resid onto these k factors
        coef, _, _, _ = np.linalg.lstsq(factors, resid, rcond=None)
        resid = resid - factors @ coef

    return betas_btc, raw_rets, resid


def louvain_clusters_from_corr(corr_mat: np.ndarray, min_corr: float = 0.15) -> np.ndarray:
    """Cluster active symbols using Louvain community detection on correlation graph."""
    n = corr_mat.shape[0]
    G = nx.Graph()
    for i in range(n):
        G.add_node(i)
    for i in range(n):
        for j in range(i + 1, n):
            c = float(corr_mat[i, j])
            if np.isfinite(c) and c >= min_corr:
                # Edge weight emphasizes tighter correlation
                G.add_edge(i, j, weight=c)
    comms = nx.community.louvain_communities(G, weight="weight", resolution=1.0, seed=42)
    labels = np.full(n, -1, dtype=np.int32)
    for cid, members in enumerate(comms):
        for m in members:
            labels[m] = cid
    return labels


def form_pairs_1v1(
    log_prices_win: np.ndarray,
    active_idx: np.ndarray,
    btc_idx: int,
    *,
    method: str = "cluster_coint",   # "cluster_coint" | "knn_coint" | "all_coint" | "distance"
    hedge_mode: str = "tls",         # "tls" | "ols" | "inv_vol" | "unit"
    use_btc_resid: bool = True,
    n_pca: int = 0,
    knn_k: int = 8,
    min_corr: float = 0.25,
    adf_max: float = -2.86,          # ~5% critical value for N~336-720
    hl_min: float = 4.0,
    hl_max: float = 48.0,
    hurst_max: float = 0.45,
    vr_max: float = 0.95,
    zc_min: int = 6,
    beta_bounds: tuple[float, float] = (0.35, 2.85),
    max_btc_beta_gap: float = 0.65,
    max_pairs: int = 120,
    exclude_btc_as_leg: bool = False,
) -> list[PairSpec]:
    """Form ranked, strictly causal 1-vs-1 pairs on formation window `log_prices_win [W, N_all]`."""
    if exclude_btc_as_leg:
        active_idx = active_idx[active_idx != btc_idx]
    n_act = len(active_idx)
    if n_act < 4:
        return []

    # Require >= 98% valid prices inside formation window
    sub_lp = log_prices_win[:, active_idx].astype(np.float64)
    valid_col = np.isfinite(sub_lp).mean(axis=0) >= 0.98
    active_idx = active_idx[valid_col]
    sub_lp = sub_lp[:, valid_col]
    n_act = len(active_idx)
    if n_act < 4:
        return []

    # Forward-fill tiny 1-2 bar gaps inside formation window only
    for j in range(n_act):
        col = sub_lp[:, j]
        if not np.all(np.isfinite(col)):
            mask = np.isfinite(col)
            idx_v = np.where(mask, np.arange(len(col)), 0)
            np.maximum.accumulate(idx_v, out=idx_v)
            col = col[idx_v]
            if not np.isfinite(col[0]):
                first_ok = int(np.flatnonzero(np.isfinite(col))[0])
                col[:first_ok] = col[first_ok]
            sub_lp[:, j] = col

    betas_btc, raw_rets, resid_rets = compute_btc_betas_and_residuals(
        log_prices_win, active_idx, btc_idx, n_pca=n_pca
    )
    ret_for_corr = resid_rets if use_btc_resid else raw_rets
    corr_mat = np.corrcoef(ret_for_corr, rowvar=False)
    corr_mat = np.nan_to_num(corr_mat, nan=0.0)
    np.fill_diagonal(corr_mat, -1.0)

    # Candidate pairs generation according to method
    cand_edges: list[tuple[int, int, float]] = []
    if method == "cluster_coint":
        labels = louvain_clusters_from_corr(corr_mat, min_corr=max(0.10, min_corr * 0.6))
        for i in range(n_act):
            # Also keep top knn_k neighbors inside same cluster
            same_c = np.where(labels == labels[i])[0]
            same_c = same_c[same_c > i]
            for j in same_c:
                c_val = float(corr_mat[i, j])
                if c_val >= min_corr:
                    cand_edges.append((i, int(j), c_val))
    elif method == "knn_coint":
        seen = set()
        for i in range(n_act):
            order = np.argsort(corr_mat[i])[::-1][:knn_k]
            for j in order:
                c_val = float(corr_mat[i, j])
                if c_val < min_corr:
                    break
                a, b = (i, int(j)) if i < j else (int(j), i)
                if (a, b) not in seen:
                    seen.add((a, b))
                    cand_edges.append((a, b, c_val))
    elif method == "all_coint":
        for i in range(n_act):
            for j in range(i + 1, n_act):
                c_val = float(corr_mat[i, j])
                if c_val >= min_corr:
                    cand_edges.append((i, j, c_val))
    elif method == "distance":
        # Classic GGR distance on normalized cumulative returns
        norm_p = sub_lp - sub_lp[0:1, :]
        # Top-K closest pairs by SSD
        dists = []
        for i in range(n_act):
            for j in range(i + 1, n_act):
                ssd = float(np.mean((norm_p[:, i] - norm_p[:, j]) ** 2))
                dists.append((ssd, i, j, float(corr_mat[i, j])))
        dists.sort(key=lambda x: x[0])
        for _, i, j, c_val in dists[:max_pairs * 2]:
            cand_edges.append((i, j, c_val))
    else:
        raise ValueError(f"Unknown pair formation method: {method}")

    pairs: list[PairSpec] = []
    b_lo, b_hi = beta_bounds

    for i, j, c_val in cand_edges:
        ya = sub_lp[:, i]
        xb = sub_lp[:, j]

        if hedge_mode == "tls":
            beta = float(tls_beta(xb, ya))
        elif hedge_mode == "ols":
            beta = float(ols_beta(xb, ya))
        elif hedge_mode == "inv_vol":
            beta = float(inv_vol_beta(raw_rets[:, j], raw_rets[:, i]))
        elif hedge_mode == "unit":
            beta = 1.0
        else:
            raise ValueError(f"Unknown hedge_mode: {hedge_mode}")

        if not (b_lo <= beta <= b_hi):
            continue

        res_btc_beta = float(betas_btc[i] - beta * betas_btc[j])
        if max_btc_beta_gap > 0 and abs(res_btc_beta) > max_btc_beta_gap:
            continue

        spread = ya - beta * xb
        alpha, sigma = mad_scale(spread)
        if sigma < 1e-4:
            continue

        adf_t, hl, vr_12, zc = fast_adf_ou(spread)
        if method != "distance":
            if adf_t > adf_max:
                continue
            if not (hl_min <= hl <= hl_max):
                continue
            if vr_12 > vr_max:
                continue
            if zc < zc_min:
                continue
            hurst = float(fast_hurst_ghe(spread))
            if hurst > hurst_max:
                continue
        else:
            hurst = float(fast_hurst_ghe(spread))

        # Innovation variance for Kalman R
        r_obs = float(np.var(np.diff(spread)))
        r_obs = max(r_obs, 1e-8)

        # Quality score favors stronger stationarity (more negative adf_t), higher corr, lower Hurst, moderate HL
        score = (-adf_t) * (0.5 + max(0.0, c_val)) * max(0.1, 0.55 - hurst) / math.sqrt(max(hl, 4.0))

        pairs.append(
            PairSpec(
                leg_a=int(active_idx[i]),
                legs_b=(int(active_idx[j]),),
                weights_b=(1.0,),
                beta=beta,
                alpha=float(alpha),
                sigma=float(sigma),
                half_life=float(hl),
                adf_t=float(adf_t),
                hurst=float(hurst),
                vr_12=float(vr_12),
                zero_crossings=int(zc),
                corr_resid=float(c_val),
                beta_btc_a=float(betas_btc[i]),
                beta_btc_b=float(betas_btc[j]),
                residual_btc_beta=res_btc_beta,
                r_obs=r_obs,
                score=float(score),
            )
        )

    pairs.sort(key=lambda p: p.score, reverse=True)
    return pairs[:max_pairs]


def form_pairs_peer_twin(
    log_prices_win: np.ndarray,
    active_idx: np.ndarray,
    btc_idx: int,
    *,
    k_peers: int = 3,
    use_btc_resid: bool = True,
    n_pca: int = 0,
    min_corr: float = 0.25,
    adf_max: float = -2.86,
    hl_min: float = 6.0,
    hl_max: float = 48.0,
    hurst_max: float = 0.45,
    vr_max: float = 0.95,
    zc_min: int = 6,
    beta_bounds: tuple[float, float] = (0.35, 2.85),
    max_btc_beta_gap: float = 0.65,
    max_pairs: int = 80,
) -> list[PairSpec]:
    """Form Synthetic Peer-Twin pairs: asset A vs weighted mini-basket of K=2..3 nearest causal peers.

    Weights across peers are inverse correlation distance `1 / d_{i,j}`, normalized to sum to 1.0,
    with TLS hedge ratio `beta` between log(P_A) and the synthetic twin index `sum(w_j * log(P_j))`.
    """
    active_idx = active_idx[active_idx != btc_idx]
    n_act = len(active_idx)
    if n_act < k_peers + 2:
        return []

    sub_lp = log_prices_win[:, active_idx].astype(np.float64)
    valid_col = np.isfinite(sub_lp).mean(axis=0) >= 0.98
    active_idx = active_idx[valid_col]
    sub_lp = sub_lp[:, valid_col]
    n_act = len(active_idx)
    if n_act < k_peers + 2:
        return []

    for j in range(n_act):
        col = sub_lp[:, j]
        if not np.all(np.isfinite(col)):
            mask = np.isfinite(col)
            idx_v = np.where(mask, np.arange(len(col)), 0)
            np.maximum.accumulate(idx_v, out=idx_v)
            col = col[idx_v]
            if not np.isfinite(col[0]):
                first_ok = int(np.flatnonzero(np.isfinite(col))[0])
                col[:first_ok] = col[first_ok]
            sub_lp[:, j] = col

    betas_btc, raw_rets, resid_rets = compute_btc_betas_and_residuals(
        log_prices_win, active_idx, btc_idx, n_pca=n_pca
    )
    ret_for_corr = resid_rets if use_btc_resid else raw_rets
    corr_mat = np.corrcoef(ret_for_corr, rowvar=False)
    corr_mat = np.nan_to_num(corr_mat, nan=0.0)
    np.fill_diagonal(corr_mat, -1.0)

    pairs: list[PairSpec] = []
    b_lo, b_hi = beta_bounds

    for i in range(n_act):
        order = np.argsort(corr_mat[i])[::-1]
        peers = [int(j) for j in order[:k_peers] if corr_mat[i, j] >= min_corr]
        if len(peers) < 2:
            continue
        corrs = np.array([float(corr_mat[i, j]) for j in peers], dtype=np.float64)
        dists = np.sqrt(np.maximum(1e-6, 2.0 * (1.0 - np.clip(corrs, -1.0, 0.9999))))
        w = (1.0 / dists)
        w /= w.sum()

        ya = sub_lp[:, i]
        xb = sub_lp[:, peers] @ w
        beta = float(tls_beta(xb, ya))
        if not (b_lo <= beta <= b_hi):
            continue

        beta_btc_b = float(np.dot(w, betas_btc[peers]))
        res_btc_beta = float(betas_btc[i] - beta * beta_btc_b)
        if max_btc_beta_gap > 0 and abs(res_btc_beta) > max_btc_beta_gap:
            continue

        spread = ya - beta * xb
        alpha, sigma = mad_scale(spread)
        if sigma < 1e-4:
            continue

        adf_t, hl, vr_12, zc = fast_adf_ou(spread)
        if adf_t > adf_max or not (hl_min <= hl <= hl_max) or vr_12 > vr_max or zc < zc_min:
            continue
        hurst = float(fast_hurst_ghe(spread))
        if hurst > hurst_max:
            continue

        r_obs = max(float(np.var(np.diff(spread))), 1e-8)
        avg_c = float(np.dot(w, corrs))
        score = (-adf_t) * (0.5 + max(0.0, avg_c)) * max(0.1, 0.55 - hurst) / math.sqrt(max(hl, 4.0))

        pairs.append(
            PairSpec(
                leg_a=int(active_idx[i]),
                legs_b=tuple(int(active_idx[j]) for j in peers),
                weights_b=tuple(float(x) for x in w),
                beta=beta,
                alpha=float(alpha),
                sigma=float(sigma),
                half_life=float(hl),
                adf_t=float(adf_t),
                hurst=float(hurst),
                vr_12=float(vr_12),
                zero_crossings=int(zc),
                corr_resid=avg_c,
                beta_btc_a=float(betas_btc[i]),
                beta_btc_b=beta_btc_b,
                residual_btc_beta=res_btc_beta,
                r_obs=r_obs,
                score=float(score),
            )
        )

    pairs.sort(key=lambda p: p.score, reverse=True)
    return pairs[:max_pairs]
