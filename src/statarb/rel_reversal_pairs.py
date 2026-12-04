"""Track 2: Causal Peer-Matched Short-Horizon Relative Dislocation Pairs (1-vs-1 & Peer-Twin).

Instead of betting on 21-day price-level cointegration intercepts (which drift/break ~85% OOS in crypto),
this engine pairs each stretched coin A with its closest causally-correlated, BTC-beta-matched peer B
(or K=2..3 peer twin) and trades mean-reversion of acute short-horizon (4h-48h) relative dislocations,
with exact 5-minute execution, 5-minute MTM equity & DD tracking, anti-hub-coin graph matching,
and optional microstructure conditioning from futures_klines + spot_klines + futures_metrics.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from statarb.data_loader import Panel1H, Panel5M
from statarb.microstructure import MicroFeatures1H
from statarb.pairs import compute_btc_betas_and_residuals
from statarb.simulator import _build_funding_lookup


@dataclass
class RelRevConfig:
    # Universe & peer matching
    tier: str = "A"                    # "A" ($25M+) or "B" ($10M+)
    architecture: str = "1v1"          # "1v1" or "peer_twin"
    k_peers: int = 3                   # for peer_twin
    formation_days: int = 21           # trailing window for correlation & BTC beta
    rebalance_days: int = 3            # update peer graph every N days
    use_btc_resid_corr: bool = True    # match peers by BTC-residualized return correlation
    hedge_mode: str = "btc_beta"       # "btc_beta" | "inv_vol" | "unit"
    min_peer_corr: float = 0.25        # minimum residual correlation for valid peer
    max_btc_beta_gap: float = 0.50     # max |beta_btc(A) - beta_btc(B)|
    top_k_candidates_per_coin: int = 3 # consider top K correlated peers per stretched coin
    exclude_btc_as_leg: bool = True

    # Dislocation signal
    lookback_h: int = 12               # horizon L for relative return dislocation (4, 6, 12, 24, 48)
    vol_window_h: int = 336            # 14d rolling window for L-hour spread volatility
    z_entry: float = 2.8               # min |ret_spread| / sigma_L
    min_spread_pct: float = 0.04       # min raw relative dislocation (400 bps) to clear 24-40 bps fees!
    max_spread_pct: float = 0.60       # cap extreme anomalies / glitches
    direction_mode: str = "both"       # "both" | "pump_fade" (Short A / Long B) | "dump_fade" (Long A / Short B)
    calm_peer_max_z: float = 1.5       # peer B's own L-hour idiosyncratic |z| must be <= thr (0 = off)
    stretched_leg_min_z: float = 0.0   # >0: leg A itself must have |z_idio(A, L)| >= thr

    # Microstructure conditioning (strictly causal at hour `h`)
    min_oi_z_4h: float = -99.0         # > -90: require stretched leg oi_z_4h >= thr (leverage chase!)
    min_oi_chg_4h: float = -99.0       # > -90: require stretched leg oi_chg_4h >= thr (e.g. 0.05 = +5%)
    max_oi_chg_4h: float = 99.0        # < 90: cap oi_chg_4h
    max_oi_chg_4h_b: float = 99.0      # < 90: require hedge partner B OI calm/unwinding (e.g. <= 0.01)
    max_vol_shock_b: float = 99.0      # < 90: require hedge partner B calm vol (e.g. <= 1.15)
    min_basis_z: float = -99.0         # > -90: require signed basis_z diff >= thr
    max_basis_z_a: float = 99.0        # < 90: require perp discount z-score on pumped leg A (e.g. <= -0.8)
    max_basis_diff_bps: float = 9999.0 # < 9000: require signed (basis_a - basis_b) in bps <= thr (e.g. <= -5)
    min_basis_a_bps: float = -9999.0   # > -9000: floor against extreme delist/squeeze backwardation (e.g. >= -80)
    max_ls_top_z_a: float = 99.0       # < 90: require whales NOT crowding long / flipping short (e.g. <= -0.3)
    min_ret_4h_a_pct: float = -99.0    # > -90: require acute 4h blow-off move on stretched leg (e.g. >= 0.06)
    min_upper_wick_a: float = -1.0     # > 0: require 1h rejection wick on signal bar (e.g. >= 0.15)
    max_range_pos_72h_a: float = 99.0  # < 1.0: require pulled back off 72h extreme (e.g. <= 0.92)
    min_vol_climax_a: float = 0.0      # > 0: require 4h volume climax ratio >= thr (e.g. >= 3.0)
    min_perp_overshoot: float = -99.0  # > -90: require signed (perp_imb - spot_imb) on stretched leg >= thr
    max_spot_confirm: float = 99.0     # < 90: veto if signed spot_imb on stretched leg >= thr
    min_retail_crowd_z: float = -99.0  # > -90: require retail L/S aligned with stretch (or whale fade)
    max_vol_shock: float = 99.0        # < 90: veto if vol_shock_ratio >= thr
    min_vol_shock: float = 0.0         # > 0: require vol_shock_ratio >= thr
    require_pullback_1h: bool = False  # require 1h spread already turned back slightly (exhaustion confirmation!)
    min_ret_1h_turn_bps: float = 0.0   # >0: require last 1h spread moved against stretch by >= X bps
    max_funding_adverse_bps: float = 0.0 # >0: veto if 24h adverse basis-proxied funding > thr
    circuit_breaker_btc_1h: float = 0.0  # >0: skip entries when |BTC_1h| > thr
    min_btc_ret_4h: float = -99.0        # > -90: require BTC 4h log-return >= thr (e.g. 0.0 = non-dumping BTC)
    max_perp_minus_spot_a: float = 99.0  # < 90: require signed (perp_imb - spot_imb) on stretched leg <= thr
    partner_tier_a_only: bool = False  # require hedging partner B to be in liquid Tier A ($25M+)!
    partner_prefer_calm: bool = False  # among top-K correlated peers, prioritize calmest OI/vol partner B!

    # Exit & Risk Geometry (5m MTM!)
    tp_frac: float = 0.65              # full TP when spread reverts by tp_frac * |ret_spread_entry|
    sl_frac: float = 0.85              # stop-loss when spread widens further by sl_frac * |ret_spread_entry|
    tp1_frac: float = 0.0              # >0 (e.g. 0.35): close 50% at tp1_frac reversion & move stop to BE!
    be_buffer_bps: float = 5.0         # BE offset in bps above entry (covers partial fee)
    max_hold_h: int = 36               # time-stop in hours
    risk_per_trade_pct: float = 1.0    # 1R = 1% of deposit at SL
    max_pair_gross_notional: float = 0.40  # max gross notional of single pair (40% of equity)
    max_concurrent_pairs: int = 10
    max_pairs_per_coin: int = 1
    max_gross_leverage: float = 3.0
    cooldown_hours: int = 12

    # Execution & Costs
    fee_side_bps: float = 6.0          # 6 bps/side -> 24 bps round-trip (beta=1); 9 bps -> 36 bps stress
    extra_peer_slip_bps: float = 1.5
    delist_penalty_bps: float = 50.0
    entry_lag_5m: int = 0              # 0 = next 5m open; 1 = +5m delay stress test
    use_exact_funding: bool = False


@dataclass
class ActiveRelPos:
    pair_key: tuple
    leg_a: int
    legs_b: tuple[int, ...]
    weights_b: tuple[float, ...]
    side: int                          # +1 Long A / Short B; -1 Short A / Long B
    entry_t5: int
    entry_ts_ms: int
    entry_price_a: float
    entry_prices_b: tuple[float, ...]
    notional_a: float
    notionals_b: tuple[float, ...]
    beta: float
    init_spread_abs: float             # |ret_spread| at entry (in log-return units)
    tp_spread_gain: float              # target spread gain in log-return units
    sl_spread_loss: float              # stop spread loss in log-return units
    tp1_spread_gain: float             # partial TP1 gain (0 = off)
    z_entry: float
    sigma_entry: float
    fee_entry_eq: float
    est_exit_fee_eq: float
    max_exit_t5: int
    remaining_frac: float = 1.0
    realized_partial_eq: float = 0.0
    tp1_hit: bool = False
    be_armed: bool = False
    funding_acc_eq: float = 0.0
    last_valid_a: float = 0.0
    last_valid_b: tuple[float, ...] = ()


def _pos_spread_and_pnl(pos: ActiveRelPos, price_row: np.ndarray) -> tuple[float, float]:
    """Return (signed_spread_gain_log, exact_unrealized_pnl_frac) using last_valid fallback."""
    pa = float(price_row[pos.leg_a])
    if not (math.isfinite(pa) and pa > 0):
        pa = pos.last_valid_a
    else:
        pos.last_valid_a = pa
    ra = (pa / pos.entry_price_a) - 1.0
    log_ra = math.log(pa / pos.entry_price_a)

    pnl = pos.side * pos.notional_a * ra
    log_rb_w = 0.0
    new_lb = list(pos.last_valid_b)
    for idx_b, (j, p0, w, nb) in enumerate(zip(pos.legs_b, pos.entry_prices_b, pos.weights_b, pos.notionals_b)):
        pb = float(price_row[j])
        if not (math.isfinite(pb) and pb > 0):
            pb = new_lb[idx_b]
        else:
            new_lb[idx_b] = pb
        rb = (pb / p0) - 1.0
        pnl -= pos.side * nb * rb
        log_rb_w += w * math.log(pb / p0)
    pos.last_valid_b = tuple(new_lb)

    spread_gain = pos.side * (log_ra - pos.beta * log_rb_w)
    return spread_gain, pnl * pos.remaining_frac


def build_peer_graph_at_h(
    log_c: np.ndarray,
    h: int,
    w_hours: int,
    active_idx: np.ndarray,
    btc_idx: int,
    cfg: RelRevConfig,
) -> tuple[np.ndarray, dict[int, list[tuple[int, float, float]]]]:
    """Strictly causal peer graph at hour `h` using ONLY `[h - w_hours + 1, h]`.

    Returns:
      betas_btc_full: array[N_all] of causal BTC betas
      peers_map: dict[sym_a -> list of (sym_b, corr, beta_hedge)] sorted by corr desc
    """
    n_all = log_c.shape[1]
    betas_full = np.full(n_all, np.nan, dtype=np.float64)
    if cfg.exclude_btc_as_leg:
        active_idx = active_idx[active_idx != btc_idx]
    if len(active_idx) < 4:
        return betas_full, {}

    win_lp = log_c[h - w_hours + 1:h + 1]
    sub_lp = win_lp[:, active_idx]
    ok_col = np.isfinite(sub_lp).mean(axis=0) >= 0.96
    active_idx = active_idx[ok_col]
    if len(active_idx) < 4:
        return betas_full, {}

    betas_btc, raw_rets, resid_rets = compute_btc_betas_and_residuals(win_lp, active_idx, btc_idx, n_pca=0)
    betas_full[active_idx] = betas_btc

    ret_for_corr = resid_rets if cfg.use_btc_resid_corr else raw_rets
    corr_mat = np.corrcoef(ret_for_corr, rowvar=False)
    corr_mat = np.nan_to_num(corr_mat, nan=0.0)
    np.fill_diagonal(corr_mat, -1.0)
    vols = np.std(raw_rets, axis=0)

    peers_map: dict[int, list[tuple[int, float, float]]] = {}
    for i in range(len(active_idx)):
        sa = int(active_idx[i])
        order = np.argsort(corr_mat[i])[::-1]
        plist = []
        for j in order:
            c_val = float(corr_mat[i, j])
            if c_val < cfg.min_peer_corr:
                break
            sb = int(active_idx[j])
            if cfg.max_btc_beta_gap > 0 and abs(betas_btc[i] - betas_btc[j]) > cfg.max_btc_beta_gap:
                continue
            if cfg.hedge_mode == "btc_beta":
                if betas_btc[i] > 0.25 and betas_btc[j] > 0.25:
                    beta_h = float(np.clip(betas_btc[i] / betas_btc[j], 0.5, 2.0))
                else:
                    beta_h = 1.0
            elif cfg.hedge_mode == "inv_vol":
                beta_h = float(np.clip(vols[i] / max(vols[j], 1e-6), 0.5, 2.0))
            else:
                beta_h = 1.0
            plist.append((sb, c_val, beta_h))
            if len(plist) >= max(cfg.top_k_candidates_per_coin, cfg.k_peers + 2):
                break
        if plist:
            peers_map[sa] = plist
    return betas_full, peers_map


def run_rel_reversal_sim(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    micro: MicroFeatures1H,
    cfg: RelRevConfig,
    *,
    eval_start_h: int | None = None,
    eval_end_h: int | None = None,
    funding_df: Any | None = None,
    precomputed_graphs: dict[int, tuple[np.ndarray, dict]] | None = None,
    return_graphs: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict | None]:
    """Run strictly causal 5-minute executed simulation for Peer-Matched Relative Dislocation Pairs."""
    n_1h, n_sym = panel_1h.close.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]

    start_h = panel_1h.dev_start_idx if eval_start_h is None else eval_start_h
    end_h = n_1h - 1 if eval_end_h is None else min(eval_end_h, n_1h - 1)
    w_hours = cfg.formation_days * 24
    rebal_hours = cfg.rebalance_days * 24
    L = cfg.lookback_h
    assert start_h >= max(w_hours, cfg.vol_window_h + L)

    tier_mask = panel_1h.in_tier_a if cfg.tier.upper() == "A" else panel_1h.in_tier_b
    log_c = micro.log_close

    # Precompute strictly causal L-hour log returns: ret_L[h, j] = log_c[h, j] - log_c[h - L, j]
    ret_L = np.full((n_1h, n_sym), np.nan, dtype=np.float64)
    ret_L[L:] = log_c[L:] - log_c[:-L]
    ret_4h = np.full((n_1h, n_sym), np.nan, dtype=np.float64)
    ret_4h[4:] = log_c[4:] - log_c[:-4]

    # Precompute strictly causal 4h volume climax ratio (qv_4h / 7d mean 4h qv)
    qv_f = np.nan_to_num(panel_1h.qv.astype(np.float64), nan=0.0)
    cs_q = np.vstack([np.zeros((1, n_sym)), np.cumsum(qv_f, axis=0)])
    i_a = np.arange(n_1h)
    q4 = cs_q[i_a + 1] - cs_q[np.maximum(0, i_a - 3)]
    q168 = (cs_q[i_a + 1] - cs_q[np.maximum(0, i_a - 167)]) / np.maximum(1, np.minimum(i_a + 1, 168))[:, None] * 4.0
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_climax_4h = np.where(q168 > 1e3, q4 / q168, 1.0).astype(np.float32)

    # Precompute strictly causal upper wick ratio on 1h candle
    h1_hi = panel_1h.high.astype(np.float64)
    h1_lo = panel_1h.low.astype(np.float64)
    h1_op = panel_1h.open.astype(np.float64)
    h1_cl = panel_1h.close.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        upper_wick_1h = np.where(h1_hi > h1_lo, (h1_hi - np.maximum(h1_op, h1_cl)) / (h1_hi - h1_lo), 0.0).astype(np.float32)

    # Precompute strictly causal trailing 1h std per coin (scaled by sqrt(L) for fast vol estimate)
    # Using micro.ret_1h strictly <= h
    # We compute exact rolling 14d (336h) std of 1h returns -> vol_L_coin = std_1h * sqrt(L)
    r1 = micro.ret_1h.astype(np.float64)
    cs1 = np.vstack([np.zeros((1, n_sym)), np.cumsum(np.nan_to_num(r1, nan=0.0), axis=0)])
    cs2 = np.vstack([np.zeros((1, n_sym)), np.cumsum(np.nan_to_num(r1 * r1, nan=0.0), axis=0)])
    csc = np.vstack([np.zeros((1, n_sym)), np.cumsum(np.isfinite(r1).astype(np.int32), axis=0)])
    vw = cfg.vol_window_h
    idx_arr = np.arange(n_1h)
    lo_arr = np.maximum(0, idx_arr - vw + 1)
    cnt_w = csc[idx_arr + 1] - csc[lo_arr]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu_w = np.where(cnt_w >= vw // 2, (cs1[idx_arr + 1] - cs1[lo_arr]) / cnt_w, np.nan)
        var_w = np.where(cnt_w >= vw // 2, (cs2[idx_arr + 1] - cs2[lo_arr]) / cnt_w - mu_w * mu_w, np.nan)
        std_1h = np.sqrt(np.maximum(var_w, 1e-12))
    vol_L_coin = std_1h * math.sqrt(float(L))

    funding_mat = None
    funding_cutoff_ms = int(pd.Timestamp("2026-10-01 00:00:00", tz="UTC").value // 10**6)
    if cfg.use_exact_funding and funding_df is not None:
        funding_mat = _build_funding_lookup(funding_df, panel_1h.symbols, panel_1h.ts_ms)

    start_t5 = start_h * 12
    end_t5 = min(len(panel_5m.ts_ms), (end_h + 1) * 12)
    eq_5m = np.full(end_t5 - start_t5, 1.0, dtype=np.float64)

    realized_eq = 1.0
    active_positions: dict[tuple, ActiveRelPos] = {}
    coin_usage: dict[int, int] = {}
    cooldown_until_h: dict[int, int] = {}  # per primary coin cooldown
    betas_btc_cur = np.full(n_sym, 1.0, dtype=np.float64)
    peers_map: dict[int, list[tuple[int, float, float]]] = {}
    graphs_cache: dict[int, tuple[np.ndarray, dict]] = {} if return_graphs else {}
    trades: list[dict[str, Any]] = []

    def _inc_coin(pos: ActiveRelPos, delta: int) -> None:
        coin_usage[pos.leg_a] = coin_usage.get(pos.leg_a, 0) + delta
        for b in pos.legs_b:
            coin_usage[b] = coin_usage.get(b, 0) + delta

    def _eff_fee_side(n_b: int) -> float:
        return (cfg.fee_side_bps + max(0, n_b - 1) * cfg.extra_peer_slip_bps) * 1e-4

    def _close_pos(pos: ActiveRelPos, exit_t5: int, exit_row: np.ndarray, reason: str, extra_pen_bps: float = 0.0) -> None:
        nonlocal realized_eq
        _, raw_pnl = _pos_spread_and_pnl(pos, exit_row)
        fee_side = _eff_fee_side(len(pos.legs_b)) + extra_pen_bps * 1e-4
        gross_rem = (pos.notional_a + sum(pos.notionals_b)) * pos.remaining_frac
        exit_fee = fee_side * gross_rem
        net_leg = raw_pnl - exit_fee
        total_net = pos.realized_partial_eq + net_leg - pos.fee_entry_eq + pos.funding_acc_eq
        realized_eq += net_leg

        denom = max(pos.notional_a, 1e-9)
        total_fees = pos.fee_entry_eq + exit_fee + (pos.est_exit_fee_eq * (1.0 - pos.remaining_frac))
        total_gross = total_net + total_fees - pos.funding_acc_eq

        trades.append({
            "pair": f"{panel_1h.symbols[pos.leg_a]}/{'+'.join(panel_1h.symbols[b] for b in pos.legs_b)}",
            "leg_a": panel_1h.symbols[pos.leg_a],
            "legs_b": "+".join(panel_1h.symbols[b] for b in pos.legs_b),
            "side": pos.side,
            "entry_ts_ms": pos.entry_ts_ms,
            "exit_ts_ms": int(panel_5m.ts_ms[exit_t5]),
            "hold_h": (exit_t5 - pos.entry_t5) / 12.0,
            "beta": round(pos.beta, 4),
            "sigma_bps": round(pos.sigma_entry * 1e4, 1),
            "init_spread_bps": round(pos.init_spread_abs * 1e4, 1),
            "z_entry": round(pos.z_entry, 3),
            "notional_a": round(pos.notional_a, 4),
            "gross_notional": round(pos.notional_a + sum(pos.notionals_b), 4),
            "gross_bps": round((total_gross / denom) * 1e4, 2),
            "cost_bps": round((total_fees / denom) * 1e4, 2),
            "funding_bps": round((pos.funding_acc_eq / denom) * 1e4, 2),
            "net_bps": round((total_net / denom) * 1e4, 2),
            "pnl_eq_pct": total_net * 100.0,
            "tp1_hit": pos.tp1_hit,
            "exit_reason": reason,
        })
        _inc_coin(pos, -1)
        del active_positions[pos.pair_key]
        cooldown_until_h[pos.leg_a] = (exit_t5 // 12) + cfg.cooldown_hours

    for h in range(start_h, end_h + 1):
        # --- Step A: Exact 5m execution & MTM loop inside hour `h` ---
        for sub in range(12):
            t5 = h * 12 + sub
            if t5 >= end_t5:
                break
            close_row = panel_5m.close[t5]
            to_close: list[tuple[ActiveRelPos, int, np.ndarray, str, float]] = []

            for pos in list(active_positions.values()):
                if t5 < pos.entry_t5:
                    continue
                legs_all = (pos.leg_a,) + pos.legs_b
                if any((int(panel_5m.last_valid_5m[l]) < end_t5 - 1) and (t5 >= int(panel_5m.last_valid_5m[l])) for l in legs_all):
                    to_close.append((pos, t5, close_row, "delist", cfg.delist_penalty_bps))
                    continue

                sp_gain, unr = _pos_spread_and_pnl(pos, close_row)
                nxt = t5 + 1
                if nxt >= end_t5:
                    continue

                # Partial TP1 -> arm Breakeven (executed at next 5m open)
                if pos.tp1_spread_gain > 0 and not pos.tp1_hit and sp_gain >= pos.tp1_spread_gain:
                    _, half_pnl_raw = _pos_spread_and_pnl(pos, panel_5m.open[nxt])
                    half_pnl = 0.5 * half_pnl_raw
                    fee_side = _eff_fee_side(len(pos.legs_b))
                    half_fee = 0.5 * fee_side * (pos.notional_a + sum(pos.notionals_b))
                    pos.realized_partial_eq += (half_pnl - half_fee)
                    realized_eq += (half_pnl - half_fee)
                    pos.remaining_frac = 0.5
                    pos.tp1_hit = True
                    pos.be_armed = True

                # Check TP / SL / BE / Time-stop on 5m close -> fill at open[t5+1]
                if sp_gain >= pos.tp_spread_gain:
                    to_close.append((pos, nxt, panel_5m.open[nxt], "tp_reversion", 0.0))
                elif sp_gain <= -pos.sl_spread_loss:
                    to_close.append((pos, nxt, panel_5m.open[nxt], "sl_spread", 0.0))
                elif pos.be_armed and sp_gain <= (cfg.be_buffer_bps * 1e-4):
                    to_close.append((pos, nxt, panel_5m.open[nxt], "be_stop", 0.0))
                elif t5 >= pos.max_exit_t5:
                    to_close.append((pos, nxt, panel_5m.open[nxt], "time_stop", 0.0))

            for pos, ex_t5, ex_row, reason, pen in to_close:
                if pos.pair_key in active_positions:
                    _close_pos(pos, ex_t5, ex_row, reason, pen)

            # Exact 5m MTM equity
            unr_tot = 0.0
            for pos in active_positions.values():
                if t5 >= pos.entry_t5:
                    _, u = _pos_spread_and_pnl(pos, close_row)
                    unr_tot += u - pos.est_exit_fee_eq * pos.remaining_frac
            eq_5m[t5 - start_t5] = realized_eq + unr_tot

        # --- Step B: Hour `h` closed; next entry execution bar = (h+1)*12 + entry_lag_5m ---
        exec_t5 = (h + 1) * 12
        entry_t5 = exec_t5 + cfg.entry_lag_5m
        if entry_t5 >= end_t5:
            break

        # Apply exact funding (if enabled)
        if cfg.use_exact_funding and active_positions:
            ts_next = int(panel_1h.ts_ms[h + 1]) if (h + 1) < n_1h else int(panel_1h.ts_ms[h] + 3_600_000)
            for pos in active_positions.values():
                if exec_t5 <= pos.entry_t5:
                    continue
                if funding_mat is not None and ts_next < funding_cutoff_ms and (h + 1) < n_1h:
                    fa = float(funding_mat[h + 1, pos.leg_a])
                    f_eq = -pos.side * pos.notional_a * fa
                    for b, nb in zip(pos.legs_b, pos.notionals_b):
                        f_eq += pos.side * nb * float(funding_mat[h + 1, b])
                else:
                    hour_utc = (ts_next // 3_600_000) % 24
                    if hour_utc in (0, 8, 16):
                        fa = float(micro.funding_proxy_8h[h, pos.leg_a])
                        fa = fa if math.isfinite(fa) else 0.0001
                        f_eq = -pos.side * pos.notional_a * fa
                        for b, nb in zip(pos.legs_b, pos.notionals_b):
                            fb = float(micro.funding_proxy_8h[h, b])
                            f_eq += pos.side * nb * (fb if math.isfinite(fb) else 0.0001)
                    else:
                        f_eq = 0.0
                f_eq *= pos.remaining_frac
                pos.funding_acc_eq += f_eq
                realized_eq += f_eq

        # Recompute causal peer graph every `rebalance_days`
        if (h - start_h) % rebal_hours == 0:
            if precomputed_graphs is not None and h in precomputed_graphs:
                betas_btc_cur, peers_map = precomputed_graphs[h]
            else:
                act = np.flatnonzero(tier_mask[h])
                betas_btc_cur, peers_map = build_peer_graph_at_h(log_c, h, w_hours, act, btc_idx, cfg)
                if return_graphs:
                    graphs_cache[h] = (betas_btc_cur, peers_map)

        if len(active_positions) >= cfg.max_concurrent_pairs:
            continue

        if cfg.circuit_breaker_btc_1h > 0:
            b1 = abs(float(micro.btc_ret_1h[h])) if math.isfinite(micro.btc_ret_1h[h]) else 0.0
            if b1 > cfg.circuit_breaker_btc_1h:
                continue

        if cfg.min_btc_ret_4h > -90.0:
            b4 = float(ret_4h[h, btc_idx]) if math.isfinite(ret_4h[h, btc_idx]) else -1.0
            if b4 < cfg.min_btc_ret_4h:
                continue

        entry_open = panel_5m.open[entry_t5]
        btc_rL = float(ret_L[h, btc_idx]) if math.isfinite(ret_L[h, btc_idx]) else 0.0

        # Scan active coins for acute short-horizon relative dislocations against matched peers
        candidates = []  # (prio, leg_a, legs_b, weights_b, beta, side, z_rel, abs_sp, sigma_sp)

        for sa, plist in peers_map.items():
            if not tier_mask[h, sa]:
                continue
            if cooldown_until_h.get(sa, -1) > h:
                continue
            if coin_usage.get(sa, 0) >= cfg.max_pairs_per_coin:
                continue
            ra_L = float(ret_L[h, sa])
            va_L = float(vol_L_coin[h, sa])
            pa_in = float(entry_open[sa])
            if not (math.isfinite(ra_L) and math.isfinite(va_L) and va_L > 1e-4 and math.isfinite(pa_in) and pa_in > 0):
                continue

            # Optional stretched-leg idiosyncratic z check
            ba_btc = float(betas_btc_cur[sa]) if math.isfinite(betas_btc_cur[sa]) else 1.0
            z_idio_a = (ra_L - ba_btc * btc_rL) / va_L
            if cfg.stretched_leg_min_z > 0 and abs(z_idio_a) < cfg.stretched_leg_min_z:
                continue

            # Build candidate partner(s): either 1-vs-1 (top K peers) or Peer-Twin (top K peers combined)
            partner_options = []
            partner_mask = panel_1h.in_tier_a if cfg.partner_tier_a_only else tier_mask
            if cfg.architecture == "1v1":
                for sb, c_val, beta_h in plist[:cfg.top_k_candidates_per_coin]:
                    if partner_mask[h, sb] and coin_usage.get(sb, 0) < cfg.max_pairs_per_coin:
                        pb_in = float(entry_open[sb])
                        if math.isfinite(pb_in) and pb_in > 0 and math.isfinite(ret_L[h, sb]) and math.isfinite(vol_L_coin[h, sb]):
                            partner_options.append(((sb,), (1.0,), beta_h, c_val))
            else:
                valid_p = [
                    (sb, c_val, beta_h) for (sb, c_val, beta_h) in plist
                    if partner_mask[h, sb] and coin_usage.get(sb, 0) < cfg.max_pairs_per_coin
                    and math.isfinite(entry_open[sb]) and entry_open[sb] > 0
                    and math.isfinite(ret_L[h, sb]) and math.isfinite(vol_L_coin[h, sb])
                ][:cfg.k_peers]
                if len(valid_p) >= 2:
                    corrs = np.array([x[1] for x in valid_p], dtype=np.float64)
                    dists = np.sqrt(np.maximum(1e-6, 2.0 * (1.0 - np.clip(corrs, -1.0, 0.9999))))
                    ws = (1.0 / dists)
                    ws /= ws.sum()
                    beta_avg = float(np.dot(ws, [x[2] for x in valid_p]))
                    partner_options.append((
                        tuple(x[0] for x in valid_p),
                        tuple(float(x) for x in ws),
                        beta_avg,
                        float(np.dot(ws, corrs)),
                    ))

            for legs_b, weights_b, beta_h, c_val in partner_options:
                # Calm peer check
                if cfg.calm_peer_max_z > 0:
                    peer_wild = False
                    for b in legs_b:
                        bb_btc = float(betas_btc_cur[b]) if math.isfinite(betas_btc_cur[b]) else 1.0
                        vb = float(vol_L_coin[h, b])
                        zb = abs((float(ret_L[h, b]) - bb_btc * btc_rL) / max(vb, 1e-4))
                        if zb > cfg.calm_peer_max_z:
                            peer_wild = True
                            break
                    if peer_wild:
                        continue

                rb_L = sum(w * float(ret_L[h, b]) for b, w in zip(legs_b, weights_b))
                sp_L = ra_L - beta_h * rb_L
                abs_sp = abs(sp_L)
                if not (cfg.min_spread_pct <= abs_sp <= cfg.max_spread_pct):
                    continue

                # Direction filter
                side = -1 if sp_L > 0 else 1  # sp_L > 0 => A outperformed B => Short A / Long B
                if cfg.direction_mode == "pump_fade" and side != -1:
                    continue
                if cfg.direction_mode == "dump_fade" and side != 1:
                    continue

                # Causal spread L-hour volatility estimate from legs' trailing 14d vols & correlation
                vb_L = sum(w * float(vol_L_coin[h, b]) for b, w in zip(legs_b, weights_b))
                # Var(r_A - beta*r_B) = va^2 + beta^2*vb^2 - 2*beta*rho_raw*va*vb (floor at 0.35*va^2)
                var_sp = max(0.35 * va_L * va_L, va_L * va_L + (beta_h * vb_L) ** 2 - 2.0 * beta_h * max(0.0, c_val) * va_L * vb_L)
                sigma_sp = math.sqrt(var_sp)
                z_rel = sp_L / sigma_sp
                if abs(z_rel) < cfg.z_entry:
                    continue

                # Optional 1h pullback/exhaustion confirmation (did spread already begin turning back?)
                if cfg.require_pullback_1h or cfg.min_ret_1h_turn_bps > 0:
                    r1_a = float(micro.ret_1h[h, sa])
                    r1_b = sum(w * float(micro.ret_1h[h, b]) for b, w in zip(legs_b, weights_b))
                    if not (math.isfinite(r1_a) and math.isfinite(r1_b)):
                        continue
                    sp_1h = r1_a - beta_h * r1_b
                    # Turning back means side * sp_1h > min_turn (i.e. opposite to stretch!)
                    if side * sp_1h < (cfg.min_ret_1h_turn_bps * 1e-4):
                        continue

                # --- Microstructure Conditioning (strictly at hour `h`) ---
                stretch = -side  # +1 if A stretched UP, -1 if A stretched DOWN
                if cfg.max_vol_shock < 90.0 or cfg.min_vol_shock > 0.0:
                    vs_a = float(micro.vol_shock_ratio[h, sa])
                    if not math.isfinite(vs_a) or vs_a >= cfg.max_vol_shock or vs_a < cfg.min_vol_shock:
                        continue

                if cfg.max_vol_shock_b < 90.0:
                    vs_b = max(float(micro.vol_shock_ratio[h, b]) for b in legs_b)
                    if not math.isfinite(vs_b) or vs_b >= cfg.max_vol_shock_b:
                        continue

                if cfg.min_ret_4h_a_pct > -90.0:
                    r4a = float(ret_4h[h, sa])
                    if not math.isfinite(r4a) or (stretch * r4a) < cfg.min_ret_4h_a_pct:
                        continue

                if cfg.min_upper_wick_a > 0.0:
                    uw = float(upper_wick_1h[h, sa])
                    if not math.isfinite(uw) or uw < cfg.min_upper_wick_a:
                        continue

                if cfg.min_vol_climax_a > 0.0:
                    vc = float(vol_climax_4h[h, sa])
                    if not math.isfinite(vc) or vc < cfg.min_vol_climax_a:
                        continue

                if cfg.max_range_pos_72h_a < 1.0:
                    w_lo = max(0, h - 71)
                    hi72 = float(np.nanmax(h1_hi[w_lo:h + 1, sa]))
                    lo72 = float(np.nanmin(h1_lo[w_lo:h + 1, sa]))
                    rp72 = (float(h1_cl[h, sa]) - lo72) / max(hi72 - lo72, 1e-12)
                    if rp72 > cfg.max_range_pos_72h_a:
                        continue

                if cfg.min_oi_z_4h > -90.0:
                    oiz_a = float(micro.oi_z_4h[h, sa])
                    if not math.isfinite(oiz_a) or oiz_a < cfg.min_oi_z_4h:
                        continue

                if cfg.min_oi_chg_4h > -90.0 or cfg.max_oi_chg_4h < 90.0:
                    oic_a = float(micro.oi_chg_4h[h, sa])
                    if not math.isfinite(oic_a) or oic_a < cfg.min_oi_chg_4h or oic_a > cfg.max_oi_chg_4h:
                        continue

                if cfg.max_oi_chg_4h_b < 90.0:
                    oic_b = sum(w * float(micro.oi_chg_4h[h, b]) for b, w in zip(legs_b, weights_b))
                    if not math.isfinite(oic_b) or oic_b > cfg.max_oi_chg_4h_b:
                        continue

                if cfg.max_basis_z_a < 90.0:
                    bza = float(micro.basis_z_168h[h, sa])
                    if not math.isfinite(bza) or (stretch * bza) > cfg.max_basis_z_a:
                        continue

                if cfg.max_basis_diff_bps < 9000.0 or cfg.min_basis_a_bps > -9000.0:
                    ba_bps = float(panel_1h.basis_last[h, sa]) * 1e4
                    bb_bps = sum(w * float(panel_1h.basis_last[h, b]) for b, w in zip(legs_b, weights_b)) * 1e4
                    if not (math.isfinite(ba_bps) and math.isfinite(bb_bps)):
                        continue
                    if ba_bps < cfg.min_basis_a_bps:
                        continue
                    if stretch * (ba_bps - bb_bps) > cfg.max_basis_diff_bps:
                        continue

                if cfg.min_basis_z > -90.0:
                    bz_a = float(micro.basis_z_168h[h, sa])
                    bz_b = sum(w * float(micro.basis_z_168h[h, b]) for b, w in zip(legs_b, weights_b))
                    if not (math.isfinite(bz_a) and math.isfinite(bz_b)) or stretch * (bz_a - bz_b) < cfg.min_basis_z:
                        continue

                if cfg.max_ls_top_z_a < 90.0:
                    lta = float(micro.ls_top_z_168h[h, sa])
                    if not math.isfinite(lta) or lta > cfg.max_ls_top_z_a:
                        continue

                if cfg.min_perp_overshoot > -90.0:
                    dv_a = float(micro.perp_minus_spot_imb_4h[h, sa])
                    if not math.isfinite(dv_a) or stretch * dv_a < cfg.min_perp_overshoot:
                        continue

                if cfg.max_perp_minus_spot_a < 90.0:
                    dv_a = float(micro.perp_minus_spot_imb_4h[h, sa])
                    if not math.isfinite(dv_a) or stretch * dv_a > cfg.max_perp_minus_spot_a:
                        continue

                if cfg.max_spot_confirm < 90.0:
                    si_a = float(micro.spot_imb_4h[h, sa])
                    if math.isfinite(si_a) and stretch * si_a >= cfg.max_spot_confirm:
                        continue

                if cfg.min_retail_crowd_z > -90.0:
                    wr_a = float(micro.whale_minus_retail_z[h, sa])
                    if not math.isfinite(wr_a) or (-stretch * wr_a) < cfg.min_retail_crowd_z:
                        continue

                if cfg.max_funding_adverse_bps > 0:
                    fa = float(micro.funding_proxy_8h[h, sa])
                    fb = sum(w * float(micro.funding_proxy_8h[h, b]) for b, w in zip(legs_b, weights_b))
                    if math.isfinite(fa) and math.isfinite(fb):
                        carry_8h = -side * fa + side * beta_h * fb
                        if (-3.0 * carry_8h * 1e4) > cfg.max_funding_adverse_bps:
                            continue

                # Priority: strength of dislocation * correlation quality (optionally favoring calm B)
                prio = abs(z_rel) * (0.5 + max(0.0, c_val))
                if cfg.partner_prefer_calm:
                    oic_b = sum(w * float(micro.oi_chg_4h[h, b]) for b, w in zip(legs_b, weights_b))
                    vs_b = max(float(micro.vol_shock_ratio[h, b]) for b in legs_b)
                    if math.isfinite(oic_b) and math.isfinite(vs_b):
                        prio *= max(0.3, 1.2 - 0.3 * vs_b - 2.0 * max(0.0, oic_b))
                candidates.append((prio, sa, legs_b, weights_b, beta_h, side, float(z_rel), float(abs_sp), float(sigma_sp)))

        if not candidates:
            continue

        # Anti-hub-coin matching
        if cfg.architecture == "1v1" and cfg.max_pairs_per_coin == 1 and len(candidates) > 1:
            G = nx.Graph()
            edge_map: dict[tuple[int, int], tuple] = {}
            for cand in candidates:
                prio, sa, legs_b = cand[0], cand[1], cand[2]
                u, v = sa, legs_b[0]
                key = (u, v) if u < v else (v, u)
                if key not in edge_map or prio > edge_map[key][0]:
                    edge_map[key] = cand
                    G.add_edge(u, v, weight=prio)
            matching = nx.max_weight_matching(G, maxcardinality=False)
            selected = [edge_map[(u, v) if u < v else (v, u)] for u, v in matching]
            selected.sort(key=lambda x: x[0], reverse=True)
        else:
            candidates.sort(key=lambda x: x[0], reverse=True)
            selected = candidates

        cur_gross = sum((p.notional_a + sum(p.notionals_b)) * p.remaining_frac for p in active_positions.values())

        for prio, sa, legs_b, weights_b, beta_h, side, z_rel, abs_sp, sigma_sp in selected:
            if len(active_positions) >= cfg.max_concurrent_pairs:
                break
            if coin_usage.get(sa, 0) >= cfg.max_pairs_per_coin:
                continue
            if any(coin_usage.get(b, 0) >= cfg.max_pairs_per_coin for b in legs_b):
                continue

            sl_dist = max(0.01, cfg.sl_frac * abs_sp)
            tp_dist = cfg.tp_frac * abs_sp
            tp1_dist = cfg.tp1_frac * abs_sp if cfg.tp1_frac > 0 else 0.0

            # Risk-normalized sizing: hitting SL loses 1R = risk_per_trade_pct of deposit
            notional_a = (cfg.risk_per_trade_pct * 0.01) / sl_dist
            max_na = cfg.max_pair_gross_notional / (1.0 + beta_h)
            notional_a = min(notional_a, max_na)
            pair_gross = notional_a * (1.0 + beta_h)
            if cur_gross + pair_gross > cfg.max_gross_leverage:
                continue

            notionals_b = tuple(notional_a * beta_h * w for w in weights_b)
            pa_in = float(entry_open[sa])
            pbs_in = tuple(float(entry_open[b]) for b in legs_b)

            fee_side = _eff_fee_side(len(legs_b))
            fee_entry = fee_side * pair_gross
            realized_eq -= fee_entry
            cur_gross += pair_gross

            pk = (sa, legs_b)
            pos = ActiveRelPos(
                pair_key=pk,
                leg_a=sa,
                legs_b=legs_b,
                weights_b=weights_b,
                side=side,
                entry_t5=entry_t5,
                entry_ts_ms=int(panel_5m.ts_ms[entry_t5]),
                entry_price_a=pa_in,
                entry_prices_b=pbs_in,
                notional_a=notional_a,
                notionals_b=notionals_b,
                beta=beta_h,
                init_spread_abs=abs_sp,
                tp_spread_gain=tp_dist,
                sl_spread_loss=sl_dist,
                tp1_spread_gain=tp1_dist,
                z_entry=z_rel,
                sigma_entry=sigma_sp,
                fee_entry_eq=fee_entry,
                est_exit_fee_eq=fee_entry,
                max_exit_t5=entry_t5 + cfg.max_hold_h * 12,
                last_valid_a=pa_in,
                last_valid_b=pbs_in,
            )
            active_positions[pk] = pos
            _inc_coin(pos, +1)

    last_t5 = end_t5 - 1
    last_close = panel_5m.close[last_t5]
    for pos in list(active_positions.values()):
        _close_pos(pos, last_t5, last_close, "end_of_period")
    eq_5m[-1] = realized_eq

    return pd.DataFrame(trades), panel_5m.ts_ms[start_t5:end_t5], eq_5m, (graphs_cache if return_graphs else None)
