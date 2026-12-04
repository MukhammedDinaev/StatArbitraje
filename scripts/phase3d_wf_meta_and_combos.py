"""Phase 3D: Clean Structural Combinations (BO24 & Fast L=2h/3h) + Strictly Causal Purged
Walk-Forward Meta-Ranker on DEV (24 bps AND 24 bps + EXACT HISTORICAL FUNDING).

Anti-Leakage & Honesty Safeguards:
1. Strictly DEV (`split="dev"`, 2024-07..2026-06); LOCKBOX remains physically sealed.
2. Zero symbol IDs or raw prices in ML; only 26 scale-invariant causal features from
   `futures_klines`, `spot_klines`, `futures_metrics` computed strictly at bar `h`.
3. Zero `funding_rate` dependency in ML training or inference: training target uses
   causal `funding_proxy_8h`; OOS evaluation audits BOTH without funding AND with
   exact historical `funding_rate`.
4. Strict 48h purge embargo (`exit_ts_ms <= month_start - 48h`) before every monthly
   expanding-window refit, and OOS predictions are fed into the exact 5m MTM simulator.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from statarb.ch import DATA_DIR
from statarb.data_loader import (
    DEV_END_MS,
    DEV_H2_START_MS,
    DEV_START_MS,
    Panel1H,
    Panel5M,
    load_funding_rates,
    load_panel_1h,
    load_panel_5m,
)
from statarb.microstructure import MicroFeatures1H, compute_micro_features
from statarb.rel_reversal_pairs import (
    ActiveRelPos,
    RelRevConfig,
    _pos_spread_and_pnl,
    build_peer_graph_at_h,
    run_rel_reversal_sim,
)
from statarb.simulator import _build_funding_lookup
from statarb.validation import evaluate_backtest


FEAT_COLS = [
    "z_rel", "abs_sp", "sigma_sp", "beta", "corr_peer",
    "ret_1h_a", "ret_4h_a", "ret_12h_a", "ret_24h_a",
    "sp_1h_turn", "upper_wick_a", "range_pos_72h_a", "vol_climax_4h_a",
    "oi_chg_4h_a", "oi_z_4h_a", "oi_chg_4h_b",
    "vol_shock_a", "vol_shock_b",
    "basis_a_bps", "basis_z_a", "basis_diff_bps", "fund_proxy_8h_a_bps",
    "ls_top_z_a", "whale_minus_retail_a", "perp_minus_spot_a", "spot_imb_a",
    "btc_ret_4h", "btc_ret_24h",
]


def build_candidate_dataset(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    micro: MicroFeatures1H,
    *,
    lookback_h: int,
    z_entry: float,
    min_spread_pct: float,
    tp_frac: float,
    sl_frac: float,
    max_hold_h: int,
    funding_mat: np.ndarray,
) -> pd.DataFrame:
    """Extract ALL causal 1-vs-1 pump_fade candidate events across WARMUP+DEV (starting h=504),
    with strictly causal feature vector at hour `h` and exact 5m forward single-pair outcome
    (both causal basis-proxied funding target for training AND exact historical funding for audit).
    """
    n_1h, n_sym = panel_1h.close.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    tier_mask = panel_1h.in_tier_b
    log_c = micro.log_close
    L = lookback_h
    w_hours = 21 * 24
    start_h = max(w_hours, 336 + L)
    end_h = n_1h - max_hold_h - 2

    ret_L = np.full((n_1h, n_sym), np.nan, dtype=np.float64)
    ret_L[L:] = log_c[L:] - log_c[:-L]
    ret_4h = np.full((n_1h, n_sym), np.nan, dtype=np.float64)
    ret_4h[4:] = log_c[4:] - log_c[:-4]
    ret_12h = np.full((n_1h, n_sym), np.nan, dtype=np.float64)
    ret_12h[12:] = log_c[12:] - log_c[:-12]
    ret_24h = np.full((n_1h, n_sym), np.nan, dtype=np.float64)
    ret_24h[24:] = log_c[24:] - log_c[:-24]

    # Causal 14d std_1h -> vol_L_coin
    r1 = micro.ret_1h.astype(np.float64)
    cs1 = np.vstack([np.zeros((1, n_sym)), np.cumsum(np.nan_to_num(r1, nan=0.0), axis=0)])
    cs2 = np.vstack([np.zeros((1, n_sym)), np.cumsum(np.nan_to_num(r1 * r1, nan=0.0), axis=0)])
    csc = np.vstack([np.zeros((1, n_sym)), np.cumsum(np.isfinite(r1).astype(np.int32), axis=0)])
    idx_a = np.arange(n_1h)
    lo_a = np.maximum(0, idx_a - 335)
    cnt = csc[idx_a + 1] - csc[lo_a]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = np.where(cnt >= 168, (cs1[idx_a + 1] - cs1[lo_a]) / cnt, np.nan)
        var = np.where(cnt >= 168, (cs2[idx_a + 1] - cs2[lo_a]) / cnt - mu * mu, np.nan)
        vol_L_coin = np.sqrt(np.maximum(var, 1e-12)) * math.sqrt(float(L))

    qv_f = np.nan_to_num(panel_1h.qv.astype(np.float64), nan=0.0)
    cs_q = np.vstack([np.zeros((1, n_sym)), np.cumsum(qv_f, axis=0)])
    q4 = cs_q[idx_a + 1] - cs_q[np.maximum(0, idx_a - 3)]
    q168 = (cs_q[idx_a + 1] - cs_q[np.maximum(0, idx_a - 167)]) / np.maximum(1, np.minimum(idx_a + 1, 168))[:, None] * 4.0
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_climax_4h = np.where(q168 > 1e3, q4 / q168, 1.0)

    h1_hi = panel_1h.high.astype(np.float64)
    h1_lo = panel_1h.low.astype(np.float64)
    h1_op = panel_1h.open.astype(np.float64)
    h1_cl = panel_1h.close.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        upper_wick_1h = np.where(h1_hi > h1_lo, (h1_hi - np.maximum(h1_op, h1_cl)) / (h1_hi - h1_lo), 0.0)

    dummy_cfg = RelRevConfig(tier="B", hedge_mode="btc_beta", formation_days=21, rebalance_days=3)
    betas_btc_cur = np.full(n_sym, 1.0, dtype=np.float64)
    peers_map: dict[int, list[tuple[int, float, float]]] = {}
    last_emit_h: dict[int, int] = {}
    n_5m = len(panel_5m.ts_ms)
    fee_side = 6.0 * 1e-4

    rows = []
    for h in range(start_h, end_h):
        if (h - start_h) % 72 == 0:
            act = np.flatnonzero(tier_mask[h])
            betas_btc_cur, peers_map = build_peer_graph_at_h(log_c, h, w_hours, act, btc_idx, dummy_cfg)

        entry_t5 = (h + 1) * 12
        if entry_t5 + max_hold_h * 12 + 2 >= n_5m:
            break
        entry_open = panel_5m.open[entry_t5]
        btc_rL = float(ret_L[h, btc_idx]) if math.isfinite(ret_L[h, btc_idx]) else 0.0
        btc_r4 = float(ret_4h[h, btc_idx]) if math.isfinite(ret_4h[h, btc_idx]) else 0.0
        btc_r24 = float(ret_24h[h, btc_idx]) if math.isfinite(ret_24h[h, btc_idx]) else 0.0

        for sa, plist in peers_map.items():
            if not tier_mask[h, sa]:
                continue
            if last_emit_h.get(sa, -999) + 6 > h:  # max 1 candidate per coin per 6h for clean non-overlap
                continue
            ra_L = float(ret_L[h, sa])
            va_L = float(vol_L_coin[h, sa])
            pa_in = float(entry_open[sa])
            if not (math.isfinite(ra_L) and math.isfinite(va_L) and va_L > 1e-4 and math.isfinite(pa_in) and pa_in > 0):
                continue

            # Pick best calm peer B from top 3
            best_cand = None
            for sb, c_val, beta_h in plist[:3]:
                if not tier_mask[h, sb]:
                    continue
                pb_in = float(entry_open[sb])
                rb_L = float(ret_L[h, sb])
                vb_L = float(vol_L_coin[h, sb])
                if not (math.isfinite(pb_in) and pb_in > 0 and math.isfinite(rb_L) and math.isfinite(vb_L)):
                    continue
                bb_btc = float(betas_btc_cur[sb]) if math.isfinite(betas_btc_cur[sb]) else 1.0
                if abs((rb_L - bb_btc * btc_rL) / max(vb_L, 1e-4)) > 1.5:
                    continue
                sp_L = ra_L - beta_h * rb_L
                if not (min_spread_pct <= sp_L <= 0.60):  # pump_fade only (sp_L > 0)
                    continue
                var_sp = max(0.35 * va_L * va_L, va_L * va_L + (beta_h * vb_L) ** 2 - 2.0 * beta_h * max(0.0, c_val) * va_L * vb_L)
                sigma_sp = math.sqrt(var_sp)
                z_rel = sp_L / sigma_sp
                if z_rel < z_entry:
                    continue
                prio = z_rel * (0.5 + max(0.0, c_val))
                if best_cand is None or prio > best_cand[0]:
                    best_cand = (prio, sb, c_val, beta_h, sp_L, sigma_sp, z_rel, pb_in)

            if best_cand is None:
                continue
            prio, sb, c_val, beta_h, sp_L, sigma_sp, z_rel, pb_in = best_cand
            last_emit_h[sa] = h

            # Exact 5m forward single-pair outcome (Short A / Long B)
            tp_dist = tp_frac * sp_L
            sl_dist = max(0.01, sl_frac * sp_L)
            max_t5 = min(n_5m - 2, entry_t5 + max_hold_h * 12)
            pa_arr = panel_5m.close[entry_t5:max_t5 + 1, sa]
            pb_arr = panel_5m.close[entry_t5:max_t5 + 1, sb]
            exit_t5 = max_t5
            last_va, last_vb = pa_in, pb_in
            for k in range(len(pa_arr)):
                pa = float(pa_arr[k])
                pb = float(pb_arr[k])
                if math.isfinite(pa) and pa > 0:
                    last_va = pa
                else:
                    pa = last_va
                if math.isfinite(pb) and pb > 0:
                    last_vb = pb
                else:
                    pb = last_vb
                sp_g = -(math.log(pa / pa_in) - beta_h * math.log(pb / pb_in))
                if sp_g >= tp_dist or sp_g <= -sl_dist:
                    exit_t5 = min(n_5m - 1, entry_t5 + k + 1)
                    break

            pa_ex = float(panel_5m.open[exit_t5, sa])
            pb_ex = float(panel_5m.open[exit_t5, sb])
            if not (math.isfinite(pa_ex) and pa_ex > 0):
                pa_ex = last_va
            if not (math.isfinite(pb_ex) and pb_ex > 0):
                pb_ex = last_vb

            # Per 1.0 notional_a: gross, fees, causal proxy funding, exact funding
            gross_frac = -(pa_ex / pa_in - 1.0) + beta_h * (pb_ex / pb_in - 1.0)
            fee_frac = 2.0 * fee_side * (1.0 + beta_h)
            h_start = h + 1
            h_end = min(n_1h - 1, exit_t5 // 12)
            fund_exact = 0.0
            fund_proxy = 0.0
            for hh in range(h_start + 1, h_end + 1):
                # Exact historical funding (for audit only)
                fa_ex = float(funding_mat[hh, sa])
                fb_ex = float(funding_mat[hh, sb])
                fund_exact += (+fa_ex - beta_h * fb_ex)  # side=-1: -side*fa + side*beta*fb = +fa - beta*fb
                # Causal 8h basis-proxied funding (for live training target — ZERO funding_rate dependency!)
                hour_utc = (int(panel_1h.ts_ms[hh]) // 3_600_000) % 24
                if hour_utc in (0, 8, 16):
                    fa_p = float(micro.funding_proxy_8h[hh - 1, sa])
                    fb_p = float(micro.funding_proxy_8h[hh - 1, sb])
                    fa_p = fa_p if math.isfinite(fa_p) else 0.0001
                    fb_p = fb_p if math.isfinite(fb_p) else 0.0001
                    fund_proxy += (+fa_p - beta_h * fb_p)

            w_lo = max(0, h - 71)
            hi72 = float(np.nanmax(h1_hi[w_lo:h + 1, sa]))
            lo72 = float(np.nanmin(h1_lo[w_lo:h + 1, sa]))
            rp72 = (float(h1_cl[h, sa]) - lo72) / max(hi72 - lo72, 1e-12)
            r1a = float(micro.ret_1h[h, sa])
            r1b = float(micro.ret_1h[h, sb])
            sp_1h_turn = -(r1a - beta_h * r1b) if (math.isfinite(r1a) and math.isfinite(r1b)) else 0.0

            ba_bps = float(panel_1h.basis_last[h, sa]) * 1e4
            bb_bps = float(panel_1h.basis_last[h, sb]) * 1e4

            rows.append({
                "h": h,
                "sa": sa,
                "sb": sb,
                "beta": beta_h,
                "entry_t5": entry_t5,
                "entry_ts_ms": int(panel_5m.ts_ms[entry_t5]),
                "exit_ts_ms": int(panel_5m.ts_ms[exit_t5]),
                "z_rel": z_rel,
                "abs_sp": sp_L,
                "sigma_sp": sigma_sp,
                "corr_peer": c_val,
                "ret_1h_a": r1a,
                "ret_4h_a": float(ret_4h[h, sa]),
                "ret_12h_a": float(ret_12h[h, sa]),
                "ret_24h_a": float(ret_24h[h, sa]),
                "sp_1h_turn": sp_1h_turn,
                "upper_wick_a": float(upper_wick_1h[h, sa]),
                "range_pos_72h_a": rp72,
                "vol_climax_4h_a": float(vol_climax_4h[h, sa]),
                "oi_chg_4h_a": float(micro.oi_chg_4h[h, sa]),
                "oi_z_4h_a": float(micro.oi_z_4h[h, sa]),
                "oi_chg_4h_b": float(micro.oi_chg_4h[h, sb]),
                "vol_shock_a": float(micro.vol_shock_ratio[h, sa]),
                "vol_shock_b": float(micro.vol_shock_ratio[h, sb]),
                "basis_a_bps": ba_bps,
                "basis_z_a": float(micro.basis_z_168h[h, sa]),
                "basis_diff_bps": ba_bps - bb_bps,
                "fund_proxy_8h_a_bps": float(micro.funding_proxy_8h[h, sa]) * 1e4,
                "ls_top_z_a": float(micro.ls_top_z_168h[h, sa]),
                "whale_minus_retail_a": float(micro.whale_minus_retail_z[h, sa]),
                "perp_minus_spot_a": float(micro.perp_minus_spot_imb_4h[h, sa]),
                "spot_imb_a": float(micro.spot_imb_4h[h, sa]),
                "btc_ret_4h": btc_r4,
                "btc_ret_24h": btc_r24,
                "y_live_net_bps": (gross_frac - fee_frac + fund_proxy) * 1e4,
                "y_exact_net_bps": (gross_frac - fee_frac + fund_exact) * 1e4,
                "y_nofund_net_bps": (gross_frac - fee_frac) * 1e4,
            })

    return pd.DataFrame(rows)


def run_scored_5m_portfolio(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    micro: MicroFeatures1H,
    cand_df: pd.DataFrame,
    accepted_mask: np.ndarray,
    scores: np.ndarray,
    *,
    tp_frac: float,
    sl_frac: float,
    max_hold_h: int,
    risk_per_trade_pct: float = 0.50,
    max_concurrent_pairs: int = 6,
    use_exact_funding: bool = True,
    funding_mat: np.ndarray | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Exact 5m MTM portfolio simulator executing ONLY pre-scored strictly OOS accepted candidates."""
    start_h = panel_1h.dev_start_idx
    end_h = len(panel_1h.ts_ms) - 1
    start_t5 = start_h * 12
    end_t5 = min(len(panel_5m.ts_ms), (end_h + 1) * 12)
    eq_5m = np.full(end_t5 - start_t5, 1.0, dtype=np.float64)

    # Index accepted DEV candidates by hour `h`
    sub = cand_df.loc[accepted_mask].copy()
    sub["score"] = scores[accepted_mask]
    by_h: dict[int, list[dict]] = {}
    for rec in sub.to_dict("records"):
        by_h.setdefault(int(rec["h"]), []).append(rec)

    realized_eq = 1.0
    active_positions: dict[tuple, ActiveRelPos] = {}
    coin_usage: dict[int, int] = {}
    cooldown_until_h: dict[int, int] = {}
    trades = []
    fee_side = 6.0 * 1e-4

    def _inc_coin(pos: ActiveRelPos, delta: int) -> None:
        coin_usage[pos.leg_a] = coin_usage.get(pos.leg_a, 0) + delta
        coin_usage[pos.legs_b[0]] = coin_usage.get(pos.legs_b[0], 0) + delta

    def _close_pos(pos: ActiveRelPos, exit_t5: int, exit_row: np.ndarray, reason: str, pen_bps: float = 0.0) -> None:
        nonlocal realized_eq
        _, raw_pnl = _pos_spread_and_pnl(pos, exit_row)
        fs = fee_side + pen_bps * 1e-4
        gross_rem = pos.notional_a + pos.notionals_b[0]
        exit_fee = fs * gross_rem
        net_leg = raw_pnl - exit_fee
        total_net = net_leg - pos.fee_entry_eq + pos.funding_acc_eq
        realized_eq += net_leg
        denom = max(pos.notional_a, 1e-9)
        total_fees = pos.fee_entry_eq + exit_fee
        total_gross = total_net + total_fees - pos.funding_acc_eq
        trades.append({
            "pair": f"{panel_1h.symbols[pos.leg_a]}/{panel_1h.symbols[pos.legs_b[0]]}",
            "side": -1,
            "entry_ts_ms": pos.entry_ts_ms,
            "exit_ts_ms": int(panel_5m.ts_ms[exit_t5]),
            "hold_h": (exit_t5 - pos.entry_t5) / 12.0,
            "gross_bps": round((total_gross / denom) * 1e4, 2),
            "cost_bps": round((total_fees / denom) * 1e4, 2),
            "funding_bps": round((pos.funding_acc_eq / denom) * 1e4, 2),
            "net_bps": round((total_net / denom) * 1e4, 2),
            "pnl_eq_pct": total_net * 100.0,
            "exit_reason": reason,
        })
        _inc_coin(pos, -1)
        del active_positions[pos.pair_key]
        cooldown_until_h[pos.leg_a] = (exit_t5 // 12) + 12

    for h in range(start_h, end_h):
        for sub_i in range(12):
            t5 = h * 12 + sub_i
            if t5 >= end_t5:
                break
            close_row = panel_5m.close[t5]
            to_close = []
            for pos in list(active_positions.values()):
                if t5 < pos.entry_t5:
                    continue
                if t5 >= int(panel_5m.last_valid_5m[pos.leg_a]) or t5 >= int(panel_5m.last_valid_5m[pos.legs_b[0]]):
                    to_close.append((pos, t5, close_row, "delist", 50.0))
                    continue
                sp_g, _ = _pos_spread_and_pnl(pos, close_row)
                nxt = t5 + 1
                if nxt >= end_t5:
                    continue
                if sp_g >= pos.tp_spread_gain:
                    to_close.append((pos, nxt, panel_5m.open[nxt], "tp_reversion", 0.0))
                elif sp_g <= -pos.sl_spread_loss:
                    to_close.append((pos, nxt, panel_5m.open[nxt], "sl_spread", 0.0))
                elif t5 >= pos.max_exit_t5:
                    to_close.append((pos, nxt, panel_5m.open[nxt], "time_stop", 0.0))
            for pos, ex_t5, ex_row, reason, pen in to_close:
                if pos.pair_key in active_positions:
                    _close_pos(pos, ex_t5, ex_row, reason, pen)
            unr_tot = 0.0
            for pos in active_positions.values():
                if t5 >= pos.entry_t5:
                    _, u = _pos_spread_and_pnl(pos, close_row)
                    unr_tot += u - pos.est_exit_fee_eq
            eq_5m[t5 - start_t5] = realized_eq + unr_tot

        exec_t5 = (h + 1) * 12
        if exec_t5 >= end_t5:
            break

        if use_exact_funding and funding_mat is not None and active_positions and (h + 1) < len(panel_1h.ts_ms):
            for pos in active_positions.values():
                if exec_t5 <= pos.entry_t5:
                    continue
                fa = float(funding_mat[h + 1, pos.leg_a])
                fb = float(funding_mat[h + 1, pos.legs_b[0]])
                f_eq = pos.notional_a * fa - pos.notionals_b[0] * fb
                pos.funding_acc_eq += f_eq
                realized_eq += f_eq

        cands_h = by_h.get(h)
        if not cands_h or len(active_positions) >= max_concurrent_pairs:
            continue

        cands_h.sort(key=lambda r: r["score"], reverse=True)
        entry_open = panel_5m.open[exec_t5]
        cur_gross = sum(p.notional_a + p.notionals_b[0] for p in active_positions.values())

        for rec in cands_h:
            if len(active_positions) >= max_concurrent_pairs:
                break
            sa, sb = int(rec["sa"]), int(rec["sb"])
            if cooldown_until_h.get(sa, -1) > h or coin_usage.get(sa, 0) >= 1 or coin_usage.get(sb, 0) >= 1:
                continue
            pa_in = float(entry_open[sa])
            pb_in = float(entry_open[sb])
            if not (math.isfinite(pa_in) and pa_in > 0 and math.isfinite(pb_in) and pb_in > 0):
                continue
            beta_h = float(rec["beta"])
            abs_sp = float(rec["abs_sp"])
            sl_dist = max(0.01, sl_frac * abs_sp)
            tp_dist = tp_frac * abs_sp
            notional_a = min((risk_per_trade_pct * 0.01) / sl_dist, 0.40 / (1.0 + beta_h))
            pair_gross = notional_a * (1.0 + beta_h)
            if cur_gross + pair_gross > 3.0:
                continue
            fee_entry = fee_side * pair_gross
            realized_eq -= fee_entry
            cur_gross += pair_gross
            pk = (sa, (sb,))
            pos = ActiveRelPos(
                pair_key=pk, leg_a=sa, legs_b=(sb,), weights_b=(1.0,), side=-1,
                entry_t5=exec_t5, entry_ts_ms=int(panel_5m.ts_ms[exec_t5]),
                entry_price_a=pa_in, entry_prices_b=(pb_in,),
                notional_a=notional_a, notionals_b=(notional_a * beta_h,),
                beta=beta_h, init_spread_abs=abs_sp,
                tp_spread_gain=tp_dist, sl_spread_loss=sl_dist, tp1_spread_gain=0.0,
                z_entry=float(rec["z_rel"]), sigma_entry=float(rec["sigma_sp"]),
                fee_entry_eq=fee_entry, est_exit_fee_eq=fee_entry,
                max_exit_t5=exec_t5 + max_hold_h * 12,
                last_valid_a=pa_in, last_valid_b=(pb_in,),
            )
            active_positions[pk] = pos
            _inc_coin(pos, +1)

    last_t5 = end_t5 - 1
    last_close = panel_5m.close[last_t5]
    for pos in list(active_positions.values()):
        _close_pos(pos, last_t5, last_close, "end_of_period")
    eq_5m[-1] = realized_eq
    return pd.DataFrame(trades), panel_5m.ts_ms[start_t5:end_t5], eq_5m


def run_purged_wf_ml(
    label: str,
    df: pd.DataFrame,
    p1: Panel1H,
    p5: Panel5M,
    micro: MicroFeatures1H,
    funding_mat: np.ndarray,
    btc_5m_close: np.ndarray,
    *,
    tp_frac: float,
    sl_frac: float,
    max_hold_h: int,
    hdr: str,
) -> list[dict]:
    """Monthly expanding-window Purged Walk-Forward ML (48h embargo) on DEV."""
    X_raw = df[FEAT_COLS].to_numpy(dtype=np.float64)
    y_reg = np.clip(df["y_live_net_bps"].to_numpy(dtype=np.float64), -1500.0, 1500.0)
    y_cls = (df["y_live_net_bps"].to_numpy(dtype=np.float64) > 0.0).astype(int)
    entry_ts = df["entry_ts_ms"].to_numpy(dtype=np.int64)
    exit_ts = df["exit_ts_ms"].to_numpy(dtype=np.int64)

    months = pd.date_range("2024-09-01", "2026-06-01", freq="MS", tz="UTC")
    embargo_ms = 48 * 3_600_000

    pred_ridge = np.full(len(df), np.nan)
    pred_logreg = np.full(len(df), np.nan)
    pred_hgb = np.full(len(df), np.nan)
    pred_ens = np.full(len(df), np.nan)
    q_thresh_ens = {q: np.full(len(df), np.nan) for q in (0.60, 0.70, 0.80, 0.85)}
    q_thresh_ridge = {q: np.full(len(df), np.nan) for q in (0.65, 0.75, 0.85)}

    for m_dt in months:
        m_start = int(m_dt.value // 10**6)
        m_end = int((m_dt + pd.offsets.MonthBegin(1)).value // 10**6)
        tr = exit_ts <= (m_start - embargo_ms)
        te = (entry_ts >= m_start) & (entry_ts < m_end)
        if tr.sum() < 120 or te.sum() == 0:
            continue

        # Causal median imputation fitted ONLY on train
        med = np.nanmedian(X_raw[tr], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        X_tr = np.where(np.isfinite(X_raw[tr]), X_raw[tr], med)
        X_te = np.where(np.isfinite(X_raw[te]), X_raw[te], med)

        # Clip extreme 1%/99% outliers using ONLY train quantiles
        q01 = np.percentile(X_tr, 1, axis=0)
        q99 = np.percentile(X_tr, 99, axis=0)
        X_tr = np.clip(X_tr, q01, q99)
        X_te = np.clip(X_te, q01, q99)

        scaler = StandardScaler()
        Xs_tr = scaler.fit_transform(X_tr)
        Xs_te = scaler.transform(X_te)

        # 1. Ridge (heavily regularized linear)
        m_r = Ridge(alpha=500.0)
        m_r.fit(Xs_tr, y_reg[tr])
        pr_tr = m_r.predict(Xs_tr)
        pr_te = m_r.predict(Xs_te)
        pred_ridge[te] = pr_te

        # 2. Logistic Regression (heavily regularized)
        m_l = LogisticRegression(C=0.02, max_iter=500)
        m_l.fit(Xs_tr, y_cls[tr])
        pl_tr = m_l.predict_proba(Xs_tr)[:, 1]
        pl_te = m_l.predict_proba(Xs_te)[:, 1]
        pred_logreg[te] = pl_te

        # 3. Shallow HistGBDT (5-seed averaged, heavy regularization)
        ph_tr_acc = np.zeros(tr.sum())
        ph_te_acc = np.zeros(te.sum())
        for sd in range(5):
            m_h = HistGradientBoostingRegressor(
                max_depth=2, min_samples_leaf=80, l2_regularization=50.0,
                learning_rate=0.03, max_iter=120, random_state=100 + sd,
            )
            m_h.fit(X_tr, y_reg[tr])
            ph_tr_acc += m_h.predict(X_tr) / 5.0
            ph_te_acc += m_h.predict(X_te) / 5.0
        pred_hgb[te] = ph_te_acc

        # Standardize predictions using train distribution to blend fairly
        z_r_te = (pr_te - pr_tr.mean()) / max(pr_tr.std(), 1e-9)
        z_l_te = (pl_te - pl_tr.mean()) / max(pl_tr.std(), 1e-9)
        z_h_te = (ph_te_acc - ph_tr_acc.mean()) / max(ph_tr_acc.std(), 1e-9)
        z_r_tr = (pr_tr - pr_tr.mean()) / max(pr_tr.std(), 1e-9)
        z_l_tr = (pl_tr - pl_tr.mean()) / max(pl_tr.std(), 1e-9)
        z_h_tr = (ph_tr_acc - ph_tr_acc.mean()) / max(ph_tr_acc.std(), 1e-9)

        ens_tr = 0.45 * z_r_tr + 0.30 * z_l_tr + 0.25 * z_h_tr
        ens_te = 0.45 * z_r_te + 0.30 * z_l_te + 0.25 * z_h_te
        pred_ens[te] = ens_te

        for q in q_thresh_ens:
            q_thresh_ens[q][te] = float(np.quantile(ens_tr, q))
        for q in q_thresh_ridge:
            q_thresh_ridge[q][te] = float(np.quantile(pr_tr, q))

    print(f"\n=== PURGED WALK-FORWARD ML META-RANKER: {label} (Total pool={len(df)}, DEV={(entry_ts>=DEV_START_MS).sum()}) ===")
    # Quick diagnostic: OOS rank IC vs exact net bps
    dev_ok = (entry_ts >= DEV_START_MS) & np.isfinite(pred_ens)
    for m_nm, pr in [("Ridge", pred_ridge), ("LogReg", pred_logreg), ("HistGBDT", pred_hgb), ("Ensemble", pred_ens)]:
        ic_ex = pd.Series(pr[dev_ok]).corr(pd.Series(df.loc[dev_ok, "y_exact_net_bps"].to_numpy()), method="spearman")
        ic_nf = pd.Series(pr[dev_ok]).corr(pd.Series(df.loc[dev_ok, "y_nofund_net_bps"].to_numpy()), method="spearman")
        print(f"  OOS Spearman IC ({m_nm:8s}): vs exact_funded={ic_ex:+.4f}, vs no_fund={ic_nf:+.4f}")

    print(hdr)
    print("-" * len(hdr))
    out = []

    configs = [
        (f"{label}_Ridge_top35", pred_ridge, dev_ok & (pred_ridge >= q_thresh_ridge[0.65])),
        (f"{label}_Ridge_top25", pred_ridge, dev_ok & (pred_ridge >= q_thresh_ridge[0.75])),
        (f"{label}_Ridge_top15", pred_ridge, dev_ok & (pred_ridge >= q_thresh_ridge[0.85])),
        (f"{label}_Ens_top40",   pred_ens,   dev_ok & (pred_ens >= q_thresh_ens[0.60])),
        (f"{label}_Ens_top30",   pred_ens,   dev_ok & (pred_ens >= q_thresh_ens[0.70])),
        (f"{label}_Ens_top20",   pred_ens,   dev_ok & (pred_ens >= q_thresh_ens[0.80])),
        (f"{label}_Ens_top15",   pred_ens,   dev_ok & (pred_ens >= q_thresh_ens[0.85])),
    ]
    for nm, sc, mask in configs:
        for fn, sfx in [(False, ""), (True, "_wF")]:
            tdf, ts5, eq5 = run_scored_5m_portfolio(
                p1, p5, micro, df, mask, sc,
                tp_frac=tp_frac, sl_frac=sl_frac, max_hold_h=max_hold_h,
                use_exact_funding=fn, funding_mat=(funding_mat if fn else None),
            )
            m = evaluate_backtest(tdf, ts5, eq5, p5.ts_ms, btc_5m_close, DEV_START_MS, DEV_END_MS, DEV_H2_START_MS)
            m["name"] = nm + sfx
            m["funding_on"] = fn
            m["avg_fund_bps"] = round(float(tdf["funding_bps"].mean()), 1) if len(tdf) else 0.0
            out.append(m)
            print(
                f"{m['name']:34s} | {m['n']:4d} | {m['trades_per_day']:4.2f} | {m['wr_pct']:4.1f} | {m['pf']:4.2f} "
                f"| {m['pf_wo2']:4.2f} | {m['pf_h1']:4.2f} | {m['pf_h2']:4.2f} | {m['net_pct']:+6.1f} "
                f"| {m['max_dd_5m_pct']:+6.2f} | {m['months_pos']:2d}/{m['months_total']:2d} | {m['btc_corr']:+6.3f} "
                f"| {m['avg_gross_bps']:+4.0f}/{m['avg_cost_bps']:2.0f}/{m['avg_fund_bps']:+4.0f}/{m['avg_net_bps']:+4.0f}",
                flush=True,
            )
    return out


def main():
    out_dir = DATA_DIR / "results"
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    funding_mat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)
    btc_idx = p1.sym_to_idx["BTCUSDT"]
    btc_5m_close = p5.close[:, btc_idx]

    c0 = RelRevConfig(tier="B", hedge_mode="btc_beta", formation_days=21, rebalance_days=3)
    _, _, _, g_cache_b = run_rel_reversal_sim(p1, p5, micro, c0, return_graphs=True)

    hdr = (
        f"{'Experiment':34s} | {'N':>4s} | {'t/d':>4s} | {'WR%':>4s} | {'PF':>4s} | {'wo2':>4s} "
        f"| {'H1':>4s} | {'H2':>4s} | {'Net%':>6s} | {'DD5m%':>6s} | {'M+':>5s} | {'BTCr':>6s} | {'Gr/C/F/Nt bps':>18s}"
    )

    all_res = []
    print("\n=== PART A: CLEAN STRUCTURAL COMBINATIONS ON BO24 & FAST L=2h/3h (24 bps + EXACT FUNDING) ===")
    print(hdr)
    print("-" * len(hdr))

    base_bo24 = RelRevConfig(
        tier="B", direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.10,
        min_ret_4h_a_pct=0.09, tp_frac=0.50, sl_frac=1.00, max_hold_h=18,
        risk_per_trade_pct=0.40, max_concurrent_pairs=6,
    )
    base_l02 = RelRevConfig(
        tier="B", direction_mode="pump_fade", lookback_h=2, z_entry=4.5, min_spread_pct=0.09,
        tp_frac=0.50, sl_frac=0.90, max_hold_h=12,
        risk_per_trade_pct=0.40, max_concurrent_pairs=6,
    )

    part_a = [
        # BO24 fast holds + single/paired causal levers
        ("A1_BO24_h12_basZ-08",          replace(base_bo24, max_hold_h=12, max_basis_z_a=-0.8)),
        ("A2_BO24_h18_basZ-08",          replace(base_bo24, max_hold_h=18, max_basis_z_a=-0.8)),
        ("A3_BO24_h18_basZ-08_fund60",   replace(base_bo24, max_hold_h=18, max_basis_z_a=-0.8, max_funding_adverse_bps=60.0)),
        ("A4_BO24_h18_basZ-08_pb1h",     replace(base_bo24, max_hold_h=18, max_basis_z_a=-0.8, require_pullback_1h=True)),
        ("A5_BO24_h18_basZ-08_btc0",     replace(base_bo24, max_hold_h=18, max_basis_z_a=-0.8, min_btc_ret_4h=0.0)),
        ("A6_BO24_h18_pb1h_wk15",        replace(base_bo24, max_hold_h=18, require_pullback_1h=True, min_upper_wick_a=0.15)),
        ("A7_BO24_h18_btc0_oiA8",        replace(base_bo24, max_hold_h=18, min_btc_ret_4h=0.0, min_oi_chg_4h=0.08)),
        ("A8_BO24_h18_pms-04",           replace(base_bo24, max_hold_h=18, max_perp_minus_spot_a=-0.04)),
        # Fast L=2h parabolic blow-off (very low funding drag!)
        ("B1_L02_z45_s09_h12",           base_l02),
        ("B2_L02_z45_s09_h08",           replace(base_l02, max_hold_h=8)),
        ("B3_L02_z45_s09_h12_wk20",      replace(base_l02, min_upper_wick_a=0.20)),
        ("B4_L02_z45_s09_h12_basZ-08",   replace(base_l02, max_basis_z_a=-0.8)),
        ("B5_L02_z45_s09_h12_pb1h",      replace(base_l02, require_pullback_1h=True)),
        ("B6_L02_z45_s09_h12_btc0",      replace(base_l02, min_btc_ret_4h=0.0)),
        ("B7_L02_z45_s09_h12_fund45",    replace(base_l02, max_funding_adverse_bps=45.0)),
        ("B8_L02_z45_s09_h12_wk20_btc0", replace(base_l02, min_upper_wick_a=0.20, min_btc_ret_4h=0.0)),
        ("B9_L02_z50_s11_h12",           replace(base_l02, z_entry=5.0, min_spread_pct=0.11)),
        ("B10_L03_z45_s10_h12_wk20",     replace(base_l02, lookback_h=3, min_spread_pct=0.10, min_upper_wick_a=0.20)),
    ]

    for nm, cfg in part_a:
        for fn, sfx in [(False, ""), (True, "_wF")]:
            c = replace(cfg, use_exact_funding=fn)
            tdf, ts5, eq5, _ = run_rel_reversal_sim(
                p1, p5, micro, c,
                funding_df=(fdf if fn else None),
                precomputed_graphs=g_cache_b,
            )
            m = evaluate_backtest(tdf, ts5, eq5, p5.ts_ms, btc_5m_close, DEV_START_MS, DEV_END_MS, DEV_H2_START_MS)
            m["name"] = nm + sfx
            m["funding_on"] = fn
            m["avg_fund_bps"] = round(float(tdf["funding_bps"].mean()), 1) if len(tdf) else 0.0
            m["config"] = asdict(c)
            all_res.append(m)
            print(
                f"{m['name']:34s} | {m['n']:4d} | {m['trades_per_day']:4.2f} | {m['wr_pct']:4.1f} | {m['pf']:4.2f} "
                f"| {m['pf_wo2']:4.2f} | {m['pf_h1']:4.2f} | {m['pf_h2']:4.2f} | {m['net_pct']:+6.1f} "
                f"| {m['max_dd_5m_pct']:+6.2f} | {m['months_pos']:2d}/{m['months_total']:2d} | {m['btc_corr']:+6.3f} "
                f"| {m['avg_gross_bps']:+4.0f}/{m['avg_cost_bps']:2.0f}/{m['avg_fund_bps']:+4.0f}/{m['avg_net_bps']:+4.0f}",
                flush=True,
            )

    # --- PART B: Strictly Causal Purged Walk-Forward ML Meta-Ranker ---
    df_l24 = build_candidate_dataset(
        p1, p5, micro,
        lookback_h=24, z_entry=2.5, min_spread_pct=0.06,
        tp_frac=0.50, sl_frac=1.00, max_hold_h=18,
        funding_mat=funding_mat,
    )
    all_res.extend(run_purged_wf_ml(
        "WF_L24", df_l24, p1, p5, micro, funding_mat, btc_5m_close,
        tp_frac=0.50, sl_frac=1.00, max_hold_h=18, hdr=hdr,
    ))

    df_l02 = build_candidate_dataset(
        p1, p5, micro,
        lookback_h=2, z_entry=3.5, min_spread_pct=0.06,
        tp_frac=0.50, sl_frac=0.90, max_hold_h=12,
        funding_mat=funding_mat,
    )
    all_res.extend(run_purged_wf_ml(
        "WF_L02", df_l02, p1, p5, micro, funding_mat, btc_5m_close,
        tp_frac=0.50, sl_frac=0.90, max_hold_h=12, hdr=hdr,
    ))

    (out_dir / "phase3d_wf_meta_and_combos.json").write_text(json.dumps(all_res, indent=2))
    print(f"\n[Phase 3D] Saved {len(all_res)} runs -> {out_dir / 'phase3d_wf_meta_and_combos.json'}", flush=True)


if __name__ == "__main__":
    main()
