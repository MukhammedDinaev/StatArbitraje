"""Phase 3D-Alt: Test two orthogonal 1-vs-1 pair families on DEV (24 bps + EXACT FUNDING):

1. Family 3 — Carry-Positive Basis/Funding-Convergence 1-vs-1 Pairs:
   Uses ONLY futures_klines + spot_klines + futures_metrics (strictly causal basis_mean/basis_last)
   to trade pairs that RECEIVE funding carry instead of paying it:
     - Backwardation Long Carry: Long backwardated coin A (perp << spot) / Short calm peer B
       (variants: all, calm/non-pumping A, post-dump A, with basis-convergence exit)
     - Contango Short Carry: Short high-positive-basis coin A (crowded longs) / Long normal/neg-basis peer B
     - Symmetric Basis-Spread Carry: Long low-basis A / Short high-basis correlated peer B
   Audited with BOTH 24 bps taker fees AND exact historical Binance funding (`funding_rate`).

2. Family 4 — Ultra-Fast Intraday (L = 1h, 2h, 3h; hold = 4h..12h) Zero-Funding Dislocation Pairs:
   Short holding periods avoid 8h/4h funding settlements almost entirely; tests whether intraday
   relative dislocations clear 24 bps taker fees on Tier A and Tier B.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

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


@dataclass
class BasisCarryConfig:
    tier: str = "B"
    mode: str = "long_backw"       # "long_backw" | "short_contango" | "both_spread"
    min_basis_diff_bps: float = 25.0   # |basis_A - basis_B| in bps (8h rolling basis_mean!)
    min_abs_basis_a_bps: float = 20.0  # leg A's own basis magnitude in bps
    max_ret_24h_a_pct: float = 99.0    # for long_backw: filter out coins that just pumped (e.g. <= 0.05 or <= 0.0)
    min_ret_24h_a_pct: float = -99.0   # for short_contango: optionally require A pumped (e.g. >= 0.05)
    min_peer_corr: float = 0.25
    max_btc_beta_gap: float = 0.50
    partner_tier_a_only: bool = False
    basis_window_h: int = 8            # trailing hours for smooth basis (8h aligns with funding TWAP!)
    exit_basis_norm_bps: float = -999.0 # > -900: exit early when favorable basis shrinks below X bps
    tp_pct: float = 0.12               # spread TP (log units)
    sl_pct: float = 0.08               # spread SL (log units)
    max_hold_h: int = 48
    risk_per_trade_pct: float = 0.50
    max_pair_gross_notional: float = 0.40
    max_concurrent_pairs: int = 8
    max_pairs_per_coin: int = 1
    max_gross_leverage: float = 3.0
    cooldown_hours: int = 12
    fee_side_bps: float = 6.0
    delist_penalty_bps: float = 50.0
    use_exact_funding: bool = True


def run_basis_carry_sim(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    micro: MicroFeatures1H,
    cfg: BasisCarryConfig,
    *,
    funding_df: Any | None = None,
    precomputed_graphs: dict[int, tuple[np.ndarray, dict]] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Strictly causal 5m-executed Carry-Positive Basis/Funding Convergence 1-vs-1 pair simulator."""
    n_1h, n_sym = panel_1h.close.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    start_h = panel_1h.dev_start_idx
    end_h = n_1h - 1
    tier_mask = panel_1h.in_tier_a if cfg.tier.upper() == "A" else panel_1h.in_tier_b
    partner_mask = panel_1h.in_tier_a if cfg.partner_tier_a_only else tier_mask
    log_c = micro.log_close

    # Strictly causal 8h rolling mean of basis_mean (approximates Binance TWAP premium index!)
    bm = panel_1h.basis_mean.astype(np.float64) * 1e4  # in bps
    bl = panel_1h.basis_last.astype(np.float64) * 1e4
    bw = cfg.basis_window_h
    cs_b = np.vstack([np.zeros((1, n_sym)), np.cumsum(np.nan_to_num(bm, nan=0.0), axis=0)])
    cs_c = np.vstack([np.zeros((1, n_sym)), np.cumsum(np.isfinite(bm).astype(np.int32), axis=0)])
    idx = np.arange(n_1h)
    lo = np.maximum(0, idx - bw + 1)
    cnt = cs_c[idx + 1] - cs_c[lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        basis_twap_bps = np.where(cnt >= max(1, bw // 2), (cs_b[idx + 1] - cs_b[lo]) / cnt, np.nan)

    ret_24h = np.full((n_1h, n_sym), np.nan, dtype=np.float64)
    ret_24h[24:] = log_c[24:] - log_c[:-24]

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
    cooldown_until_h: dict[int, int] = {}
    peers_map: dict[int, list[tuple[int, float, float]]] = {}
    trades: list[dict[str, Any]] = []

    dummy_rel_cfg = RelRevConfig(
        tier=cfg.tier, hedge_mode="btc_beta", formation_days=21, rebalance_days=3,
        min_peer_corr=cfg.min_peer_corr, max_btc_beta_gap=cfg.max_btc_beta_gap,
    )

    def _inc_coin(pos: ActiveRelPos, delta: int) -> None:
        coin_usage[pos.leg_a] = coin_usage.get(pos.leg_a, 0) + delta
        for b in pos.legs_b:
            coin_usage[b] = coin_usage.get(b, 0) + delta

    def _close_pos(pos: ActiveRelPos, exit_t5: int, exit_row: np.ndarray, reason: str, extra_pen_bps: float = 0.0) -> None:
        nonlocal realized_eq
        _, raw_pnl = _pos_spread_and_pnl(pos, exit_row)
        fee_side = (cfg.fee_side_bps + extra_pen_bps) * 1e-4
        gross_rem = pos.notional_a + sum(pos.notionals_b)
        exit_fee = fee_side * gross_rem
        net_leg = raw_pnl - exit_fee
        total_net = net_leg - pos.fee_entry_eq + pos.funding_acc_eq
        realized_eq += net_leg
        denom = max(pos.notional_a, 1e-9)
        total_fees = pos.fee_entry_eq + exit_fee
        total_gross = total_net + total_fees - pos.funding_acc_eq
        trades.append({
            "pair": f"{panel_1h.symbols[pos.leg_a]}/{panel_1h.symbols[pos.legs_b[0]]}",
            "leg_a": panel_1h.symbols[pos.leg_a],
            "legs_b": panel_1h.symbols[pos.legs_b[0]],
            "side": pos.side,
            "entry_ts_ms": pos.entry_ts_ms,
            "exit_ts_ms": int(panel_5m.ts_ms[exit_t5]),
            "hold_h": (exit_t5 - pos.entry_t5) / 12.0,
            "beta": round(pos.beta, 4),
            "notional_a": round(pos.notional_a, 4),
            "gross_notional": round(gross_rem, 4),
            "gross_bps": round((total_gross / denom) * 1e4, 2),
            "cost_bps": round((total_fees / denom) * 1e4, 2),
            "funding_bps": round((pos.funding_acc_eq / denom) * 1e4, 2),
            "net_bps": round((total_net / denom) * 1e4, 2),
            "pnl_eq_pct": total_net * 100.0,
            "exit_reason": reason,
        })
        _inc_coin(pos, -1)
        del active_positions[pos.pair_key]
        cooldown_until_h[pos.leg_a] = (exit_t5 // 12) + cfg.cooldown_hours

    for h in range(start_h, end_h):
        # 5m execution & MTM loop
        for sub in range(12):
            t5 = h * 12 + sub
            if t5 >= end_t5:
                break
            close_row = panel_5m.close[t5]
            to_close = []
            for pos in list(active_positions.values()):
                if t5 < pos.entry_t5:
                    continue
                if any(t5 >= int(panel_5m.last_valid_5m[l]) for l in (pos.leg_a,) + pos.legs_b):
                    to_close.append((pos, t5, close_row, "delist", cfg.delist_penalty_bps))
                    continue
                sp_gain, _ = _pos_spread_and_pnl(pos, close_row)
                nxt = t5 + 1
                if nxt >= end_t5:
                    continue
                if sp_gain >= pos.tp_spread_gain:
                    to_close.append((pos, nxt, panel_5m.open[nxt], "tp_spread", 0.0))
                elif sp_gain <= -pos.sl_spread_loss:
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

        # Apply exact funding
        if cfg.use_exact_funding and active_positions:
            ts_next = int(panel_1h.ts_ms[h + 1]) if (h + 1) < n_1h else int(panel_1h.ts_ms[h] + 3_600_000)
            for pos in active_positions.values():
                if exec_t5 <= pos.entry_t5:
                    continue
                if funding_mat is not None and ts_next < funding_cutoff_ms and (h + 1) < n_1h:
                    fa = float(funding_mat[h + 1, pos.leg_a])
                    fb = float(funding_mat[h + 1, pos.legs_b[0]])
                    f_eq = -pos.side * pos.notional_a * fa + pos.side * pos.notionals_b[0] * fb
                else:
                    hour_utc = (ts_next // 3_600_000) % 24
                    if hour_utc in (0, 8, 16):
                        fa = float(micro.funding_proxy_8h[h, pos.leg_a])
                        fb = float(micro.funding_proxy_8h[h, pos.legs_b[0]])
                        fa = fa if math.isfinite(fa) else 0.0001
                        fb = fb if math.isfinite(fb) else 0.0001
                        f_eq = -pos.side * pos.notional_a * fa + pos.side * pos.notionals_b[0] * fb
                    else:
                        f_eq = 0.0
                pos.funding_acc_eq += f_eq
                realized_eq += f_eq

        # Optional hourly exit on basis normalization (executed at open[exec_t5])
        if cfg.exit_basis_norm_bps > -900.0 and active_positions:
            ex_open = panel_5m.open[exec_t5]
            for pos in list(active_positions.values()):
                if exec_t5 <= pos.entry_t5 + 12:
                    continue
                ba = float(bl[h, pos.leg_a])
                bb = float(bl[h, pos.legs_b[0]])
                if math.isfinite(ba) and math.isfinite(bb):
                    # Favorable carry diff: for side=+1 (Long A/Short B), want bb - ba > 0; for side=-1, ba - bb > 0
                    fav_diff = pos.side * (bb - ba)
                    if fav_diff <= cfg.exit_basis_norm_bps:
                        _close_pos(pos, exec_t5, ex_open, "basis_norm", 0.0)

        # Peer graph update every 3 days
        if (h - start_h) % 72 == 0:
            if precomputed_graphs is not None and h in precomputed_graphs:
                _, peers_map = precomputed_graphs[h]
            else:
                act = np.flatnonzero(tier_mask[h])
                _, peers_map = build_peer_graph_at_h(log_c, h, 21 * 24, act, btc_idx, dummy_rel_cfg)

        if len(active_positions) >= cfg.max_concurrent_pairs:
            continue

        entry_open = panel_5m.open[exec_t5]
        cands = []  # (prio, sa, sb, beta, side)
        for sa, plist in peers_map.items():
            if not tier_mask[h, sa]:
                continue
            if cooldown_until_h.get(sa, -1) > h or coin_usage.get(sa, 0) >= cfg.max_pairs_per_coin:
                continue
            ba = float(basis_twap_bps[h, sa])
            ba_now = float(bl[h, sa])
            pa_in = float(entry_open[sa])
            r24a = float(ret_24h[h, sa])
            if not (math.isfinite(ba) and math.isfinite(ba_now) and math.isfinite(pa_in) and pa_in > 0 and math.isfinite(r24a)):
                continue

            # Determine eligible carry direction(s) for leg A
            sides = []
            if cfg.mode in ("long_backw", "both_spread"):
                if ba <= -cfg.min_abs_basis_a_bps and ba_now <= -0.5 * cfg.min_abs_basis_a_bps:
                    if r24a <= cfg.max_ret_24h_a_pct and r24a >= cfg.min_ret_24h_a_pct:
                        sides.append(+1)  # Long A (collect negative funding!) / Short B
            if cfg.mode in ("short_contango", "both_spread"):
                if ba >= cfg.min_abs_basis_a_bps and ba_now >= 0.5 * cfg.min_abs_basis_a_bps:
                    if r24a <= cfg.max_ret_24h_a_pct and r24a >= cfg.min_ret_24h_a_pct:
                        sides.append(-1)  # Short A (collect positive funding!) / Long B
            if not sides:
                continue

            for side in sides:
                for sb, c_val, beta_h in plist[:5]:
                    if not partner_mask[h, sb] or coin_usage.get(sb, 0) >= cfg.max_pairs_per_coin:
                        continue
                    bb = float(basis_twap_bps[h, sb])
                    pb_in = float(entry_open[sb])
                    if not (math.isfinite(bb) and math.isfinite(pb_in) and pb_in > 0):
                        continue
                    fav_diff = side * (bb - ba)  # positive = favorable funding carry!
                    if fav_diff < cfg.min_basis_diff_bps:
                        continue
                    prio = fav_diff * (0.5 + max(0.0, c_val))
                    cands.append((prio, sa, sb, beta_h, side))

        if not cands:
            continue

        G = nx.Graph()
        emap = {}
        for c in cands:
            prio, sa, sb = c[0], c[1], c[2]
            key = (sa, sb) if sa < sb else (sb, sa)
            if key not in emap or prio > emap[key][0]:
                emap[key] = c
                G.add_edge(sa, sb, weight=prio)
        matching = nx.max_weight_matching(G, maxcardinality=False)
        selected = [emap[(u, v) if u < v else (v, u)] for u, v in matching]
        selected.sort(key=lambda x: x[0], reverse=True)

        cur_gross = sum((p.notional_a + sum(p.notionals_b)) for p in active_positions.values())
        for prio, sa, sb, beta_h, side in selected:
            if len(active_positions) >= cfg.max_concurrent_pairs:
                break
            if coin_usage.get(sa, 0) >= cfg.max_pairs_per_coin or coin_usage.get(sb, 0) >= cfg.max_pairs_per_coin:
                continue
            notional_a = min((cfg.risk_per_trade_pct * 0.01) / cfg.sl_pct, cfg.max_pair_gross_notional / (1.0 + beta_h))
            pair_gross = notional_a * (1.0 + beta_h)
            if cur_gross + pair_gross > cfg.max_gross_leverage:
                continue
            pa_in = float(entry_open[sa])
            pb_in = float(entry_open[sb])
            fee_entry = (cfg.fee_side_bps * 1e-4) * pair_gross
            realized_eq -= fee_entry
            cur_gross += pair_gross
            pk = (sa, (sb,))
            pos = ActiveRelPos(
                pair_key=pk, leg_a=sa, legs_b=(sb,), weights_b=(1.0,), side=side,
                entry_t5=exec_t5, entry_ts_ms=int(panel_5m.ts_ms[exec_t5]),
                entry_price_a=pa_in, entry_prices_b=(pb_in,),
                notional_a=notional_a, notionals_b=(notional_a * beta_h,),
                beta=beta_h, init_spread_abs=cfg.sl_pct,
                tp_spread_gain=cfg.tp_pct, sl_spread_loss=cfg.sl_pct, tp1_spread_gain=0.0,
                z_entry=prio, sigma_entry=0.0,
                fee_entry_eq=fee_entry, est_exit_fee_eq=fee_entry,
                max_exit_t5=exec_t5 + cfg.max_hold_h * 12,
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


def main():
    out_dir = DATA_DIR / "results"
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    btc_idx = p1.sym_to_idx["BTCUSDT"]
    btc_5m_close = p5.close[:, btc_idx]

    g_cache = {}
    for tier in ("A", "B"):
        c0 = RelRevConfig(tier=tier, hedge_mode="btc_beta", formation_days=21, rebalance_days=3)
        _, _, _, gc = run_rel_reversal_sim(p1, p5, micro, c0, return_graphs=True)
        g_cache[tier] = gc

    hdr = (
        f"{'Experiment':34s} | {'N':>4s} | {'t/d':>4s} | {'WR%':>4s} | {'PF':>4s} | {'wo2':>4s} "
        f"| {'H1':>4s} | {'H2':>4s} | {'Net%':>6s} | {'DD5m%':>6s} | {'M+':>5s} | {'BTCr':>6s} | {'Gr/C/F/Nt bps':>18s}"
    )

    all_res = []

    print("\n=== FAMILY 3: CARRY-POSITIVE BASIS/FUNDING-CONVERGENCE 1-vs-1 PAIRS (24 bps + EXACT FUNDING) ===")
    print(hdr)
    print("-" * len(hdr))

    f3_cfgs = [
        # Long Backwardation (collect negative funding!) / Short calm peer B
        ("F3_B_LongBackw_25_all_h48",       BasisCarryConfig(tier="B", mode="long_backw", min_abs_basis_a_bps=25, min_basis_diff_bps=25, max_hold_h=48)),
        ("F3_B_LongBackw_40_all_h48",       BasisCarryConfig(tier="B", mode="long_backw", min_abs_basis_a_bps=40, min_basis_diff_bps=40, max_hold_h=48)),
        ("F3_B_LongBackw_25_nopump_h48",    BasisCarryConfig(tier="B", mode="long_backw", min_abs_basis_a_bps=25, min_basis_diff_bps=25, max_ret_24h_a_pct=0.03, max_hold_h=48)),
        ("F3_B_LongBackw_25_dumped_h48",    BasisCarryConfig(tier="B", mode="long_backw", min_abs_basis_a_bps=25, min_basis_diff_bps=25, max_ret_24h_a_pct=-0.03, max_hold_h=48)),
        ("F3_B_LongBackw_25_nopump_norm5",  BasisCarryConfig(tier="B", mode="long_backw", min_abs_basis_a_bps=25, min_basis_diff_bps=25, max_ret_24h_a_pct=0.03, exit_basis_norm_bps=5.0, max_hold_h=72)),
        ("F3_A_LongBackw_20_nopump_h48",    BasisCarryConfig(tier="A", mode="long_backw", min_abs_basis_a_bps=20, min_basis_diff_bps=20, max_ret_24h_a_pct=0.03, max_hold_h=48)),
        # Short Contango (collect positive funding!) / Long normal or neg-basis peer B
        ("F3_B_ShortCont_12_all_h48",       BasisCarryConfig(tier="B", mode="short_contango", min_abs_basis_a_bps=12, min_basis_diff_bps=12, max_hold_h=48)),
        ("F3_B_ShortCont_12_pumped_h48",    BasisCarryConfig(tier="B", mode="short_contango", min_abs_basis_a_bps=12, min_basis_diff_bps=12, min_ret_24h_a_pct=0.05, max_hold_h=48)),
        ("F3_B_ShortCont_18_all_h48",       BasisCarryConfig(tier="B", mode="short_contango", min_abs_basis_a_bps=18, min_basis_diff_bps=18, max_hold_h=48)),
        ("F3_A_ShortCont_10_all_h48",       BasisCarryConfig(tier="A", mode="short_contango", min_abs_basis_a_bps=10, min_basis_diff_bps=10, max_hold_h=48)),
        # Symmetric Carry Spread (both sides receiving funding!)
        ("F3_B_BothCarry_20_h48",           BasisCarryConfig(tier="B", mode="both_spread", min_abs_basis_a_bps=20, min_basis_diff_bps=25, max_hold_h=48)),
        ("F3_B_BothCarry_30_h72",           BasisCarryConfig(tier="B", mode="both_spread", min_abs_basis_a_bps=30, min_basis_diff_bps=35, max_hold_h=72)),
    ]

    for name, cfg in f3_cfgs:
        tdf, ts5, eq5 = run_basis_carry_sim(p1, p5, micro, cfg, funding_df=fdf, precomputed_graphs=g_cache[cfg.tier])
        m = evaluate_backtest(tdf, ts5, eq5, p5.ts_ms, btc_5m_close, DEV_START_MS, DEV_END_MS, DEV_H2_START_MS)
        m["name"] = name
        m["avg_fund_bps"] = round(float(tdf["funding_bps"].mean()), 1) if len(tdf) else 0.0
        m["config"] = asdict(cfg)
        all_res.append(m)
        print(
            f"{m['name']:34s} | {m['n']:4d} | {m['trades_per_day']:4.2f} | {m['wr_pct']:4.1f} | {m['pf']:4.2f} "
            f"| {m['pf_wo2']:4.2f} | {m['pf_h1']:4.2f} | {m['pf_h2']:4.2f} | {m['net_pct']:+6.1f} "
            f"| {m['max_dd_5m_pct']:+6.2f} | {m['months_pos']:2d}/{m['months_total']:2d} | {m['btc_corr']:+6.3f} "
            f"| {m['avg_gross_bps']:+4.0f}/{m['avg_cost_bps']:2.0f}/{m['avg_fund_bps']:+4.0f}/{m['avg_net_bps']:+4.0f}",
            flush=True,
        )

    print("\n=== FAMILY 4: ULTRA-FAST ZERO-FUNDING DISLOCATION PAIRS (L=1h/2h/3h, hold=4h..12h, 24 bps + EXACT FUNDING) ===")
    print(hdr)
    print("-" * len(hdr))

    f4_cfgs = [
        ("F4_B_L01_pump_z40_s05_h06_wF", RelRevConfig(
            tier="B", direction_mode="pump_fade", lookback_h=1, z_entry=4.0, min_spread_pct=0.05,
            tp_frac=0.50, sl_frac=0.85, max_hold_h=6, risk_per_trade_pct=0.50, max_concurrent_pairs=6, use_exact_funding=True,
        )),
        ("F4_B_L01_pump_z45_s07_h08_wF", RelRevConfig(
            tier="B", direction_mode="pump_fade", lookback_h=1, z_entry=4.5, min_spread_pct=0.07,
            tp_frac=0.50, sl_frac=0.85, max_hold_h=8, risk_per_trade_pct=0.50, max_concurrent_pairs=6, use_exact_funding=True,
        )),
        ("F4_B_L01_both_z45_s06_h06_wF", RelRevConfig(
            tier="B", direction_mode="both", lookback_h=1, z_entry=4.5, min_spread_pct=0.06,
            tp_frac=0.50, sl_frac=0.85, max_hold_h=6, risk_per_trade_pct=0.50, max_concurrent_pairs=6, use_exact_funding=True,
        )),
        ("F4_B_L02_pump_z40_s07_h08_wF", RelRevConfig(
            tier="B", direction_mode="pump_fade", lookback_h=2, z_entry=4.0, min_spread_pct=0.07,
            tp_frac=0.50, sl_frac=0.85, max_hold_h=8, risk_per_trade_pct=0.50, max_concurrent_pairs=6, use_exact_funding=True,
        )),
        ("F4_B_L02_pump_z45_s09_h12_wF", RelRevConfig(
            tier="B", direction_mode="pump_fade", lookback_h=2, z_entry=4.5, min_spread_pct=0.09,
            tp_frac=0.55, sl_frac=0.85, max_hold_h=12, risk_per_trade_pct=0.50, max_concurrent_pairs=6, use_exact_funding=True,
        )),
        ("F4_B_L02_pump_z40_s07_wk20_h08", RelRevConfig(
            tier="B", direction_mode="pump_fade", lookback_h=2, z_entry=4.0, min_spread_pct=0.07,
            min_upper_wick_a=0.20, tp_frac=0.50, sl_frac=0.85, max_hold_h=8, risk_per_trade_pct=0.50, max_concurrent_pairs=6, use_exact_funding=True,
        )),
        ("F4_B_L03_pump_z40_s08_h12_wF", RelRevConfig(
            tier="B", direction_mode="pump_fade", lookback_h=3, z_entry=4.0, min_spread_pct=0.08,
            tp_frac=0.55, sl_frac=0.85, max_hold_h=12, risk_per_trade_pct=0.50, max_concurrent_pairs=6, use_exact_funding=True,
        )),
        ("F4_A_L02_pump_z40_s06_h08_wF", RelRevConfig(
            tier="A", direction_mode="pump_fade", lookback_h=2, z_entry=4.0, min_spread_pct=0.06,
            tp_frac=0.50, sl_frac=0.85, max_hold_h=8, risk_per_trade_pct=0.50, max_concurrent_pairs=6, use_exact_funding=True,
        )),
    ]

    for name, cfg in f4_cfgs:
        tdf, ts5, eq5, _ = run_rel_reversal_sim(p1, p5, micro, cfg, funding_df=fdf, precomputed_graphs=g_cache[cfg.tier])
        m = evaluate_backtest(tdf, ts5, eq5, p5.ts_ms, btc_5m_close, DEV_START_MS, DEV_END_MS, DEV_H2_START_MS)
        m["name"] = name
        m["avg_fund_bps"] = round(float(tdf["funding_bps"].mean()), 1) if len(tdf) else 0.0
        m["config"] = asdict(cfg)
        all_res.append(m)
        print(
            f"{m['name']:34s} | {m['n']:4d} | {m['trades_per_day']:4.2f} | {m['wr_pct']:4.1f} | {m['pf']:4.2f} "
            f"| {m['pf_wo2']:4.2f} | {m['pf_h1']:4.2f} | {m['pf_h2']:4.2f} | {m['net_pct']:+6.1f} "
            f"| {m['max_dd_5m_pct']:+6.2f} | {m['months_pos']:2d}/{m['months_total']:2d} | {m['btc_corr']:+6.3f} "
            f"| {m['avg_gross_bps']:+4.0f}/{m['avg_cost_bps']:2.0f}/{m['avg_fund_bps']:+4.0f}/{m['avg_net_bps']:+4.0f}",
            flush=True,
        )

    (out_dir / "phase3d_alt_families.json").write_text(json.dumps(all_res, indent=2))
    print(f"\n[Phase 3D-Alt] Saved {len(all_res)} runs -> {out_dir / 'phase3d_alt_families.json'}", flush=True)


if __name__ == "__main__":
    main()
