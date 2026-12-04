"""Placebo & falsification tests for crypto pairs trading (Time-Shift ±24h & Random-Pair distribution)."""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import pandas as pd

from statarb.data_loader import Panel1H, Panel5M
from statarb.microstructure import MicroFeatures1H, compute_micro_features
from statarb.pairs import PairSpec
from statarb.rel_reversal_pairs import RelRevConfig, run_rel_reversal_sim
from statarb.simulator import SimConfig, run_simulation
from statarb.spread import fast_adf_ou, fast_hurst_ghe, mad_scale, tls_beta
from statarb.validation import evaluate_backtest


def run_random_pair_placebos(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    micro: MicroFeatures1H,
    cfg: SimConfig,
    base_formations: dict[int, list[PairSpec]],
    eval_start_ms: int,
    eval_end_ms: int,
    h2_split_ms: int,
    *,
    n_seeds: int = 20,
    eval_start_h: int | None = None,
    eval_end_h: int | None = None,
) -> dict[str, Any]:
    """Random-Pair Placebo: at every rebalance `h`, replace formed pairs with random pairs
    from the same active liquidity tier (same pool size, same TLS beta & z-score/exit/risk engine).
    """
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    btc_5m_close = panel_5m.close[:, btc_idx]
    tier_mask = panel_1h.in_tier_a if cfg.tier.upper() == "A" else panel_1h.in_tier_b
    log_c = micro.log_close
    w_hours = cfg.formation_days * 24

    pfs = []
    sharpes = []
    nets = []
    ns = []

    for seed in range(n_seeds):
        rng = np.random.default_rng(10_000 + seed)
        rand_forms: dict[int, list[PairSpec]] = {}
        for h, orig_pairs in base_formations.items():
            act = np.flatnonzero(tier_mask[h])
            if cfg.exclude_btc_as_leg:
                act = act[act != btc_idx]
            if len(act) < 4 or not orig_pairs:
                rand_forms[h] = []
                continue
            win_lp = log_c[h - w_hours + 1:h + 1]
            target_n = len(orig_pairs)
            built: list[PairSpec] = []
            seen = set()
            attempts = 0
            while len(built) < target_n and attempts < target_n * 15:
                attempts += 1
                a_i, b_i = rng.choice(act, size=2, replace=False)
                a_i, b_i = int(a_i), int(b_i)
                key = (min(a_i, b_i), max(a_i, b_i))
                if key in seen:
                    continue
                seen.add(key)
                ya = win_lp[:, a_i]
                xb = win_lp[:, b_i]
                m = np.isfinite(ya) & np.isfinite(xb)
                if m.mean() < 0.95:
                    continue
                ya_c = ya[m]
                xb_c = xb[m]
                beta = float(tls_beta(xb_c, ya_c))
                if not (0.35 <= beta <= 2.85):
                    beta = 1.0
                sp_arr = ya_c - beta * xb_c
                alpha, sigma = mad_scale(sp_arr)
                if sigma < 1e-4:
                    continue
                adf_t, hl, vr_12, zc = fast_adf_ou(sp_arr)
                hl_use = float(min(48.0, max(6.0, hl))) if hl < 500 else 24.0
                r_obs = max(float(np.var(np.diff(sp_arr))), 1e-8)
                built.append(PairSpec(
                    leg_a=a_i, legs_b=(b_i,), weights_b=(1.0,),
                    beta=beta, alpha=float(alpha), sigma=float(sigma),
                    half_life=hl_use, adf_t=float(adf_t), hurst=0.5, vr_12=float(vr_12),
                    zero_crossings=int(zc), corr_resid=0.0,
                    beta_btc_a=1.0, beta_btc_b=1.0, residual_btc_beta=0.0,
                    r_obs=r_obs, score=float(rng.random()),
                ))
            rand_forms[h] = built

        tdf, ts5, eq5, _ = run_simulation(
            panel_1h, panel_5m, micro, cfg,
            eval_start_h=eval_start_h, eval_end_h=eval_end_h,
            precomputed_formations=rand_forms,
        )
        m = evaluate_backtest(tdf, ts5, eq5, panel_5m.ts_ms, btc_5m_close, eval_start_ms, eval_end_ms, h2_split_ms)
        pfs.append(m["pf"])
        sharpes.append(m["sharpe_nw"])
        nets.append(m["net_pct"])
        ns.append(m["n"])

    pfs_a = np.array(pfs, dtype=np.float64)
    sr_a = np.array(sharpes, dtype=np.float64)
    return {
        "n_seeds": n_seeds,
        "n_trades_med": float(np.median(ns)),
        "pf_median": round(float(np.median(pfs_a)), 3),
        "pf_p90": round(float(np.percentile(pfs_a, 90)), 3),
        "pf_max": round(float(np.max(pfs_a)), 3),
        "pf_all": [round(float(x), 3) for x in pfs_a],
        "sharpe_median": round(float(np.median(sr_a)), 2),
        "sharpe_p90": round(float(np.percentile(sr_a, 90)), 2),
        "net_median_pct": round(float(np.median(nets)), 2),
    }


def run_time_shift_placebo(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    cfg: SimConfig,
    base_formations: dict[int, list[PairSpec]],
    eval_start_ms: int,
    eval_end_ms: int,
    h2_split_ms: int,
    *,
    shift_hours: int = 24,
    eval_start_h: int | None = None,
    eval_end_h: int | None = None,
) -> dict[str, Any]:
    """Time-Shift Placebo: keep ONLY cross-parity pairs (even A vs odd B, or odd A vs even B)
    from `base_formations`, and shift ALL odd symbols by `shift_hours` (+24h or -24h).
    Thus 100% of evaluated pairs have leg B shifted by ±shift_hours relative to leg A, destroying
    synchronous cointegration while preserving single-asset autocorrelation and fat tails.
    """
    n_sym = len(panel_1h.symbols)
    odd_cols = np.arange(n_sym) % 2 == 1
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    odd_cols[btc_idx] = False

    # Filter base_formations strictly to cross-parity pairs so 100% of pairs are time-shifted
    cross_forms: dict[int, list[PairSpec]] = {}
    for h, plist in base_formations.items():
        cross_forms[h] = [
            sp for sp in plist
            if len(sp.legs_b) == 1 and ((sp.leg_a % 2) != (sp.legs_b[0] % 2))
        ]

    p1_sh = copy.copy(panel_1h)
    for fld in [
        "open", "high", "low", "close", "qv", "tb_qv", "spot_close", "spot_qv",
        "spot_tb_qv", "basis_last", "basis_mean", "oi_contracts", "oi_value",
        "ls_top_pos", "ls_global_cnt", "ls_taker", "in_tier_a", "in_tier_b",
    ]:
        arr = getattr(panel_1h, fld).copy()
        arr[:, odd_cols] = np.roll(arr[:, odd_cols], shift=shift_hours, axis=0)
        setattr(p1_sh, fld, arr)

    s5 = shift_hours * 12
    p5_sh = copy.copy(panel_5m)
    for fld in ["open", "high", "low", "close", "qv"]:
        arr = np.array(getattr(panel_5m, fld), copy=True)
        arr[:, odd_cols] = np.roll(arr[:, odd_cols], shift=s5, axis=0)
        setattr(p5_sh, fld, arr)

    micro_sh = compute_micro_features(p1_sh)
    tdf, ts5, eq5, _ = run_simulation(
        p1_sh, p5_sh, micro_sh, cfg,
        eval_start_h=eval_start_h, eval_end_h=eval_end_h,
        precomputed_formations=cross_forms,
    )
    btc_5m_close = panel_5m.close[:, btc_idx]
    m = evaluate_backtest(tdf, ts5, eq5, panel_5m.ts_ms, btc_5m_close, eval_start_ms, eval_end_ms, h2_split_ms)
    return {
        "shift_hours": shift_hours,
        "n": m["n"],
        "wr_pct": m["wr_pct"],
        "pf": m["pf"],
        "net_pct": m["net_pct"],
        "sharpe_nw": m["sharpe_nw"],
        "max_dd_5m_pct": m["max_dd_5m_pct"],
    }


def run_rel_rev_random_pair_placebos(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    micro: MicroFeatures1H,
    cfg: RelRevConfig,
    ref_trades_df: pd.DataFrame,
    eval_start_ms: int,
    eval_end_ms: int,
    h2_split_ms: int,
    *,
    n_seeds: int = 40,
) -> dict[str, Any]:
    """Equal-N Random-Pair Placebo for Track 2:
    At the EXACT same entry timestamps as `ref_trades_df`, open random active 1-vs-1 pairs
    (Short random A / Long random B) from the same liquidity tier, using identical spread-exit
    geometry (same `init_spread_abs`, `tp_frac`, `sl_frac`, `tp1_frac`, `max_hold_h`, `fee_side_bps`).
    Tests whether our dislocation + microstructure selection beats random market-neutral pairs.
    """
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    tier_mask = panel_1h.in_tier_a if cfg.tier.upper() == "A" else panel_1h.in_tier_b
    t0_5m = int(panel_5m.ts_ms[0])
    n_5m = len(panel_5m.ts_ms)
    fee_rt_unit = 2.0 * cfg.fee_side_bps * 1e-4

    # Extract exact entry bars & spread distances from reference trades
    entries = []
    for _, r in ref_trades_df.iterrows():
        et5 = int((int(r["entry_ts_ms"]) - t0_5m) // 300_000)
        h = max(0, (et5 // 12) - 1)
        abs_sp = float(r["init_spread_bps"]) * 1e-4
        entries.append((et5, h, abs_sp, float(r["beta"])))

    pfs = []
    wrs = []
    nets = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(20_000 + seed)
        pnls = []
        for et5, h, abs_sp, beta in entries:
            act = np.flatnonzero(tier_mask[h])
            act = act[act != btc_idx]
            if len(act) < 2:
                continue
            a_i, b_i = rng.choice(act, size=2, replace=False)
            pa0 = float(panel_5m.open[et5, a_i])
            pb0 = float(panel_5m.open[et5, b_i])
            if not (math.isfinite(pa0) and pa0 > 0 and math.isfinite(pb0) and pb0 > 0):
                continue
            sl_dist = max(0.01, cfg.sl_frac * abs_sp)
            tp_dist = cfg.tp_frac * abs_sp
            tp1_dist = cfg.tp1_frac * abs_sp if cfg.tp1_frac > 0 else 0.0
            notional_a = min((cfg.risk_per_trade_pct * 0.01) / sl_dist, cfg.max_pair_gross_notional / (1.0 + beta))
            notional_b = notional_a * beta

            max_t5 = min(n_5m - 2, et5 + cfg.max_hold_h * 12)
            pa_arr = panel_5m.close[et5:max_t5 + 1, a_i]
            pb_arr = panel_5m.close[et5:max_t5 + 1, b_i]

            rem = 1.0
            part_eq = 0.0
            be_armed = False
            exit_t5 = max_t5
            side = -1.0  # Short A / Long B (same direction as pump_fade)

            for k in range(len(pa_arr)):
                pa = float(pa_arr[k])
                pb = float(pb_arr[k])
                if not (math.isfinite(pa) and pa > 0 and math.isfinite(pb) and pb > 0):
                    continue
                sp_g = side * (math.log(pa / pa0) - beta * math.log(pb / pb0))
                if tp1_dist > 0 and not be_armed and sp_g >= tp1_dist:
                    nxt = et5 + k + 1
                    pa_n = float(panel_5m.open[nxt, a_i])
                    pb_n = float(panel_5m.open[nxt, b_i])
                    if math.isfinite(pa_n) and math.isfinite(pb_n):
                        part_eq = 0.5 * (side * notional_a * (pa_n / pa0 - 1.0) - side * notional_b * (pb_n / pb0 - 1.0))
                    rem = 0.5
                    be_armed = True
                if sp_g >= tp_dist or sp_g <= -sl_dist or (be_armed and sp_g <= cfg.be_buffer_bps * 1e-4):
                    exit_t5 = min(n_5m - 1, et5 + k + 1)
                    break

            pa_ex = float(panel_5m.open[exit_t5, a_i])
            pb_ex = float(panel_5m.open[exit_t5, b_i])
            if not (math.isfinite(pa_ex) and math.isfinite(pb_ex)):
                pa_ex, pb_ex = pa0, pb0
            rem_pnl = rem * (side * notional_a * (pa_ex / pa0 - 1.0) - side * notional_b * (pb_ex / pb0 - 1.0))
            fees = fee_rt_unit * (notional_a + notional_b)
            pnls.append((part_eq + rem_pnl - fees) * 100.0)

        pa_np = np.array(pnls, dtype=np.float64)
        pos = float(pa_np[pa_np > 0].sum())
        neg = float(-pa_np[pa_np < 0].sum())
        pfs.append(pos / max(neg, 1e-12))
        wrs.append(float((pa_np > 0).mean() * 100.0))
        nets.append(float(pa_np.sum()))

    pfs_a = np.array(pfs)
    return {
        "n_seeds": n_seeds,
        "pf_median": round(float(np.median(pfs_a)), 3),
        "pf_p90": round(float(np.percentile(pfs_a, 90)), 3),
        "pf_p95": round(float(np.percentile(pfs_a, 95)), 3),
        "pf_max": round(float(np.max(pfs_a)), 3),
        "wr_median_pct": round(float(np.median(wrs)), 1),
        "net_median_pct": round(float(np.median(nets)), 1),
        "pf_all": [round(float(x), 3) for x in pfs_a],
    }


def run_rel_rev_time_shift_placebo(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    cfg: RelRevConfig,
    eval_start_ms: int,
    eval_end_ms: int,
    h2_split_ms: int,
    *,
    shift_hours: int = 24,
    eval_start_h: int | None = None,
    eval_end_h: int | None = None,
) -> dict[str, Any]:
    """Time-Shift Placebo for Track 2: shift odd symbols by `shift_hours` (+24h / -24h)
    and evaluate ONLY cross-parity pairs (where partner B is time-shifted by ±24h relative to A!).
    """
    n_sym = len(panel_1h.symbols)
    odd_cols = np.arange(n_sym) % 2 == 1
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    odd_cols[btc_idx] = False

    p1_sh = copy.copy(panel_1h)
    for fld in [
        "open", "high", "low", "close", "qv", "tb_qv", "spot_close", "spot_qv",
        "spot_tb_qv", "basis_last", "basis_mean", "oi_contracts", "oi_value",
        "ls_top_pos", "ls_global_cnt", "ls_taker", "in_tier_a", "in_tier_b",
    ]:
        arr = getattr(panel_1h, fld).copy()
        arr[:, odd_cols] = np.roll(arr[:, odd_cols], shift=shift_hours, axis=0)
        setattr(p1_sh, fld, arr)

    s5 = shift_hours * 12
    p5_sh = copy.copy(panel_5m)
    for fld in ["open", "high", "low", "close", "qv"]:
        arr = np.array(getattr(panel_5m, fld), copy=True)
        arr[:, odd_cols] = np.roll(arr[:, odd_cols], shift=s5, axis=0)
        setattr(p5_sh, fld, arr)

    micro_sh = compute_micro_features(p1_sh)
    # Build unshifted peer graph, filter to cross-parity pairs so 100% of pairs are time-shifted!
    micro_orig = compute_micro_features(panel_1h)
    _, _, _, orig_graphs = run_rel_reversal_sim(
        panel_1h, panel_5m, micro_orig, cfg,
        eval_start_h=eval_start_h, eval_end_h=eval_end_h, return_graphs=True,
    )
    cross_graphs = {}
    for h, (betas_b, pmap) in orig_graphs.items():
        new_pmap = {}
        for sa, plist in pmap.items():
            cross_p = [x for x in plist if (sa % 2) != (x[0] % 2)]
            if cross_p:
                new_pmap[sa] = cross_p
        cross_graphs[h] = (betas_b, new_pmap)

    tdf, ts5, eq5, _ = run_rel_reversal_sim(
        p1_sh, p5_sh, micro_sh, cfg,
        eval_start_h=eval_start_h, eval_end_h=eval_end_h,
        precomputed_graphs=cross_graphs,
    )
    btc_5m_close = panel_5m.close[:, btc_idx]
    m = evaluate_backtest(tdf, ts5, eq5, panel_5m.ts_ms, btc_5m_close, eval_start_ms, eval_end_ms, h2_split_ms)
    return {
        "shift_hours": shift_hours,
        "n": m["n"],
        "wr_pct": m["wr_pct"],
        "pf": m["pf"],
        "net_pct": m["net_pct"],
        "sharpe_nw": m["sharpe_nw"],
        "max_dd_5m_pct": m["max_dd_5m_pct"],
    }
