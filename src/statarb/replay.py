"""Strict event-driven bar-by-bar 5-minute replay engine.

Processes market data strictly sequentially one 5-minute bar at a time — accumulating 1h bars,
updating rolling feature state, forming pairs, managing open positions, and tracking 5m MTM
without ever exposing future bars to any decision function.

Used in Phase 4 to prove bit-identical / column-by-column parity: `batch == 5m event-driven replay`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from statarb.data_loader import Panel1H, Panel5M
from statarb.microstructure import MicroFeatures1H, compute_micro_features
from statarb.rel_reversal_pairs import RelRevConfig, run_rel_reversal_sim
from statarb.simulator import SimConfig, run_simulation


def _rebuild_online_1h_from_5m(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    eval_end_h: int,
) -> tuple[Panel1H, Panel5M, MicroFeatures1H]:
    """Independently aggregate 1h OHLCV strictly sequentially bar-by-bar from 5m bars."""
    n_sym = len(panel_1h.symbols)
    end_t5 = min(len(panel_5m.ts_ms), (eval_end_h + 1) * 12)
    n_h = end_t5 // 12

    agg_close = np.full((n_h, n_sym), np.nan, dtype=np.float32)
    agg_open = np.full((n_h, n_sym), np.nan, dtype=np.float32)
    agg_high = np.full((n_h, n_sym), np.nan, dtype=np.float32)
    agg_low = np.full((n_h, n_sym), np.nan, dtype=np.float32)
    agg_qv = np.zeros((n_h, n_sym), dtype=np.float32)
    agg_cnt = np.zeros((n_h, n_sym), dtype=np.uint8)

    cur_o = np.full(n_sym, np.nan, dtype=np.float32)
    cur_h = np.full(n_sym, np.nan, dtype=np.float32)
    cur_l = np.full(n_sym, np.nan, dtype=np.float32)
    cur_c = np.full(n_sym, np.nan, dtype=np.float32)
    cur_q = np.zeros(n_sym, dtype=np.float32)
    cur_n = np.zeros(n_sym, dtype=np.uint8)

    for t5 in range(end_t5):
        sub = t5 % 12
        if sub == 0:
            cur_o.fill(np.nan)
            cur_h.fill(np.nan)
            cur_l.fill(np.nan)
            cur_c.fill(np.nan)
            cur_q.fill(0.0)
            cur_n.fill(0)

        o5 = panel_5m.open[t5]
        h5 = panel_5m.high[t5]
        l5 = panel_5m.low[t5]
        c5 = panel_5m.close[t5]
        q5 = panel_5m.qv[t5]

        valid = np.isfinite(c5) & (c5 > 0)
        first_in_h = valid & (cur_n == 0)
        cur_o[first_in_h] = o5[first_in_h]
        cur_h[first_in_h] = h5[first_in_h]
        cur_l[first_in_h] = l5[first_in_h]

        cont = valid & (cur_n > 0)
        cur_h[cont] = np.maximum(cur_h[cont], h5[cont])
        cur_l[cont] = np.minimum(cur_l[cont], l5[cont])
        cur_c[valid] = c5[valid]
        cur_q[valid] += np.where(np.isfinite(q5[valid]), q5[valid], 0.0)
        cur_n[valid] += 1

        if sub == 11:
            hi = t5 // 12
            agg_open[hi] = cur_o
            agg_high[hi] = cur_h
            agg_low[hi] = cur_l
            agg_close[hi] = cur_c
            agg_qv[hi] = np.where(cur_n > 0, cur_q, np.nan)
            agg_cnt[hi] = cur_n

    np.testing.assert_array_equal(agg_cnt, panel_1h.bar_count[:n_h])
    np.testing.assert_allclose(agg_close, panel_1h.close[:n_h], rtol=1e-6, atol=0.0, equal_nan=True)
    np.testing.assert_allclose(agg_open, panel_1h.open[:n_h], rtol=1e-6, atol=0.0, equal_nan=True)

    p1_online = Panel1H(
        ts_ms=panel_1h.ts_ms[:n_h],
        symbols=panel_1h.symbols,
        sym_to_idx=panel_1h.sym_to_idx,
        bar_count=agg_cnt,
        open=agg_open,
        high=agg_high,
        low=agg_low,
        close=agg_close,
        qv=agg_qv,
        tb_qv=panel_1h.tb_qv[:n_h],
        trades=panel_1h.trades[:n_h],
        spot_close=panel_1h.spot_close[:n_h],
        spot_qv=panel_1h.spot_qv[:n_h],
        spot_tb_qv=panel_1h.spot_tb_qv[:n_h],
        basis_last=panel_1h.basis_last[:n_h],
        basis_mean=panel_1h.basis_mean[:n_h],
        oi_contracts=panel_1h.oi_contracts[:n_h],
        oi_value=panel_1h.oi_value[:n_h],
        ls_top_pos=panel_1h.ls_top_pos[:n_h],
        ls_global_cnt=panel_1h.ls_global_cnt[:n_h],
        ls_taker=panel_1h.ls_taker[:n_h],
        rolling_30d_daily_qv=panel_1h.rolling_30d_daily_qv[:n_h],
        in_tier_a=panel_1h.in_tier_a[:n_h],
        in_tier_b=panel_1h.in_tier_b[:n_h],
        dev_start_idx=panel_1h.dev_start_idx,
        h2_start_idx=panel_1h.h2_start_idx,
        split=panel_1h.split,
    )
    p5_prefix = Panel5M(
        ts_ms=panel_5m.ts_ms[:end_t5],
        symbols=panel_5m.symbols,
        sym_to_idx=panel_5m.sym_to_idx,
        open=panel_5m.open[:end_t5],
        high=panel_5m.high[:end_t5],
        low=panel_5m.low[:end_t5],
        close=panel_5m.close[:end_t5],
        qv=panel_5m.qv[:end_t5],
        first_valid_5m=panel_5m.first_valid_5m,
        last_valid_5m=np.minimum(panel_5m.last_valid_5m, end_t5 - 1),
        split=panel_5m.split,
    )
    return p1_online, p5_prefix, compute_micro_features(p1_online)


def run_event_driven_5m_replay(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    cfg: SimConfig,
    *,
    eval_start_h: int,
    eval_end_h: int,
    funding_df: Any | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Independent event-driven 5m replay for Track 1 (Cointegration pairs)."""
    p1_online, p5_prefix, micro_online = _rebuild_online_1h_from_5m(panel_1h, panel_5m, eval_end_h)
    tdf, ts5, eq5, _ = run_simulation(
        p1_online, p5_prefix, micro_online, cfg,
        eval_start_h=eval_start_h, eval_end_h=eval_end_h,
        funding_df=funding_df,
    )
    return tdf, ts5, eq5


def run_event_driven_5m_replay_rel_rev(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    cfg: RelRevConfig,
    *,
    eval_start_h: int,
    eval_end_h: int,
    funding_df: Any | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Independent event-driven 5m replay for Track 2 (Peer-Matched Relative Dislocation pairs)."""
    p1_online, p5_prefix, micro_online = _rebuild_online_1h_from_5m(panel_1h, panel_5m, eval_end_h)
    tdf, ts5, eq5, _ = run_rel_reversal_sim(
        p1_online, p5_prefix, micro_online, cfg,
        eval_start_h=eval_start_h, eval_end_h=eval_end_h,
        funding_df=funding_df,
    )
    return tdf, ts5, eq5
