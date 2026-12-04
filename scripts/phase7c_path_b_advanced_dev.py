"""Phase 7C — Path B Advanced Directional Architectures (DEV ONLY `2024-09..2026-06`).

Strictly zero peeking at HIST (`2022-05..2023-05`) or FWD (`2026-07..2026-12`).
Tests 4 institutional directional families beyond generic symmetric CTA:
  - B6: Dual Momentum (Antonacci 2014) & Asymmetric Crypto Macro (Long BTC/Majors in bull,
        Cash or Short weak alts in bear, smooth multi-horizon BTC/Breadth regime).
  - B7: Event-Driven ATR-Breakout CTA with hard 5m initial stop & 5m trailing ATR stop.
  - B8: Spot-Led / Microstructure-Confirmed Directional Trend (spot CVD + OI + trend).
  - B9: Trend-Gated BTC-Dominance (Long BTC / Short Alt Basket ONLY when BTC/Alt ratio trends up!).

All tested at standard Binance Taker (`6 bps/side` = `12 bps` RT) + EXACT historical `binance.funding_rate`
+ continuous 5m MTM equity & drawdown (`target_vol_ann = 0.15`, hard target `DD5m <= 15%`).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from statarb.ch import DATA_DIR
from statarb.cta_engine import CTAConfig, _ema_2d, compute_cta_signals, run_cta_5m_sim
from statarb.data_loader import Panel1H, Panel5M, load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import MicroFeatures1H, _rolling_mean_std_2d, _rolling_sum_2d, compute_micro_features
from statarb.simulator import _build_funding_lookup
from statarb.validation import newey_west_sharpe, profit_factor


def _fmt_row(name: str, m: dict) -> str:
    return (
        f"{name:40s} | {m['net_pct']:+6.1f} | {m['gross_pct']:+6.1f} | {m['fee_pct']:+6.1f} | {m['fund_pct']:+6.1f} "
        f"| {m['turn_d']:4.2f} | {m['avg_gross']:4.2f} | {m['avg_net']:+5.2f} "
        f"| {m['dPF']:4.2f} | {m['wo2']:4.2f} | {m['H1']:4.2f}/{m['H2']:4.2f} "
        f"| {m['SR']:+5.2f} | {m['DD5m']:+6.2f} | {m['calmar']:+5.2f} | {m['M_pos']:>5s} | {m['BTCr']:+5.2f}"
    )


def run_custom_weight_cta_sim(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    micro: MicroFeatures1H,
    rebal_mask: np.ndarray,
    raw_w_sched: np.ndarray,
    funding_mat: np.ndarray | None,
    *,
    target_vol_ann: float = 0.15,
    max_gross: float = 1.50,
    vol_window_h: int = 336,
    min_trade_delta: float = 0.02,
    fee_side_bps: float = 6.0,
    entry_lag_5m: int = 0,
    use_exact_funding: bool = True,
    eval_start_h: int | None = None,
    eval_end_h: int | None = None,
) -> dict:
    """Exact 5m MTM simulator with causal portfolio vol-targeting on an arbitrary target weight schedule."""
    n_1h, n_sym = panel_1h.close.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    start_h = panel_1h.dev_start_idx if eval_start_h is None else eval_start_h
    end_h = n_1h - 1 if eval_end_h is None else min(eval_end_h, n_1h - 1)
    r1 = micro.ret_1h.astype(np.float64)

    start_t5 = start_h * 12
    end_t5 = min(len(panel_5m.ts_ms), (end_h + 1) * 12)
    eq_5m = np.full(end_t5 - start_t5, 1.0, dtype=np.float64)
    equity = 1.0
    qty = np.zeros(n_sym, dtype=np.float64)
    last_mark = np.zeros(n_sym, dtype=np.float64)
    fee_rate = fee_side_bps * 1e-4
    delist_f = 50e-4

    tot_gr = 0.0; tot_fee = 0.0; tot_fnd = 0.0; tot_turn = 0.0
    gross_h = []; net_h = []

    def _mark(p_row: np.ndarray) -> None:
        nonlocal equity, tot_gr
        oi = np.flatnonzero(qty != 0.0)
        if len(oi) == 0:
            return
        p = p_row[oi].astype(np.float64)
        v = np.isfinite(p) & (p > 0.0)
        if not np.any(v):
            return
        vi = oi[v]; pv = p[v]
        dp = float((qty[vi] * (pv - last_mark[vi])).sum())
        equity += dp; tot_gr += dp
        last_mark[vi] = pv

    for h in range(start_h, end_h + 1):
        for sub in range(12):
            t5 = h * 12 + sub
            if t5 >= end_t5:
                break
            _mark(panel_5m.close[t5])
            for j in np.flatnonzero(qty != 0.0):
                lv = int(panel_5m.last_valid_5m[j])
                if lv < end_t5 - 1 and t5 >= lv:
                    notl = abs(qty[j] * last_mark[j])
                    f = notl * (fee_rate + delist_f)
                    equity -= f; tot_fee += f; tot_turn += notl
                    qty[j] = 0.0
            eq_5m[t5 - start_t5] = equity

        exec_t5 = (h + 1) * 12
        trade_t5 = exec_t5 + entry_lag_5m
        if exec_t5 >= end_t5:
            break

        if use_exact_funding and np.any(qty != 0.0) and (h + 1) < n_1h:
            _mark(panel_5m.open[exec_t5])
            oi = np.flatnonzero(qty != 0.0)
            ts_next = int(panel_1h.ts_ms[h + 1])
            if funding_mat is not None and 1_672_531_200_000 <= ts_next < 1_790_812_800_000:
                fr = funding_mat[h + 1, oi]
            else:
                b_raw = panel_1h.basis_mean[h, oi].astype(np.float64)
                b_raw = np.where(np.isfinite(b_raw), np.clip(b_raw, -0.005, 0.005), 0.0)
                fr = (0.0001 + np.clip(b_raw - 0.0001, -0.0005, 0.0005)) / 8.0
            f_sum = float((-qty[oi] * last_mark[oi] * fr).sum())
            equity += f_sum; tot_fnd += f_sum

        if not rebal_mask[h] or trade_t5 >= end_t5:
            continue

        rw = raw_w_sched[h].astype(np.float64)
        tw = np.zeros(n_sym, dtype=np.float64)
        nz = np.flatnonzero(rw != 0.0)
        if len(nz) > 0:
            if target_vol_ann > 0.0:
                lo_h = max(0, h - vol_window_h + 1)
                R_win = np.nan_to_num(r1[lo_h:h + 1, nz], nan=0.0)
                port_r = R_win @ rw[nz]
                pvol = float(np.std(port_r) * math.sqrt(8760.0))
                scale = target_vol_ann / max(pvol, 0.08)
                w_sc = rw[nz] * scale
                g_tot = float(np.abs(w_sc).sum())
                if g_tot > max_gross:
                    w_sc *= (max_gross / g_tot)
                tw[nz] = w_sc
            else:
                tw[nz] = rw[nz]

        gross_h.append(float(np.abs(tw).sum()))
        net_h.append(float(tw.sum()))

        open_row = panel_5m.open[trade_t5]
        _mark(open_row)
        cur_val = qty * last_mark
        for j in range(n_sym):
            t_j = float(tw[j]); c_j = float(cur_val[j])
            if t_j == 0.0 and c_j == 0.0:
                continue
            p = float(open_row[j])
            if not (math.isfinite(p) and p > 0.0):
                continue
            dv = t_j - c_j
            if t_j != 0.0 and c_j != 0.0 and (t_j * c_j > 0.0) and abs(dv) < min_trade_delta:
                continue
            f = abs(dv) * fee_rate
            equity -= f; tot_fee += f; tot_turn += abs(dv)
            qty[j] = 0.0 if t_j == 0.0 else (qty[j] + dv / p)
            last_mark[j] = p

    _mark(panel_5m.close[end_t5 - 1])
    for j in np.flatnonzero(qty != 0.0):
        notl = abs(qty[j] * last_mark[j])
        f = notl * fee_rate
        equity -= f; tot_fee += f; tot_turn += notl
        qty[j] = 0.0
    eq_5m[-1] = equity

    ts_slice = panel_5m.ts_ms[start_t5:end_t5]
    days = max((int(ts_slice[-1]) - int(ts_slice[0])) / 86_400_000.0, 1.0)
    s_eq = pd.Series(eq_5m, index=pd.to_datetime(ts_slice, unit="ms", utc=True))
    d_eq = s_eq.resample("1D").last().dropna()
    d_pnl = d_eq.diff().dropna()
    d_arr = d_pnl.to_numpy(dtype=np.float64)
    h2_dt = pd.to_datetime(int(panel_1h.ts_ms[panel_1h.h2_start_idx]), unit="ms", utc=True)
    d_h1 = d_pnl[d_pnl.index < h2_dt].to_numpy(dtype=np.float64)
    d_h2 = d_pnl[d_pnl.index >= h2_dt].to_numpy(dtype=np.float64)
    rm = np.maximum.accumulate(eq_5m)
    dd = float(np.min((eq_5m - rm) / rm) * 100.0)
    ann_ret = (equity - 1.0) * (365.0 / days) * 100.0
    s_btc = pd.Series(panel_5m.close[start_t5:end_t5, btc_idx].astype(np.float64), index=s_eq.index)
    d_btc = s_btc.resample("1D").last().pct_change().dropna()
    jdf = pd.concat([d_pnl.rename("p"), d_btc.rename("b")], axis=1).dropna()
    bc = float(jdf["p"].corr(jdf["b"])) if len(jdf) > 5 and jdf["p"].std() > 1e-12 else 0.0
    m_eq = s_eq.resample("ME").last().dropna()
    m_ret = m_eq.diff().fillna(m_eq.iloc[0] - 1.0)
    m_pos = int((m_ret > 0).sum())
    top2_m = set(m_ret.nlargest(2).index.strftime("%Y-%m")) if len(m_ret) > 4 else set()
    d_wo2 = d_pnl[~d_pnl.index.strftime("%Y-%m").isin(top2_m)].to_numpy(dtype=np.float64)
    return {
        "net_pct": round((equity - 1.0) * 100.0, 1),
        "gross_pct": round(tot_gr * 100.0, 1),
        "fee_pct": round(-tot_fee * 100.0, 1),
        "fund_pct": round(tot_fnd * 100.0, 1),
        "turn_d": round(tot_turn / days, 2),
        "avg_gross": round(float(np.mean(gross_h)) if gross_h else 0.0, 2),
        "avg_net": round(float(np.mean(net_h)) if net_h else 0.0, 2),
        "dPF": round(profit_factor(d_arr), 2),
        "wo2": round(profit_factor(d_wo2), 2),
        "H1": round(profit_factor(d_h1), 2) if len(d_h1) else 0.0,
        "H2": round(profit_factor(d_h2), 2) if len(d_h2) else 0.0,
        "SR": round(newey_west_sharpe(d_arr), 2),
        "DD5m": round(dd, 2),
        "calmar": round(ann_ret / max(abs(dd), 0.1), 2),
        "M_pos": f"{m_pos}/{len(m_ret)}",
        "BTCr": round(bc, 3),
    }


def run_event_atr_breakout_5m(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    micro: MicroFeatures1H,
    funding_mat: np.ndarray | None,
    *,
    tier: str = "A",
    top_n: int = 10,
    brk_h: int = 72,
    k_sl: float = 2.5,
    k_tr: float = 3.5,
    max_hold_h: int = 240,
    risk_per_trade: float = 0.008,
    max_concurrent: int = 6,
    short_ok: bool = True,
    spot_confirm: bool = False,
    fee_side_bps: float = 6.0,
) -> dict:
    """Event-driven discrete breakout CTA with strict 5m hard stop & 5m trailing ATR stop."""
    n_1h, n_sym = panel_1h.close.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    start_h = panel_1h.dev_start_idx
    end_h = n_1h - 1
    tier_mask = panel_1h.in_tier_a if tier.upper() == "A" else panel_1h.in_tier_b

    close = panel_1h.close.astype(np.float64)
    high = panel_1h.high.astype(np.float64)
    low = panel_1h.low.astype(np.float64)
    # Causal 24h ATR
    prev_c = np.vstack([close[:1], close[:-1]])
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    atr24 = pd.DataFrame(tr).rolling(24, min_periods=12).mean().to_numpy(dtype=np.float64)
    hi_brk = pd.DataFrame(high).rolling(brk_h, min_periods=brk_h // 2).max().shift(1).to_numpy(dtype=np.float64)
    lo_brk = pd.DataFrame(low).rolling(brk_h, min_periods=brk_h // 2).min().shift(1).to_numpy(dtype=np.float64)

    # Optional causal 24h spot taker imbalance confirmation
    s_dq = _rolling_sum_2d(2.0 * panel_1h.spot_tb_qv - panel_1h.spot_qv, 24)
    s_q = _rolling_sum_2d(panel_1h.spot_qv, 24)
    with np.errstate(divide="ignore", invalid="ignore"):
        spot_imb24 = np.where(s_q > 1e4, s_dq / s_q, 0.0)

    start_t5 = start_h * 12
    end_t5 = min(len(panel_5m.ts_ms), (end_h + 1) * 12)
    eq_5m = np.full(end_t5 - start_t5, 1.0, dtype=np.float64)

    equity = 1.0
    qty = np.zeros(n_sym, dtype=np.float64)
    last_mark = np.zeros(n_sym, dtype=np.float64)
    side = np.zeros(n_sym, dtype=np.int8)
    stop_px = np.zeros(n_sym, dtype=np.float64)
    trail_dist = np.zeros(n_sym, dtype=np.float64)
    peak_px = np.zeros(n_sym, dtype=np.float64)
    entry_h_arr = np.zeros(n_sym, dtype=np.int64)

    fee_rate = fee_side_bps * 1e-4
    tot_gr = 0.0; tot_fee = 0.0; tot_fnd = 0.0; tot_turn = 0.0
    n_trades = 0; gross_h = []; net_h = []

    def _close_pos(j: int, px: float, extra_fee: float = 0.0) -> None:
        nonlocal equity, tot_gr, tot_fee, tot_turn
        if qty[j] == 0.0:
            return
        dp = qty[j] * (px - last_mark[j])
        equity += dp; tot_gr += dp
        notl = abs(qty[j] * px)
        f = notl * (fee_rate + extra_fee)
        equity -= f; tot_fee += f; tot_turn += notl
        qty[j] = 0.0; side[j] = 0; last_mark[j] = px

    for h in range(start_h, end_h + 1):
        for sub in range(12):
            t5 = h * 12 + sub
            if t5 >= end_t5:
                break
            oi = np.flatnonzero(qty != 0.0)
            if len(oi) > 0:
                hi5 = panel_5m.high[t5]
                lo5 = panel_5m.low[t5]
                cl5 = panel_5m.close[t5]
                for j in oi:
                    h_p = float(hi5[j]); l_p = float(lo5[j]); c_p = float(cl5[j])
                    if not (math.isfinite(c_p) and c_p > 0.0):
                        continue
                    lv = int(panel_5m.last_valid_5m[j])
                    if lv < end_t5 - 1 and t5 >= lv:
                        _close_pos(int(j), c_p, extra_fee=50e-4)
                        continue
                    if side[j] == 1:
                        # Check stop BEFORE updating peak (conservative!)
                        if l_p <= stop_px[j]:
                            _close_pos(int(j), min(float(panel_5m.open[t5, j]), stop_px[j]))
                            continue
                        if h_p > peak_px[j]:
                            peak_px[j] = h_p
                            stop_px[j] = max(stop_px[j], peak_px[j] - trail_dist[j])
                    else:
                        if h_p >= stop_px[j]:
                            _close_pos(int(j), max(float(panel_5m.open[t5, j]), stop_px[j]))
                            continue
                        if l_p < peak_px[j]:
                            peak_px[j] = l_p
                            stop_px[j] = min(stop_px[j], peak_px[j] + trail_dist[j])
                    dp = qty[j] * (c_p - last_mark[j])
                    equity += dp; tot_gr += dp; last_mark[j] = c_p
            eq_5m[t5 - start_t5] = equity

        exec_t5 = (h + 1) * 12
        if exec_t5 >= end_t5:
            break

        # Exact funding
        if funding_mat is not None and np.any(qty != 0.0) and (h + 1) < n_1h:
            open_row = panel_5m.open[exec_t5]
            oi = np.flatnonzero(qty != 0.0)
            for j in oi:
                p = float(open_row[j])
                if math.isfinite(p) and p > 0.0:
                    dp = qty[j] * (p - last_mark[j])
                    equity += dp; tot_gr += dp; last_mark[j] = p
            f_sum = float((-qty[oi] * last_mark[oi] * funding_mat[h + 1, oi]).sum())
            equity += f_sum; tot_fnd += f_sum

        # Time stops at hour close -> execute at next 5m open
        open_row = panel_5m.open[exec_t5]
        for j in np.flatnonzero(qty != 0.0):
            if (h - entry_h_arr[j]) >= max_hold_h:
                p = float(open_row[j])
                if math.isfinite(p) and p > 0.0:
                    _close_pos(int(j), p)

        # New entries on causal Top-N universe
        n_open = int(np.count_nonzero(qty != 0.0))
        if n_open < max_concurrent:
            if top_n == 1:
                univ = np.array([btc_idx], dtype=np.int64)
            else:
                elig = np.flatnonzero(tier_mask[h])
                if top_n > 0 and len(elig) > top_n:
                    qv30 = np.nan_to_num(panel_1h.rolling_30d_daily_qv[h, elig], nan=0.0)
                    univ = elig[np.argsort(qv30)[::-1][:top_n]]
                else:
                    univ = elig

            for j in univ:
                if n_open >= max_concurrent:
                    break
                if qty[j] != 0.0:
                    continue
                c = float(close[h, j]); a = float(atr24[h, j])
                hb = float(hi_brk[h, j]); lb = float(lo_brk[h, j])
                p0 = float(open_row[j])
                if not (math.isfinite(c) and math.isfinite(a) and a > 0 and math.isfinite(hb) and math.isfinite(p0) and p0 > 0):
                    continue
                sd_new = 0
                if c > hb and (not spot_confirm or spot_imb24[h, j] > 0.01):
                    sd_new = 1
                elif short_ok and c < lb and (not spot_confirm or spot_imb24[h, j] < -0.01):
                    sd_new = -1
                if sd_new == 0:
                    continue

                stop_dist = k_sl * a
                # Risk-based sizing: risk_per_trade / (stop_dist / p0), capped at 0.25 notional
                notl = min(0.25, risk_per_trade / max(stop_dist / p0, 0.01))
                qty[j] = (sd_new * notl) / p0
                last_mark[j] = p0
                side[j] = sd_new
                peak_px[j] = p0
                trail_dist[j] = k_tr * a
                stop_px[j] = (p0 - stop_dist) if sd_new == 1 else (p0 + stop_dist)
                entry_h_arr[j] = h
                f = notl * fee_rate
                equity -= f; tot_fee += f; tot_turn += notl
                n_open += 1; n_trades += 1

        gross_h.append(float(np.abs(qty * last_mark).sum()))
        net_h.append(float((qty * last_mark).sum()))

    for j in np.flatnonzero(qty != 0.0):
        p = float(panel_5m.close[end_t5 - 1, j])
        _close_pos(int(j), p if math.isfinite(p) and p > 0 else last_mark[j])
    eq_5m[-1] = equity

    ts_slice = panel_5m.ts_ms[start_t5:end_t5]
    days = max((int(ts_slice[-1]) - int(ts_slice[0])) / 86_400_000.0, 1.0)
    s_eq = pd.Series(eq_5m, index=pd.to_datetime(ts_slice, unit="ms", utc=True))
    d_eq = s_eq.resample("1D").last().dropna()
    d_pnl = d_eq.diff().dropna()
    d_arr = d_pnl.to_numpy(dtype=np.float64)
    h2_dt = pd.to_datetime(int(panel_1h.ts_ms[panel_1h.h2_start_idx]), unit="ms", utc=True)
    d_h1 = d_pnl[d_pnl.index < h2_dt].to_numpy(dtype=np.float64)
    d_h2 = d_pnl[d_pnl.index >= h2_dt].to_numpy(dtype=np.float64)
    rm = np.maximum.accumulate(eq_5m)
    dd = float(np.min((eq_5m - rm) / rm) * 100.0)
    ann_ret = (equity - 1.0) * (365.0 / days) * 100.0
    s_btc = pd.Series(panel_5m.close[start_t5:end_t5, btc_idx].astype(np.float64), index=s_eq.index)
    d_btc = s_btc.resample("1D").last().pct_change().dropna()
    jdf = pd.concat([d_pnl.rename("p"), d_btc.rename("b")], axis=1).dropna()
    bc = float(jdf["p"].corr(jdf["b"])) if len(jdf) > 5 and jdf["p"].std() > 1e-12 else 0.0
    m_eq = s_eq.resample("ME").last().dropna()
    m_ret = m_eq.diff().fillna(m_eq.iloc[0] - 1.0)
    m_pos = int((m_ret > 0).sum())
    top2_m = set(m_ret.nlargest(2).index.strftime("%Y-%m")) if len(m_ret) > 4 else set()
    d_wo2 = d_pnl[~d_pnl.index.strftime("%Y-%m").isin(top2_m)].to_numpy(dtype=np.float64)
    return {
        "net_pct": round((equity - 1.0) * 100.0, 1),
        "gross_pct": round(tot_gr * 100.0, 1),
        "fee_pct": round(-tot_fee * 100.0, 1),
        "fund_pct": round(tot_fnd * 100.0, 1),
        "turn_d": round(tot_turn / days, 2),
        "avg_gross": round(float(np.mean(gross_h)) if gross_h else 0.0, 2),
        "avg_net": round(float(np.mean(net_h)) if net_h else 0.0, 2),
        "dPF": round(profit_factor(d_arr), 2),
        "wo2": round(profit_factor(d_wo2), 2),
        "H1": round(profit_factor(d_h1), 2) if len(d_h1) else 0.0,
        "H2": round(profit_factor(d_h2), 2) if len(d_h2) else 0.0,
        "SR": round(newey_west_sharpe(d_arr), 2),
        "DD5m": round(dd, 2),
        "calmar": round(ann_ret / max(abs(dd), 0.1), 2),
        "M_pos": f"{m_pos}/{len(m_ret)}",
        "BTCr": round(bc, 3),
        "n_trades": n_trades,
    }


def main() -> None:
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)
    n_h, n_sym = p1.close.shape
    btc_idx = p1.sym_to_idx["BTCUSDT"]
    start_h = p1.dev_start_idx

    close = p1.close.astype(np.float64)
    log_c = np.where(close > 0, np.log(close), np.nan)
    _, vol_14d = _rolling_mean_std_2d(micro.ret_1h, 336, 72)
    vol_ann = np.maximum(vol_14d.astype(np.float64) * math.sqrt(8760.0), 0.20)

    # Causal BTC multi-horizon trend regime in [-1, +1]
    btc_log = log_c[:, btc_idx:btc_idx + 1]
    btc_vol = vol_14d[:, btc_idx]
    ema_b = {s: _ema_2d(btc_log, s)[:, 0] for s in (24, 72, 168, 336, 720)}
    # Smooth multi-horizon BTC trend score
    btc_tr_fast = np.tanh((ema_b[24] - ema_b[168]) / (np.maximum(btc_vol, 1e-4) * math.sqrt(168 * 0.25)))
    btc_tr_slow = np.tanh((ema_b[72] - ema_b[336]) / (np.maximum(btc_vol, 1e-4) * math.sqrt(336 * 0.25)))
    btc_tr_vslow = np.tanh((ema_b[168] - ema_b[720]) / (np.maximum(btc_vol, 1e-4) * math.sqrt(720 * 0.25)))
    btc_regime = (btc_tr_fast + btc_tr_slow + btc_tr_vslow) / 3.0

    # Trailing 14d & 30d returns for cross-sectional Dual Momentum ranking
    r14 = np.full((n_h, n_sym), np.nan, dtype=np.float64)
    r14[336:] = log_c[336:] - log_c[:-336]
    r30 = np.full((n_h, n_sym), np.nan, dtype=np.float64)
    r30[720:] = log_c[720:] - log_c[:-720]
    mom_rank_score = 0.5 * (r14 / (np.maximum(vol_14d, 1e-4) * math.sqrt(336))) + 0.5 * (r30 / (np.maximum(vol_14d, 1e-4) * math.sqrt(720)))

    # Causal BTC / Equal-Weight Tier A Alt Index ratio for Family B9
    alt_r1 = micro.ret_1h.astype(np.float64).copy()
    alt_r1[:, btc_idx] = np.nan
    alt_ew_r1 = np.nanmean(np.where(p1.in_tier_a, alt_r1, np.nan), axis=1)
    btc_vs_alt_r1 = np.nan_to_num(micro.ret_1h[:, btc_idx].astype(np.float64) - alt_ew_r1, nan=0.0)
    dom_log = np.cumsum(btc_vs_alt_r1)[:, None]
    dom_ema_f = _ema_2d(dom_log, 48)[:, 0]
    dom_ema_s = _ema_2d(dom_log, 240)[:, 0]
    dom_trend = (dom_ema_f > dom_ema_s).astype(np.float64)

    hdr = (
        f"{'Path B Advanced CTA (DEV 22m 12b+F)':40s} | {'Net%':>6s} | {'Gr%':>6s} | {'Fee%':>6s} | {'Fnd%':>6s} "
        f"| {'T/d':>4s} | {'AvgG':>4s} | {'AvgN':>5s} "
        f"| {'dPF':>4s} | {'wo2':>4s} | {'H1  /H2  ':>9s} "
        f"| {'SR':>5s} | {'DD5m%':>6s} | {'Calm':>5s} | {'M+':>5s} | {'BTCr':>5s}"
    )
    print("\n=== PHASE 7C: PATH B ADVANCED DIRECTIONAL (DUAL MOM / ASYM MACRO / ATR BRK / BTC-DOM, DEV ONLY) ===")
    print(hdr)
    print("-" * len(hdr))

    results = []

    def _build_dm_sched(mode: str, tier: str = "A", k: int = 8, rebal_h: int = 12, reg_thr: float = 0.10):
        tmask = p1.in_tier_a if tier == "A" else p1.in_tier_b
        rm = np.zeros(n_h, dtype=bool)
        rw = np.zeros((n_h, n_sym), dtype=np.float32)
        for h in range(start_h, n_h, rebal_h):
            rm[h] = True
            br = float(btc_regime[h])
            elig_m = tmask[h] & np.isfinite(mom_rank_score[h]) & np.isfinite(vol_ann[h])
            elig_alts = elig_m.copy(); elig_alts[btc_idx] = False
            alts = np.flatnonzero(elig_alts)
            if len(alts) < max(k * 2, 10):
                continue
            ord_desc = alts[np.argsort(mom_rank_score[h, alts])[::-1]]
            top_k = ord_desc[:k]
            bot_k = ord_desc[-k:]

            if mode == "DM_LONG_TOP_CASH":
                if br > reg_thr:
                    w = 1.0 / vol_ann[h, top_k]; w /= w.sum()
                    rw[h, top_k] = (w * br).astype(np.float32)
            elif mode == "DM_LONG_BTC_SHORT_ALTS":
                if br > reg_thr:
                    rw[h, btc_idx] = np.float32(br)
                elif br < -reg_thr:
                    w = 1.0 / vol_ann[h, bot_k]; w /= w.sum()
                    rw[h, bot_k] = (-w * abs(br)).astype(np.float32)
            elif mode == "DM_LONG_MAJ3_SHORT_ALTS":
                # Top-3 by 30d volume (causal majors) in bull; Short Bottom-K weak alts in bear!
                all_e = np.flatnonzero(elig_m)
                maj3 = all_e[np.argsort(np.nan_to_num(p1.rolling_30d_daily_qv[h, all_e], nan=0.0))[::-1][:3]]
                if br > reg_thr:
                    w = 1.0 / vol_ann[h, maj3]; w /= w.sum()
                    rw[h, maj3] = (w * br).astype(np.float32)
                elif br < -reg_thr:
                    w = 1.0 / vol_ann[h, bot_k]; w /= w.sum()
                    rw[h, bot_k] = (-w * abs(br)).astype(np.float32)
            elif mode == "DM_LONG_WIN_SHORT_LOSE":
                if br > reg_thr:
                    w = 1.0 / vol_ann[h, top_k]; w /= w.sum()
                    rw[h, top_k] = (w * br).astype(np.float32)
                elif br < -reg_thr:
                    w = 1.0 / vol_ann[h, bot_k]; w /= w.sum()
                    rw[h, bot_k] = (-w * abs(br)).astype(np.float32)
            elif mode == "SHORT_WEAK_ALTS_ALWAYS":
                w = 1.0 / vol_ann[h, bot_k]; w /= w.sum()
                rw[h, bot_k] = (-w).astype(np.float32)
            elif mode == "SHORT_WEAK_ALTS_BEAR_ONLY":
                if br < 0.0:
                    w = 1.0 / vol_ann[h, bot_k]; w /= w.sum()
                    rw[h, bot_k] = (-w).astype(np.float32)
            elif mode == "BTC_DOM_ALWAYS":
                # 50% Long BTC / 50% Short Bottom-K (or All) Alts
                w = 1.0 / vol_ann[h, bot_k]; w /= w.sum()
                rw[h, btc_idx] = np.float32(0.5)
                rw[h, bot_k] = (-0.5 * w).astype(np.float32)
            elif mode == "BTC_DOM_TREND_GATED":
                if dom_trend[h] > 0.5:
                    w = 1.0 / vol_ann[h, bot_k]; w /= w.sum()
                    rw[h, btc_idx] = np.float32(0.5)
                    rw[h, bot_k] = (-0.5 * w).astype(np.float32)
            elif mode == "BTC_DOM_ALLALTS_GATED":
                if dom_trend[h] > 0.5:
                    w = 1.0 / vol_ann[h, alts]; w /= w.sum()
                    rw[h, btc_idx] = np.float32(0.5)
                    rw[h, alts] = (-0.5 * w).astype(np.float32)
        return rm, rw

    # Family B6 & B9 runs
    dm_grid = [
        ("B6_DM_LongTop8A_Cash_R12h",          "DM_LONG_TOP_CASH",         "A",  8, 12, 0.10),
        ("B6_DM_LongBTC_ShortBot8A_R12h",      "DM_LONG_BTC_SHORT_ALTS",   "A",  8, 12, 0.10),
        ("B6_DM_LongBTC_ShortBot12B_R12h",     "DM_LONG_BTC_SHORT_ALTS",   "B", 12, 12, 0.10),
        ("B6_DM_LongBTC_ShortBot12B_R24h",     "DM_LONG_BTC_SHORT_ALTS",   "B", 12, 24, 0.10),
        ("B6_DM_LongMaj3_ShortBot8A_R12h",     "DM_LONG_MAJ3_SHORT_ALTS",  "A",  8, 12, 0.10),
        ("B6_DM_LongMaj3_ShortBot12B_R12h",    "DM_LONG_MAJ3_SHORT_ALTS",  "B", 12, 12, 0.10),
        ("B6_DM_LongWin8_ShortLose8A_R12h",    "DM_LONG_WIN_SHORT_LOSE",   "A",  8, 12, 0.10),
        ("B6_DM_LongWin12_ShortLose12B_R12h",  "DM_LONG_WIN_SHORT_LOSE",   "B", 12, 12, 0.10),
        ("B6_ShortWeak12B_Always_R24h",        "SHORT_WEAK_ALTS_ALWAYS",   "B", 12, 24, 0.00),
        ("B6_ShortWeak12B_BearOnly_R12h",      "SHORT_WEAK_ALTS_BEAR_ONLY","B", 12, 12, 0.00),
        ("B6_ShortWeak8A_BearOnly_R12h",       "SHORT_WEAK_ALTS_BEAR_ONLY","A",  8, 12, 0.00),
        ("B9_BTCDom_ShortBot12B_Always_R24h",  "BTC_DOM_ALWAYS",           "B", 12, 24, 0.00),
        ("B9_BTCDom_ShortBot12B_Gated_R24h",   "BTC_DOM_TREND_GATED",      "B", 12, 24, 0.00),
        ("B9_BTCDom_ShortBot8A_Gated_R24h",    "BTC_DOM_TREND_GATED",      "A",  8, 24, 0.00),
        ("B9_BTCDom_ShortAllA_Gated_R24h",     "BTC_DOM_ALLALTS_GATED",    "A",  8, 24, 0.00),
        ("B9_BTCDom_ShortAllB_Gated_R24h",     "BTC_DOM_ALLALTS_GATED",    "B", 12, 24, 0.00),
    ]
    for nm, mode, tier, k, reb_h, rthr in dm_grid:
        rm, rw = _build_dm_sched(mode, tier=tier, k=k, rebal_h=reb_h, reg_thr=rthr)
        m = run_custom_weight_cta_sim(p1, p5, micro, rm, rw, fmat, target_vol_ann=0.15)
        m["name"] = nm
        results.append(m)
        print(_fmt_row(nm, m), flush=True)

    # Family B7: Event-Driven ATR Breakout with Hard 5m Stop & Trailing Stop
    atr_grid = [
        ("B7_ATR_BTC_72h_SL25_TR35_LS",       "A",  1,  72, 2.5, 3.5, 240, 0.012, 1, True,  False),
        ("B7_ATR_BTC_168h_SL25_TR40_LS",      "A",  1, 168, 2.5, 4.0, 360, 0.012, 1, True,  False),
        ("B7_ATR_Top10A_72h_SL25_TR35_LS",    "A", 10,  72, 2.5, 3.5, 240, 0.006, 6, True,  False),
        ("B7_ATR_Top10A_120h_SL25_TR40_LS",   "A", 10, 120, 2.5, 4.0, 336, 0.006, 6, True,  False),
        ("B7_ATR_Top10A_168h_SL30_TR40_LS",   "A", 10, 168, 3.0, 4.0, 360, 0.006, 6, True,  False),
        ("B7_ATR_Top10A_72h_SpotConf_LS",     "A", 10,  72, 2.5, 3.5, 240, 0.006, 6, True,  True),
        ("B7_ATR_Top10A_120h_SpotConf_LS",    "A", 10, 120, 2.5, 4.0, 336, 0.006, 6, True,  True),
        ("B7_ATR_Top20A_120h_SL25_TR40_LS",   "A", 20, 120, 2.5, 4.0, 336, 0.005, 8, True,  False),
        ("B7_ATR_Top20B_120h_SL25_TR40_LS",   "B", 20, 120, 2.5, 4.0, 336, 0.005, 8, True,  False),
    ]
    for nm, tier, tn, bh, ksl, ktr, mh, rpt, mc, sok, sc in atr_grid:
        m = run_event_atr_breakout_5m(
            p1, p5, micro, fmat, tier=tier, top_n=tn, brk_h=bh, k_sl=ksl, k_tr=ktr,
            max_hold_h=mh, risk_per_trade=rpt, max_concurrent=mc, short_ok=sok, spot_confirm=sc,
        )
        m["name"] = nm
        results.append(m)
        print(_fmt_row(nm, m), flush=True)

    # Family B8: Spot-Led / Microstructure-Confirmed Trend (strictly from spot_klines + futures_klines)
    sigs = compute_cta_signals(p1, micro)
    s_dq72 = _rolling_sum_2d(2.0 * p1.spot_tb_qv - p1.spot_qv, 72)
    s_q72 = _rolling_sum_2d(p1.spot_qv, 72)
    with np.errstate(divide="ignore", invalid="ignore"):
        spot_of72 = np.where(s_q72 > 1e4, s_dq72 / s_q72, 0.0)
    spot_agree = np.where(sigs["cta_blend_all3"] * spot_of72 > 0, 1.0, 0.0).astype(np.float32)
    sig_spot_cta = (sigs["cta_blend_all3"] * spot_agree).astype(np.float32)
    for nm, tier, tn in [
        ("B8_SpotConf_Top10A_CTA_LS", "A", 10),
        ("B8_SpotConf_AllA_CTA_LS",   "A", 0),
        ("B8_SpotConf_AllB_CTA_LS",   "B", 0),
    ]:
        res = run_cta_5m_sim(p1, p5, micro, sig_spot_cta, fmat, CTAConfig(tier=tier, top_n=tn, rebalance_h=4, short_scale=1.0))
        m = {k: v for k, v in res["metrics"].items() if k != "monthly_mtm"}
        m["name"] = nm
        results.append(m)
        print(_fmt_row(nm, m), flush=True)

    out_path = DATA_DIR / "results" / "phase7c_path_b_advanced_dev.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[Phase 7C] Saved {len(results)} DEV runs to {out_path}", flush=True)


if __name__ == "__main__":
    main()
