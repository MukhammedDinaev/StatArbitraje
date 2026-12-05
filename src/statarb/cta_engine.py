"""Multi-Asset Directional CTA / Trend-Following / Breakout Engine (5-Minute Exact MTM).

Path B research engine testing institutional directional crypto strategies under strict realism:
  - Signals strictly causal (`<= h`) from `binance.futures_klines`, `binance.spot_klines`,
    `binance.futures_metrics` (ZERO `funding_rate` signal dependency).
  - Causal Top-N liquidity universe ranked by trailing 30d dollar volume `rolling_30d_daily_qv[h]`
    (delisted coins preserved, zero survivorship bias).
  - Exact portfolio-level causal volatility targeting using the trailing realized covariance of the
    current target weight vector (`port_vol_ann = std(R_trail @ w_raw) * sqrt(8760)`) so cross-coin
    crypto correlation spikes automatically throttle leverage to protect `5m MTM Max DD <= 15%`.
  - Standard Binance Taker fees (`6 bps/side` = `12 bps` round-trip per directional dollar; stress
    at `10 bps/side` = `20 bps` RT and `+5m` entry lag).
  - Exact hourly historical `binance.funding_rate` audit (with calibrated basis fallback outside
    funding coverage).
  - Exact continuous 5-minute MTM equity, drawdown, trade/leg accounting, and BTC benchmarks.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from statarb.data_loader import Panel1H, Panel5M
from statarb.microstructure import MicroFeatures1H, _rolling_mean_std_2d, _rolling_sum_2d
from statarb.validation import newey_west_sharpe, profit_factor


@dataclass
class CTAConfig:
    tier: str = "A"                     # "A" ($25M+) or "B" ($10M+)
    top_n: int = 10                     # Causal top-N by 30d volume (1=BTC only, 5, 10, 20, 0=all)
    include_btc: bool = True
    rebalance_h: int = 4                # Rebalance cadence in hours (1, 4, 8, 12, 24)
    short_scale: float = 1.0            # 1.0=Symmetric L/S, 0.5=Half-Short, 0.0=Long-Only+Cash
    target_vol_ann: float = 0.15        # Target annualized portfolio volatility (e.g. 0.15 = 15%)
    max_gross_leverage: float = 1.50    # Hard cap on total gross leverage
    max_coin_weight: float = 0.35       # Max single-coin notional weight (ignored if top_n <= 2)
    vol_window_h: int = 336             # 14d causal volatility & covariance window
    min_trade_delta: float = 0.02       # No-trade deadband (fraction of equity) to prevent churn
    # Costs & Stress
    fee_side_bps: float = 6.0           # 6 bps/side = 12 bps directional RT; 10 bps = 20 bps stress
    delist_penalty_bps: float = 50.0
    entry_lag_5m: int = 0               # 0 = next 5m open; 1 = +5m delay stress
    use_exact_funding: bool = True
    compounded: bool = False            # False=additive (fixed 1.0 base); True=compounded (scales with equity)
    rebal_phase_h: int = 0              # Phase offset in [0, rebalance_h-1] for cadence robustness audit
    funding_start_ms: int = 1_672_531_200_000  # 2023-01-01 00:00 UTC
    funding_end_ms: int = 1_790_812_800_000    # 2026-10-01 00:00 UTC


def _ema_2d(x: np.ndarray, span: int) -> np.ndarray:
    """Strictly causal 2D exponential moving average along axis=0, NaN-safe."""
    n_t, n_c = x.shape
    alpha = 2.0 / (span + 1.0)
    out = np.full((n_t, n_c), np.nan, dtype=np.float64)
    state = np.full(n_c, np.nan, dtype=np.float64)
    for t in range(n_t):
        row = x[t]
        ok = np.isfinite(row)
        init = ok & (~np.isfinite(state))
        upd = ok & np.isfinite(state)
        state[init] = row[init]
        state[upd] = alpha * row[upd] + (1.0 - alpha) * state[upd]
        out[t] = state
    return out


def compute_cta_signals(panel_1h: Panel1H, micro: MicroFeatures1H) -> dict[str, np.ndarray]:
    """Compute canonical institutional CTA / Trend / Breakout signal matrices in [-1, +1].

    100% strictly causal using ONLY `panel_1h` (futures_klines, spot_klines, futures_metrics).
    """
    close = panel_1h.close.astype(np.float64)
    high = panel_1h.high.astype(np.float64)
    low = panel_1h.low.astype(np.float64)
    n_h, n_sym = close.shape
    log_c = np.where(close > 0.0, np.log(close), np.nan)

    # Causal 14d (336h) hourly return volatility
    _, vol_14d = _rolling_mean_std_2d(micro.ret_1h, 336, 72)
    vol_14d = np.maximum(vol_14d.astype(np.float64), 1e-4)

    # Precompute causal EMAs on log-price (scale-invariant!)
    spans = (8, 16, 32, 64, 128, 256, 512)
    emas = {s: _ema_2d(log_c, s) for s in spans}

    def _ewmac(fast: int, slow: int) -> np.ndarray:
        # Scale difference by volatility * sqrt(slow) so forecast has O(1) unit variance
        raw = (emas[fast] - emas[slow]) / (vol_14d * math.sqrt(slow * 0.25))
        return np.clip(np.tanh(raw * 0.8), -1.0, 1.0).astype(np.float32)

    ew_8_32 = _ewmac(8, 32)
    ew_16_64 = _ewmac(16, 64)
    ew_32_128 = _ewmac(32, 128)
    ew_64_256 = _ewmac(64, 256)
    ew_128_512 = _ewmac(128, 512)

    sigs: dict[str, np.ndarray] = {}

    # Family B1: Carver / AHL EWMAC Multi-Horizon Ensembles
    sigs["ewmac_fast"] = ((ew_8_32 + ew_16_64 + ew_32_128) / 3.0).astype(np.float32)
    sigs["ewmac_med"] = ((ew_16_64 + ew_32_128 + ew_64_256) / 3.0).astype(np.float32)
    sigs["ewmac_slow"] = ((ew_32_128 + ew_64_256 + ew_128_512) / 3.0).astype(np.float32)
    sigs["ewmac_all"] = ((ew_8_32 + ew_16_64 + ew_32_128 + ew_64_256 + ew_128_512) / 5.0).astype(np.float32)
    sigs["ewmac_32_128"] = ew_32_128
    sigs["ewmac_64_256"] = ew_64_256

    # Family B2: Classic Turtle / Donchian Channel Breakout (strictly causal prior highs/lows)
    df_hi = pd.DataFrame(high)
    df_lo = pd.DataFrame(low)

    def _donchian_state(entry_n: int, exit_n: int) -> np.ndarray:
        hi_en = df_hi.rolling(entry_n, min_periods=max(12, entry_n // 2)).max().shift(1).to_numpy(dtype=np.float64)
        lo_en = df_lo.rolling(entry_n, min_periods=max(12, entry_n // 2)).min().shift(1).to_numpy(dtype=np.float64)
        hi_ex = df_hi.rolling(exit_n, min_periods=max(6, exit_n // 2)).max().shift(1).to_numpy(dtype=np.float64)
        lo_ex = df_lo.rolling(exit_n, min_periods=max(6, exit_n // 2)).min().shift(1).to_numpy(dtype=np.float64)
        st = np.zeros((n_h, n_sym), dtype=np.float32)
        cur = np.zeros(n_sym, dtype=np.float32)
        for h in range(entry_n, n_h):
            c = close[h]
            ok = np.isfinite(c) & np.isfinite(hi_en[h]) & np.isfinite(lo_en[h])
            # Exits first
            exit_l = (cur > 0) & ok & (c < lo_ex[h])
            exit_s = (cur < 0) & ok & (c > hi_ex[h])
            cur[exit_l | exit_s | (~ok)] = 0.0
            # Entries
            ent_l = ok & (c > hi_en[h])
            ent_s = ok & (c < lo_en[h])
            cur[ent_l] = 1.0
            cur[ent_s] = -1.0
            st[h] = cur
        return st

    d48 = _donchian_state(48, 24)
    d120 = _donchian_state(120, 60)
    d240 = _donchian_state(240, 120)
    d480 = _donchian_state(480, 240)
    sigs["donch_48_24"] = d48
    sigs["donch_120_60"] = d120
    sigs["donch_240_120"] = d240
    sigs["donch_480_240"] = d480
    sigs["donch_ens"] = ((d48 + d120 + d240 + d480) / 4.0).astype(np.float32)

    # Family B3: Moskowitz-Ooi-Pedersen (2012) Time-Series Momentum (TSMOM)
    ts_parts = []
    for L in (24, 72, 168, 336, 720):
        rL = np.full((n_h, n_sym), np.nan, dtype=np.float64)
        rL[L:] = log_c[L:] - log_c[:-L]
        zL = rL / (vol_14d * math.sqrt(L))
        ts_L = np.clip(np.tanh(zL * 0.75), -1.0, 1.0).astype(np.float32)
        sigs[f"tsmom_{L}h"] = ts_L
        ts_parts.append(ts_L)
    sigs["tsmom_ens"] = (sum(ts_parts) / len(ts_parts)).astype(np.float32)
    sigs["tsmom_fast"] = ((ts_parts[0] + ts_parts[1] + ts_parts[2]) / 3.0).astype(np.float32)
    sigs["tsmom_slow"] = ((ts_parts[2] + ts_parts[3] + ts_parts[4]) / 3.0).astype(np.float32)

    # Family B4: Flow- & OI-Confirmed Trend (Trend * Perp/Spot Orderflow Confirmation)
    # Strictly from futures_klines (qv, tb_qv) + spot_klines (spot_qv, spot_tb_qv) + futures_metrics (oi)
    dq72 = _rolling_sum_2d(2.0 * panel_1h.tb_qv - panel_1h.qv, 72)
    q72 = _rolling_sum_2d(panel_1h.qv, 72)
    with np.errstate(divide="ignore", invalid="ignore"):
        of72 = np.where(q72 > 1e4, dq72 / q72, 0.0)
    of72_sign = np.clip(np.tanh(of72 / 0.06), -1.0, 1.0).astype(np.float32)
    # Require orderflow agreement (amplify when trend & taker flow align, halve when diverging!)
    agree = np.where(sigs["ewmac_med"] * of72_sign > 0, 1.0, 0.25)
    sigs["trend_of_confirm"] = (sigs["ewmac_med"] * agree).astype(np.float32)
    # Pure Trend + Donchian Blended CTA (classic institutional AHL/Man style!)
    sigs["cta_blend_ew_donch"] = (0.5 * sigs["ewmac_med"] + 0.5 * sigs["donch_ens"]).astype(np.float32)
    sigs["cta_blend_all3"] = ((sigs["ewmac_med"] + sigs["donch_ens"] + sigs["tsmom_ens"]) / 3.0).astype(np.float32)

    # Family B5: Market-Breadth Regime-Managed Trend (strictly causal Tier A breadth!)
    above_168 = (log_c > emas[128]) & panel_1h.in_tier_a
    cnt_a = np.maximum(panel_1h.in_tier_a.sum(axis=1), 1)
    breadth = (above_168.sum(axis=1) / cnt_a).astype(np.float64)  # in [0, 1]
    # Regime multiplier: full size when market clearly trending (>0.65 or <0.35), cut to 0.20 in chop!
    reg_mult = np.where((breadth >= 0.65) | (breadth <= 0.35), 1.0, 0.20).astype(np.float32)
    sigs["cta_breadth_gated"] = (sigs["cta_blend_ew_donch"] * reg_mult[:, None]).astype(np.float32)

    # Pure Breakout-Compression (Low 24h vol vs 14d vol -> breakout)
    _, vol_24h = _rolling_mean_std_2d(micro.ret_1h, 24, 12)
    vol_ratio = np.where(vol_14d > 1e-4, vol_24h / vol_14d, 1.0)
    # Classic volatility-scaled breakout (Keltner channel: price vs EMA_64 ± 1.5 * vol * sqrt(64))
    z_kelt = (log_c - emas[64]) / (vol_14d * math.sqrt(64))
    kelt = np.where(z_kelt > 1.25, 1.0, np.where(z_kelt < -1.25, -1.0, 0.0)).astype(np.float32)
    sigs["keltner_64h"] = kelt
    # Volatility-expansion breakout (enter strong moves when vol expands out of compression)
    sigs["vol_exp_brk"] = (np.where(vol_ratio > 1.15, np.sign(z_kelt) * (np.abs(z_kelt) > 1.0), 0.0)).astype(np.float32)

    # Benchmark signal: Always Long (+1.0) for Vol-Targeted BTC / Equal-Weight Market Benchmark
    sigs["always_long"] = np.ones((n_h, n_sym), dtype=np.float32)

    return sigs


def run_cta_5m_sim(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    micro: MicroFeatures1H,
    signal_1h: np.ndarray,
    funding_mat: np.ndarray | None,
    cfg: CTAConfig,
    *,
    eval_start_h: int | None = None,
    eval_end_h: int | None = None,
    log_rebalances: bool = False,
) -> dict[str, Any]:
    """Run strictly causal 5-minute MTM simulation for a directional multi-asset CTA portfolio."""
    n_1h, n_sym = panel_1h.close.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    start_h = panel_1h.dev_start_idx if eval_start_h is None else eval_start_h
    end_h = n_1h - 1 if eval_end_h is None else min(eval_end_h, n_1h - 1)

    tier_mask = panel_1h.in_tier_a if cfg.tier.upper() == "A" else panel_1h.in_tier_b
    r1 = micro.ret_1h.astype(np.float64)
    _, vol_1h = _rolling_mean_std_2d(micro.ret_1h, cfg.vol_window_h, max(48, cfg.vol_window_h // 2))
    vol_ann_coin = np.maximum(vol_1h.astype(np.float64) * math.sqrt(8760.0), 0.20)  # floor at 20% ann vol

    start_t5 = start_h * 12
    end_t5 = min(len(panel_5m.ts_ms), (end_h + 1) * 12)
    eq_5m = np.full(end_t5 - start_t5, 1.0, dtype=np.float64)

    equity = 1.0
    qty = np.zeros(n_sym, dtype=np.float64)
    last_mark = np.zeros(n_sym, dtype=np.float64)
    missing_streak = np.zeros(n_sym, dtype=np.int32)
    fee_rate = cfg.fee_side_bps * 1e-4
    delist_f = cfg.delist_penalty_bps * 1e-4

    tot_gr = 0.0
    tot_fee = 0.0
    tot_fnd = 0.0
    tot_turn = 0.0
    n_delists = 0
    gross_hist = []
    net_exp_hist = []
    rebalance_log: list[dict[str, Any]] = []

    pending_trade_t5: int = -1
    pending_target_w: np.ndarray | None = None
    pending_sig_h: int = -1

    def _mark_all(p_row: np.ndarray) -> None:
        nonlocal equity, tot_gr
        oi = np.flatnonzero(qty != 0.0)
        if len(oi) == 0:
            return
        p = p_row[oi].astype(np.float64)
        v = np.isfinite(p) & (p > 0.0)
        if not np.any(v):
            return
        vi = oi[v]
        pv = p[v]
        dp = float((qty[vi] * (pv - last_mark[vi])).sum())
        equity += dp
        tot_gr += dp
        last_mark[vi] = pv

    for h in range(start_h, end_h + 1):
        for sub in range(12):
            t5 = h * 12 + sub
            if t5 >= end_t5:
                break

            # 1. Exact historical funding at the open of each new hour `h > start_h`
            if sub == 0 and h > start_h and cfg.use_exact_funding and np.any(qty != 0.0) and h < n_1h:
                _mark_all(panel_5m.open[t5])
                oi = np.flatnonzero(qty != 0.0)
                ts_cur = int(panel_1h.ts_ms[h])
                if funding_mat is not None and cfg.funding_start_ms <= ts_cur < cfg.funding_end_ms:
                    fr = funding_mat[h, oi]
                else:
                    b_raw = panel_1h.basis_mean[h - 1, oi].astype(np.float64)
                    b_raw = np.where(np.isfinite(b_raw), np.clip(b_raw, -0.02, 0.02), 0.0)
                    # True Binance perp funding formula (matches microstructure.py:126):
                    # F_8h = basis + clip(0.0001 - basis, -0.0005, +0.0005), amortized per 1h.
                    fr = (b_raw + np.clip(0.0001 - b_raw, -0.0005, 0.0005)) / 8.0
                f_sum = float((-qty[oi] * last_mark[oi] * fr).sum())
                equity += f_sum
                tot_fnd += f_sum

            # 2. Execute pending rebalance strictly at its scheduled 5m bar open (zero lookahead for any entry_lag_5m >= 0)
            if pending_target_w is not None and t5 == pending_trade_t5:
                open_row = panel_5m.open[t5]
                _mark_all(open_row)
                base_eq = max(equity, 0.1) if cfg.compounded else 1.0
                target_notl = pending_target_w * base_eq
                deadband_notl = cfg.min_trade_delta * base_eq
                cur_val = qty * last_mark
                ts_exec_ms = int(panel_5m.ts_ms[t5]) if log_rebalances else 0
                for j in range(n_sym):
                    tw_notl = float(target_notl[j])
                    cv = float(cur_val[j])
                    if tw_notl == 0.0 and cv == 0.0:
                        continue
                    p = float(open_row[j])
                    if not (math.isfinite(p) and p > 0.0):
                        continue
                    dv = tw_notl - cv
                    if tw_notl != 0.0 and cv != 0.0 and (tw_notl * cv > 0.0) and abs(dv) < deadband_notl:
                        continue
                    f = abs(dv) * fee_rate
                    equity -= f
                    tot_fee += f
                    tot_turn += abs(dv)
                    qty[j] = 0.0 if tw_notl == 0.0 else (qty[j] + dv / p)
                    last_mark[j] = p
                    missing_streak[j] = 0
                    if log_rebalances:
                        s_val = float(signal_1h[pending_sig_h, j])
                        rebalance_log.append({
                            "ts_ms": ts_exec_ms,
                            "symbol": panel_1h.symbols[j],
                            "signal_s": round(s_val if math.isfinite(s_val) else 0.0, 5),
                            "target_weight": round(float(pending_target_w[j]), 5),
                            "exec_price_open": round(p, 6),
                            "trade_notional": round(dv, 5),
                            "fee_frac": round(f, 6),
                        })
                pending_target_w = None
                pending_trade_t5 = -1
                pending_sig_h = -1

            # 3. Mark open positions to 5m bar close
            close_row = panel_5m.close[t5]
            _mark_all(close_row)

            # 4. Strictly causal delisting / halt guard (no future `last_valid_5m` lookup):
            #    if an open position has 12 consecutive missing 5m bars (1h halt/delist), force-exit with penalty.
            for j in np.flatnonzero(qty != 0.0):
                pc = float(close_row[j])
                if math.isfinite(pc) and pc > 0.0:
                    missing_streak[j] = 0
                else:
                    missing_streak[j] += 1
                    if missing_streak[j] >= 12:
                        notl = abs(qty[j] * last_mark[j])
                        f = notl * (fee_rate + delist_f)
                        equity -= f
                        tot_fee += f
                        tot_turn += notl
                        qty[j] = 0.0
                        missing_streak[j] = 0
                        n_delists += 1

            eq_5m[t5 - start_t5] = equity

        exec_t5 = (h + 1) * 12
        trade_t5 = exec_t5 + cfg.entry_lag_5m
        if exec_t5 >= end_t5:
            break

        if (h - start_h - cfg.rebal_phase_h) % cfg.rebalance_h != 0 or trade_t5 >= end_t5:
            continue

        # Select strictly causal universe at hour `h`
        if cfg.top_n == 1:
            univ = np.array([btc_idx], dtype=np.int64)
        else:
            elig_m = tier_mask[h].copy()
            if not cfg.include_btc:
                elig_m[btc_idx] = False
            elig = np.flatnonzero(elig_m & np.isfinite(signal_1h[h]) & np.isfinite(vol_1h[h]))
            if cfg.top_n > 0 and len(elig) > cfg.top_n:
                qv30 = np.nan_to_num(panel_1h.rolling_30d_daily_qv[h, elig], nan=0.0)
                top_order = np.argsort(qv30)[::-1][:cfg.top_n]
                univ = elig[top_order]
            else:
                univ = elig

        target_w = np.zeros(n_sym, dtype=np.float64)
        if len(univ) > 0:
            s_vec = signal_1h[h, univ].astype(np.float64)
            s_vec = np.where(np.isfinite(s_vec), s_vec, 0.0)
            # Apply short_scale (0.0 = Long-Only+Cash, 0.5 = Half-Short, 1.0 = Symmetric L/S)
            s_vec = np.where(s_vec < 0.0, s_vec * cfg.short_scale, s_vec)

            # Inverse-volatility raw risk weights
            w_raw = s_vec / vol_ann_coin[h, univ]
            # Normalize raw weights so max single-coin share is respected before portfolio vol scaling
            sum_abs = float(np.abs(w_raw).sum())
            if sum_abs > 1e-9:
                w_raw = w_raw / max(len(univ), 1)
                # Exact causal portfolio volatility using trailing `vol_window_h` return matrix!
                lo_h = max(0, h - cfg.vol_window_h + 1)
                R_win = np.nan_to_num(r1[lo_h:h + 1, univ], nan=0.0)
                port_r = R_win @ w_raw
                p_vol_ann = float(np.std(port_r) * math.sqrt(8760.0))
                if p_vol_ann > 1e-4:
                    # Floor effective vol using unit-strength portfolio vol * max(mean(|s|), 0.15)
                    # so near-zero signals (mean(|s|) < 0.15) are not amplified to full target_vol,
                    # while active regimes (mean(|s|) >= 0.15) target full portfolio volatility.
                    u_full = np.where(np.abs(s_vec) > 1e-6, np.sign(s_vec), 1.0) / (vol_ann_coin[h, univ] * max(len(univ), 1))
                    full_vol_ann = float(np.std(R_win @ u_full) * math.sqrt(8760.0))
                    denom_vol = max(p_vol_ann, full_vol_ann * max(float(np.mean(np.abs(s_vec))), 0.15), 0.08)
                    scale = cfg.target_vol_ann / denom_vol
                    w_scaled = w_raw * scale
                    # Cap individual coin weights unconditionally for multi-asset portfolios (top_n > 1)
                    if cfg.top_n > 1:
                        w_scaled = np.clip(w_scaled, -cfg.max_coin_weight, cfg.max_coin_weight)
                    # Cap total gross leverage
                    g_tot = float(np.abs(w_scaled).sum())
                    if g_tot > cfg.max_gross_leverage:
                        w_scaled *= (cfg.max_gross_leverage / g_tot)
                    target_w[univ] = w_scaled

        gross_hist.append(float(np.abs(target_w).sum()))
        net_exp_hist.append(float(target_w.sum()))

        # Schedule rebalance execution strictly for 5m bar `trade_t5` (executed inside 5m loop above)
        pending_trade_t5 = trade_t5
        pending_target_w = target_w
        pending_sig_h = h

    # Close at end
    _mark_all(panel_5m.close[end_t5 - 1])
    for j in np.flatnonzero(qty != 0.0):
        notl = abs(qty[j] * last_mark[j])
        f = notl * fee_rate
        equity -= f
        tot_fee += f
        tot_turn += notl
        qty[j] = 0.0
    eq_5m[-1] = equity

    # Standardized metrics
    ts_slice = panel_5m.ts_ms[start_t5:end_t5]
    days = max((int(ts_slice[-1]) - int(ts_slice[0])) / 86_400_000.0, 1.0)
    s_eq = pd.Series(eq_5m, index=pd.to_datetime(ts_slice, unit="ms", utc=True))
    d_eq = s_eq.resample("1D").last().dropna()
    d_pnl = d_eq.pct_change().dropna() if cfg.compounded else d_eq.diff().dropna()
    d_arr = d_pnl.to_numpy(dtype=np.float64)

    if 0 <= panel_1h.h2_start_idx < len(panel_1h.ts_ms):
        h2_dt = pd.to_datetime(int(panel_1h.ts_ms[panel_1h.h2_start_idx]), unit="ms", utc=True)
        d_h1 = d_pnl[d_pnl.index < h2_dt].to_numpy(dtype=np.float64)
        d_h2 = d_pnl[d_pnl.index >= h2_dt].to_numpy(dtype=np.float64)
    else:
        d_h1 = d_arr
        d_h2 = np.array([], dtype=np.float64)

    rm = np.maximum.accumulate(eq_5m)
    dd_5m = float(np.min((eq_5m - rm) / rm) * 100.0)
    dd_add_5m = float(np.min(eq_5m - rm) * 100.0)
    if cfg.compounded:
        ann_ret = ((max(equity, 1e-6) ** (365.0 / days)) - 1.0) * 100.0
        calmar = ann_ret / max(abs(dd_5m), 0.1)
    else:
        ann_ret = (equity - 1.0) * (365.0 / days) * 100.0
        calmar = ann_ret / max(abs(dd_add_5m), 0.1)

    s_btc = pd.Series(panel_5m.close[start_t5:end_t5, btc_idx].astype(np.float64), index=s_eq.index)
    d_btc = s_btc.resample("1D").last().pct_change().dropna()
    jdf = pd.concat([d_pnl.rename("p"), d_btc.rename("b")], axis=1).dropna()
    btc_corr = float(jdf["p"].corr(jdf["b"])) if len(jdf) > 5 and jdf["p"].std() > 1e-12 else 0.0

    m_eq = s_eq.resample("ME").last().dropna()
    m_ret = m_eq.diff().fillna(m_eq.iloc[0] - 1.0)
    m_pos = int((m_ret > 0).sum())
    if len(m_ret) > 4:
        top2_m = set(m_ret.nlargest(2).index.strftime("%Y-%m"))
        d_wo2 = d_pnl[~d_pnl.index.strftime("%Y-%m").isin(top2_m)].to_numpy(dtype=np.float64)
        pf_wo2 = profit_factor(d_wo2)
    else:
        pf_wo2 = profit_factor(d_arr)

    monthly_mtm = []
    btc_m = s_btc.resample("ME").last().dropna()
    btc_m_prev = s_btc.resample("ME").first().dropna()
    prev_eq = 1.0
    for dt_m, end_val in m_eq.items():
        ym = dt_m.strftime("%Y-%m")
        sub_d = d_pnl[d_pnl.index.strftime("%Y-%m") == ym].to_numpy(dtype=np.float64)
        sub_5m = s_eq[s_eq.index.strftime("%Y-%m") == ym].to_numpy(dtype=np.float64)
        if len(sub_5m) > 1:
            r_sub = np.maximum.accumulate(sub_5m)
            dd_m = float(np.min((sub_5m - r_sub) / r_sub) * 100.0)
        else:
            dd_m = 0.0
        b_ret = ((float(btc_m.loc[dt_m]) / float(btc_m_prev.loc[dt_m])) - 1.0) * 100.0 if dt_m in btc_m.index else 0.0
        monthly_mtm.append({
            "month": ym,
            "days": int(len(sub_d)),
            "daily_wr_pct": round(float((sub_d > 0).mean() * 100.0), 1) if len(sub_d) else 0.0,
            "daily_pf": round(profit_factor(sub_d), 2) if len(sub_d) else 0.0,
            "mtm_net_pct": round((float(end_val) - prev_eq) * 100.0, 2),
            "dd_5m_pct": round(dd_m, 2),
            "btc_ret_pct": round(b_ret, 1),
        })
        prev_eq = float(end_val)

    return {
        "eq_5m": eq_5m,
        "ts_5m": ts_slice,
        "rebalance_log": rebalance_log,
        "metrics": {
            "net_pct": round((equity - 1.0) * 100.0, 1),
            "gross_pct": round(tot_gr * 100.0, 1),
            "fee_pct": round(-tot_fee * 100.0, 1),
            "fund_pct": round(tot_fnd * 100.0, 1),
            "turn_d": round(tot_turn / days, 2),
            "avg_gross": round(float(np.mean(gross_hist)) if gross_hist else 0.0, 2),
            "avg_net": round(float(np.mean(net_exp_hist)) if net_exp_hist else 0.0, 2),
            "dPF": round(profit_factor(d_arr), 2),
            "wo2": round(pf_wo2, 2),
            "H1": round(profit_factor(d_h1), 2) if len(d_h1) else 0.0,
            "H2": round(profit_factor(d_h2), 2) if len(d_h2) else 0.0,
            "SR": round(newey_west_sharpe(d_arr), 2),
            "sH1": round(newey_west_sharpe(d_h1), 2) if len(d_h1) else 0.0,
            "sH2": round(newey_west_sharpe(d_h2), 2) if len(d_h2) else 0.0,
            "DD5m": round(dd_5m, 2),
            "dd_add_pct": round(dd_add_5m, 2),
            "calmar": round(calmar, 2),
            "M_pos": f"{m_pos}/{len(m_ret)}",
            "BTCr": round(btc_corr, 3),
            "n_delists": n_delists,
            "monthly_mtm": monthly_mtm,
        },
    }
