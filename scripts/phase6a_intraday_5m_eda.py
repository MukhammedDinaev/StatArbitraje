"""Phase 6A: Event-Gated 5-Minute Resolution Intraday Cross-Sectional Stat-Arb EDA
STRICTLY ON DEV ONLY (`split="dev"`, 2024-09-01 .. 2026-07-01 UTC).

Motivated by Phase 5A's discovery that blind 8h `btc_leadlag_2h` (+177% gross, BTCr +0.004)
and `rev_res_4h` (+161% gross, BTCr +0.008) produced massive gross market-neutral alpha
that was only killed by blind fee churn (-202% fees on flat periods).

Tests strictly causal 5m-bar event-gated Dollar- & BTC-Beta-Neutral `Long K / Short K` baskets
(100% FLAT during quiet bars -> zero fee churn, near-zero funding drag!):
  1. High-Amplitude Cross-Sectional Residual Reversal (`L = 15m, 30m, 1h, 2h, 4h`, `hold = 30m..6h`)
     gated by cross-sectional Top-K vs Bottom-K spread >= threshold (`4%, 6%, 8%, 12%`)
  2. BTC-Shock Cross-Sectional Lead-Lag (`|BTC_ret_L| >= 1.0%..2.5%`, Long laggards / Short overshooters)
  3. Asymmetric Intraday Extremes (Short top-K spiking alts vs Long calm median peers — basket version!)
  4. Audits EVERY single result at:
     - Gross bps/event, Net bps at 24 bps taker, Net bps at 40 bps stress, AND **`+5m` lag (`entry_lag_5m=1`)**!
     - Separately on DEV H1 (`2024-09..2025-07`) and DEV H2 (`2025-08..2026-06`)!
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from statarb.ch import DATA_DIR
from statarb.data_loader import DEV_H2_START_MS, load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.simulator import _build_funding_lookup
from statarb.validation import newey_west_sharpe, profit_factor
from statarb.xs_engine import compute_causal_btc_betas_1h


def run_event_basket_5m(
    p5_open: np.ndarray,
    p5_close: np.ndarray,
    ts_5m: np.ndarray,
    tier_1h: np.ndarray,
    betas_1h: np.ndarray,
    btc_idx: int,
    start_t5: int,
    end_t5: int,
    *,
    mode: str,               # "xs_rev" | "xs_mom" | "btc_leadlag" | "asym_short_spike"
    lookback_5m: int,        # e.g. 3 (15m), 6 (30m), 12 (1h), 24 (2h), 48 (4h)
    hold_5m: int,            # e.g. 6 (30m), 12 (1h), 24 (2h), 48 (4h), 72 (6h)
    k_side: int = 8,
    min_spread_pct: float = 0.06,   # min mean(top_K) - mean(bot_K) return spread to trigger event
    min_btc_move_pct: float = 0.0,  # >0: only trigger when |BTC_ret_L| >= thr
    fee_rt_bps: float = 24.0,       # 24 bps round-trip per pair dollar (6 bps/side * 4)
    entry_lag_5m: int = 0,          # 0 = open[t5+1]; 1 = open[t5+2] (+5m delay stress!)
    cooldown_5m: int | None = None, # default = hold_5m (non-overlapping clean events!)
) -> dict:
    """Strictly causal non-overlapping 5m-executed event-triggered Long K / Short K basket."""
    if cooldown_5m is None:
        cooldown_5m = hold_5m
    n_5m, n_sym = p5_close.shape
    btc_5m = p5_close[:, btc_idx].astype(np.float64)
    fee_rt = fee_rt_bps * 1e-4

    ev_ts = []
    ev_gross = []
    ev_net = []
    ev_btc = []

    t5 = max(start_t5, lookback_5m + 1)
    while t5 < end_t5 - hold_5m - entry_lag_5m - 2:
        h_prev = (t5 // 12) - 1  # STRICTLY CLOSED previous 1h bar for causal tier_mask & BTC beta!
        if h_prev < 0:
            t5 += 1
            continue

        # Fast BTC shock pre-filter (if enabled)
        pb_now = btc_5m[t5]
        pb_old = btc_5m[t5 - lookback_5m]
        if not (math.isfinite(pb_now) and pb_now > 0 and math.isfinite(pb_old) and pb_old > 0):
            t5 += 1
            continue
        r_btc_L = math.log(pb_now / pb_old)
        if min_btc_move_pct > 0 and abs(r_btc_L) < min_btc_move_pct:
            t5 += 1
            continue

        # Causal active coins at closed bar t5
        elig = tier_1h[h_prev].copy()
        elig[btc_idx] = False
        c_now = p5_close[t5].astype(np.float64)
        c_old = p5_close[t5 - lookback_5m].astype(np.float64)
        ok = elig & np.isfinite(c_now) & (c_now > 0) & np.isfinite(c_old) & (c_old > 0)
        ei = np.flatnonzero(ok)
        if len(ei) < max(20, 3 * k_side):
            t5 += 1
            continue

        r_L = np.log(c_now[ei] / c_old[ei])
        # Sanity clip obvious 5m single-tick glitches (> 80% in <= 4h)
        sane = np.abs(r_L) < 0.80
        ei = ei[sane]
        r_L = r_L[sane]
        if len(ei) < max(20, 3 * k_side):
            t5 += 1
            continue

        b_vec = betas_1h[h_prev, ei].astype(np.float64)
        resid_L = r_L - b_vec * r_btc_L

        if mode in ("xs_rev", "btc_leadlag"):
            # Long bottom-K residual (laggards / oversold), Short top-K residual (overshooters / overbought)
            score = -resid_L
        elif mode == "xs_mom":
            score = resid_L
        elif mode == "asym_short_spike":
            # Short top-K extreme positive resid spikes vs Long calm middle-K coins (|resid| smallest!)
            score = -resid_L
        else:
            raise ValueError(mode)

        order = np.argsort(score)[::-1]  # desc: best Longs first, best Shorts last
        if mode == "asym_short_spike":
            shorts = ei[order[-k_side:]]
            # Calm peers: K coins with resid closest to 0
            mid_ord = np.argsort(np.abs(resid_L))[:k_side]
            longs = ei[mid_ord]
            sp_mag = float(np.mean(resid_L[order[-k_side:]]) - np.mean(resid_L[mid_ord]))
        else:
            longs = ei[order[:k_side]]
            shorts = ei[order[-k_side:]]
            sp_mag = float(abs(np.mean(resid_L[order[-k_side:]]) - np.mean(resid_L[order[:k_side]])))

        if sp_mag < min_spread_pct:
            t5 += 1
            continue

        # Execute at open[t5 + 1 + entry_lag_5m], exit at open[entry_t5 + hold_5m]
        ent = t5 + 1 + entry_lag_5m
        ext = ent + hold_5m
        p_in = p5_open[ent].astype(np.float64)
        p_out = p5_open[ext].astype(np.float64)

        ok_L = np.isfinite(p_in[longs]) & (p_in[longs] > 0) & np.isfinite(p_out[longs]) & (p_out[longs] > 0)
        ok_S = np.isfinite(p_in[shorts]) & (p_in[shorts] > 0) & np.isfinite(p_out[shorts]) & (p_out[shorts] > 0)
        if ok_L.sum() < max(2, k_side // 2) or ok_S.sum() < max(2, k_side // 2):
            t5 += 1
            continue

        L_v = longs[ok_L]; S_v = shorts[ok_S]
        r_long = float(np.mean(p_out[L_v] / p_in[L_v] - 1.0))
        r_short = float(np.mean(p_out[S_v] / p_in[S_v] - 1.0))

        # Exact BTC-beta neutral leg weights: gL + gS = 1.0 (0.5L/0.5S pair-dollar convention -> 1.0 pair = 1.0L + 1.0S -> fee_rt = 24 bps)
        bL = float(np.mean(betas_1h[h_prev, L_v]))
        bS = float(np.mean(betas_1h[h_prev, S_v]))
        ratio = float(np.clip(bS / max(bL, 0.2), 0.70, 1.43))
        # Normalized so average leg size = 1.0 (pair gross = 2.0, fee = 6 bps/side * 4 = 24 bps)
        wS = 2.0 / (1.0 + ratio)
        wL = 2.0 - wS
        gross = 0.5 * (wL * r_long - wS * r_short)  # per 1.0 pair unit (1.0L + 1.0S => 24 bps fee on 1.0 pair unit)
        # Wait: keep 100% consistent with our 1-vs-1 convention!
        # In 1-vs-1: 1.0 Short A + 1.0 Long B => gross = r_L - r_S, fee = 6 bps * 4 = 24 bps!
        gross_pair = (wL * r_long - wS * r_short) * 0.5 * 2.0  # = wL*r_long - wS*r_short (gross notional = 2.0!)
        net_pair = gross_pair - fee_rt  # exact 24 bps RT on (1.0L + 1.0S) pair!

        r_btc_hold = float(p_out[btc_idx] / p_in[btc_idx] - 1.0) if (math.isfinite(p_in[btc_idx]) and math.isfinite(p_out[btc_idx])) else 0.0
        ev_ts.append(int(ts_5m[ent]))
        ev_gross.append(gross_pair * 1e4)
        ev_net.append(net_pair * 1e4)
        ev_btc.append(r_btc_hold * 1e4)

        t5 += cooldown_5m

    n = len(ev_net)
    if n < 20:
        return {"n": n, "pf": 0.0, "pf_h1": 0.0, "pf_h2": 0.0, "wr": 0.0, "gr_bps": 0.0, "nt_bps": 0.0, "btc_corr": 0.0}

    ts_a = np.array(ev_ts)
    gr_a = np.array(ev_gross)
    nt_a = np.array(ev_net)
    bt_a = np.array(ev_btc)
    h1 = ts_a < DEV_H2_START_MS
    h2 = ~h1
    pf_all = profit_factor(nt_a)
    pf_h1 = profit_factor(nt_a[h1]) if h1.sum() >= 5 else 0.0
    pf_h2 = profit_factor(nt_a[h2]) if h2.sum() >= 5 else 0.0
    bc = float(np.corrcoef(nt_a, bt_a)[0, 1]) if (nt_a.std() > 1e-9 and bt_a.std() > 1e-9) else 0.0
    # Equity curve at 0.5x pair notional (50% L + 50% S = 1.0 gross)
    eq = 1.0 + np.cumsum(nt_a * 1e-4 * 0.5)
    rm = np.maximum.accumulate(np.concatenate([[1.0], eq]))
    dd = float(np.min((np.concatenate([[1.0], eq]) - rm) / rm) * 100.0)
    return {
        "n": n, "wr": round(float((nt_a > 0).mean() * 100.0), 1),
        "pf": round(pf_all, 2), "pf_h1": round(pf_h1, 2), "pf_h2": round(pf_h2, 2),
        "gr_bps": round(float(gr_a.mean()), 1), "nt_bps": round(float(nt_a.mean()), 1),
        "net_eq_pct": round(float((eq[-1] - 1.0) * 100.0), 1), "dd_pct": round(dd, 2),
        "btc_corr": round(bc, 3),
    }


def main():
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    betas = compute_causal_btc_betas_1h(p1, micro, 504)
    btc_idx = p1.sym_to_idx["BTCUSDT"]

    # Load 5m open/close into contiguous float32 RAM (~400 MB) for ultra-fast scan
    p5_open = np.array(p5.open, dtype=np.float32)
    p5_close = np.array(p5.close, dtype=np.float32)
    start_t5 = p1.dev_start_idx * 12
    end_t5 = len(p5.ts_ms) - 1

    hdr = (
        f"{'Intraday 5m Event Basket (DEV 22m)':36s} | {'N':>5s} | {'WR%':>4s} | {'PF24':>4s} | {'H1':>4s} | {'H2':>4s} "
        f"| {'Gr':>5s} | {'Nt24':>5s} | {'PF40':>4s} | {'PF+5m':>5s} | {'Net%':>6s} | {'DD%':>6s} | {'BTCr':>6s}"
    )
    print("\n=== PHASE 6A: EVENT-GATED 5-MINUTE INTRADAY CROSS-SECTIONAL STAT-ARB EDA (DEV ONLY) ===")
    print(hdr); print("-" * len(hdr))

    configs = [
        # 1. Cross-Sectional Residual Reversal (L=15m..4h, high spread gates!)
        ("REV_B_L15m_H30m_sp4",  "B", "xs_rev",  3,  6, 8, 0.04, 0.0),
        ("REV_B_L15m_H1h_sp5",   "B", "xs_rev",  3, 12, 8, 0.05, 0.0),
        ("REV_B_L30m_H1h_sp6",   "B", "xs_rev",  6, 12, 8, 0.06, 0.0),
        ("REV_B_L30m_H2h_sp8",   "B", "xs_rev",  6, 24, 8, 0.08, 0.0),
        ("REV_B_L1h_H1h_sp8",    "B", "xs_rev", 12, 12, 8, 0.08, 0.0),
        ("REV_B_L1h_H2h_sp10",   "B", "xs_rev", 12, 24, 8, 0.10, 0.0),
        ("REV_B_L1h_H4h_sp12",   "B", "xs_rev", 12, 48, 8, 0.12, 0.0),
        ("REV_B_L2h_H2h_sp12",   "B", "xs_rev", 24, 24, 8, 0.12, 0.0),
        ("REV_B_L2h_H4h_sp15",   "B", "xs_rev", 24, 48, 8, 0.15, 0.0),
        ("REV_B_L4h_H4h_sp18",   "B", "xs_rev", 48, 48, 8, 0.18, 0.0),
        ("REV_B_L4h_H6h_sp22",   "B", "xs_rev", 48, 72, 8, 0.22, 0.0),
        ("REV_A_L1h_H2h_sp8",    "A", "xs_rev", 12, 24, 6, 0.08, 0.0),
        ("REV_A_L2h_H4h_sp12",   "A", "xs_rev", 24, 48, 6, 0.12, 0.0),
        # 2. Asymmetric Short Spikes vs Calm Median Basket (L=15m..4h)
        ("ASYM_B_L30m_H2h_sp5",  "B", "asym_short_spike",  6, 24, 6, 0.05, 0.0),
        ("ASYM_B_L1h_H2h_sp7",   "B", "asym_short_spike", 12, 24, 6, 0.07, 0.0),
        ("ASYM_B_L1h_H4h_sp9",   "B", "asym_short_spike", 12, 48, 6, 0.09, 0.0),
        ("ASYM_B_L2h_H4h_sp10",  "B", "asym_short_spike", 24, 48, 6, 0.10, 0.0),
        ("ASYM_B_L4h_H6h_sp14",  "B", "asym_short_spike", 48, 72, 6, 0.14, 0.0),
        # 3. BTC-Shock Lead-Lag (triggered ONLY on sudden BTC moves >= 1.0%..2.0%!)
        ("LL_B_L15m_H30m_btc10", "B", "btc_leadlag",  3,  6, 8, 0.02, 0.010),
        ("LL_B_L15m_H1h_btc15",  "B", "btc_leadlag",  3, 12, 8, 0.02, 0.015),
        ("LL_B_L30m_H1h_btc15",  "B", "btc_leadlag",  6, 12, 8, 0.03, 0.015),
        ("LL_B_L30m_H2h_btc20",  "B", "btc_leadlag",  6, 24, 8, 0.03, 0.020),
        ("LL_B_L1h_H2h_btc20",   "B", "btc_leadlag", 12, 24, 8, 0.04, 0.020),
        ("LL_B_L2h_H4h_btc25",   "B", "btc_leadlag", 24, 48, 8, 0.05, 0.025),
        ("LL_A_L30m_H1h_btc15",  "A", "btc_leadlag",  6, 12, 6, 0.02, 0.015),
        # 4. Short-Horizon Cross-Sectional Momentum (check opposite sign too!)
        ("MOM_B_L1h_H4h_sp10",   "B", "xs_mom", 12, 48, 8, 0.10, 0.0),
        ("MOM_B_L4h_H12h_sp18",  "B", "xs_mom", 48,144, 8, 0.18, 0.0),
    ]

    all_res = []
    for nm, tier, mode, L5, H5, k, sp, bthr in configs:
        tm = p1.in_tier_a if tier == "A" else p1.in_tier_b
        r24 = run_event_basket_5m(p5_open, p5_close, p5.ts_ms, tm, betas, btc_idx, start_t5, end_t5,
                                  mode=mode, lookback_5m=L5, hold_5m=H5, k_side=k, min_spread_pct=sp, min_btc_move_pct=bthr, fee_rt_bps=24.0, entry_lag_5m=0)
        r40 = run_event_basket_5m(p5_open, p5_close, p5.ts_ms, tm, betas, btc_idx, start_t5, end_t5,
                                  mode=mode, lookback_5m=L5, hold_5m=H5, k_side=k, min_spread_pct=sp, min_btc_move_pct=bthr, fee_rt_bps=40.0, entry_lag_5m=0)
        rlg = run_event_basket_5m(p5_open, p5_close, p5.ts_ms, tm, betas, btc_idx, start_t5, end_t5,
                                  mode=mode, lookback_5m=L5, hold_5m=H5, k_side=k, min_spread_pct=sp, min_btc_move_pct=bthr, fee_rt_bps=24.0, entry_lag_5m=1)
        rec = {"name": nm, **r24, "pf_40": r40["pf"], "pf_lag5m": rlg["pf"], "nt_lag5m": rlg["nt_bps"]}
        all_res.append(rec)
        print(
            f"{nm:36s} | {r24['n']:5d} | {r24['wr']:4.1f} | {r24['pf']:4.2f} | {r24['pf_h1']:4.2f} | {r24['pf_h2']:4.2f} "
            f"| {r24['gr_bps']:+5.0f} | {r24['nt_bps']:+5.0f} | {r40['pf']:4.2f} | {rlg['pf']:5.2f} "
            f"| {r24['net_eq_pct']:+6.1f} | {r24['dd_pct']:+6.2f} | {r24['btc_corr']:+6.3f}",
            flush=True,
        )

    (DATA_DIR / "results" / "phase6a_intraday_5m_eda.json").write_text(json.dumps(all_res, indent=2))
    print(f"\n[Phase 6A] Saved {len(all_res)} runs", flush=True)


if __name__ == "__main__":
    main()
