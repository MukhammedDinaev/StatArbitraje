"""Phase 5A: Comprehensive Unbiased Cross-Sectional Factor EDA on DEV ONLY (2024-09 .. 2026-06).

Tests ~65 clean, textbook, strictly causal crypto stat-arb factors from ONLY our 3 ClickHouse tables
(`futures_klines`, `spot_klines`, `futures_metrics`) inside our exact 5m MTM Dollar/BTC-Beta-Neutral
engine (`xs_engine.py`), audited strictly AFTER:
  - 24 bps taker round-trip fees (`6 bps/side` on every dollar of actual turnover)
  - EXACT historical `binance.funding_rate`
  - Causal delisting guard (`50 bps` penalty)

Ranks strictly by H1/H2 stability (`min(SR_H1, SR_H2)`) so ONLY genuine multi-regime factors advance.
Both `2022-05..2024-07` (HIST-LOCKBOX) and `2026-07..2026-12` (FWD-OOS) remain 100% untouched.
"""
from __future__ import annotations

import json
import numpy as np

from statarb.ch import DATA_DIR
from statarb.data_loader import load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.simulator import _build_funding_lookup
from statarb.xs_engine import (
    XSPortfolioConfig,
    compute_causal_btc_betas_1h,
    compute_xs_factor_library,
    run_xs_portfolio_sim,
)


def main():
    out_dir = DATA_DIR / "results"
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)
    betas = compute_causal_btc_betas_1h(p1, micro, 504)
    factors = compute_xs_factor_library(p1, micro, betas)
    print(f"[Phase 5A] Computed {len(factors)} strictly causal factors on DEV ({len(p1.ts_ms)}h x {len(p1.symbols)} syms)", flush=True)

    hdr = (
        f"{'Factor (Tier B, 24bps+EXACT_F)':32s} | {'Reb':>3s} | {'Net%':>6s} | {'Gr%':>6s} | {'Fee%':>5s} | {'Fnd%':>6s} "
        f"| {'T/d':>4s} | {'dPF':>4s} | {'wo2':>4s} | {'H1':>4s} | {'H2':>4s} | {'SR':>5s} | {'sH1':>5s} | {'sH2':>5s} "
        f"| {'DD5m%':>6s} | {'M+':>5s} | {'BTCr':>6s}"
    )
    print("\n=== PHASE 5A: ALL SINGLE CROSS-SECTIONAL FACTORS (TIER B, K=10, buf=1.75, gross=1.0, 24bps + EXACT FUNDING) ===")
    print(hdr)
    print("-" * len(hdr))

    all_res = []
    for fname, fmat_a in factors.items():
        # Match natural rebalance cadence to factor horizon (fast factors: 8h; medium/slow factors: 24h)
        is_fast = any(tok in fname for tok in ("_2h", "_4h", "_8h", "_12h", "leadlag"))
        reb = 8 if is_fast else 24
        cfg = XSPortfolioConfig(
            tier="B", k_side=10, buffer_mult=1.75, rebalance_h=reb,
            weight_mode="inv_vol", beta_neutral=True, target_gross_leverage=1.0,
            min_trade_delta=0.015, fee_side_bps=6.0, use_exact_funding=True,
        )
        res = run_xs_portfolio_sim(p1, p5, micro, fmat_a, cfg, betas_btc=betas, funding_mat=fmat)
        m = res["metrics"]
        d = res["pnl_decomp"]
        rec = {
            "factor": fname,
            "tier": "B",
            "rebalance_h": reb,
            "net_pct": d["net_pct"],
            "gross_pct": d["gross_pct"],
            "fee_pct": d["fee_pct"],
            "funding_pct": d["funding_pct"],
            "turnover_d": d["avg_daily_turnover"],
            "n_legs": m["n"],
            "leg_pf": m["pf"],
            "daily_pf": m["daily_pf"],
            "daily_pf_wo2": m["daily_pf_wo2"],
            "daily_pf_h1": m["daily_pf_h1"],
            "daily_pf_h2": m["daily_pf_h2"],
            "sharpe_nw": m["sharpe_nw"],
            "sharpe_nw_h1": m["sharpe_nw_h1"],
            "sharpe_nw_h2": m["sharpe_nw_h2"],
            "max_dd_5m_pct": m["max_dd_5m_pct"],
            "mtm_months_pos": m["mtm_months_pos"],
            "mtm_months_total": m["mtm_months_total"],
            "btc_corr": m["btc_corr"],
            "n_delists": d["n_delists"],
        }
        all_res.append(rec)
        print(
            f"{fname:32s} | {reb:2d}h | {d['net_pct']:+6.1f} | {d['gross_pct']:+6.1f} | {d['fee_pct']:+5.1f} | {d['funding_pct']:+6.1f} "
            f"| {d['avg_daily_turnover']:4.2f} | {m['daily_pf']:4.2f} | {m['daily_pf_wo2']:4.2f} | {m['daily_pf_h1']:4.2f} | {m['daily_pf_h2']:4.2f} "
            f"| {m['sharpe_nw']:+5.2f} | {m['sharpe_nw_h1']:+5.2f} | {m['sharpe_nw_h2']:+5.2f} "
            f"| {m['max_dd_5m_pct']:+6.2f} | {m['mtm_months_pos']:2d}/{m['mtm_months_total']:2d} | {m['btc_corr']:+6.3f}",
            flush=True,
        )

    # Sort & print TOP 15 H1/H2-consistent factors (including flipped sign if a factor is strong contrarian!)
    print("\n=== TOP 15 H1/H2-CONSISTENT POSITIVE FACTORS ON TIER B (sorted by min(sH1, sH2)) ===")
    ranked = sorted(all_res, key=lambda r: min(r["sharpe_nw_h1"], r["sharpe_nw_h2"]), reverse=True)
    for r in ranked[:15]:
        print(
            f"  {r['factor']:30s} ({r['rebalance_h']:2d}h) | Net={r['net_pct']:+6.1f}% (Gr {r['gross_pct']:+5.1f}, Fee {r['fee_pct']:+5.1f}, Fnd {r['funding_pct']:+5.1f}) "
            f"| dPF={r['daily_pf']:.2f} (wo2 {r['daily_pf_wo2']:.2f}, H1 {r['daily_pf_h1']:.2f}, H2 {r['daily_pf_h2']:.2f}) "
            f"| SR={r['sharpe_nw']:+.2f} (H1 {r['sharpe_nw_h1']:+.2f}, H2 {r['sharpe_nw_h2']:+.2f}) | DD={r['max_dd_5m_pct']:+.2f}% | M+={r['mtm_months_pos']}/22 | BTCr={r['btc_corr']:+.3f}"
        )

    print("\n=== BOTTOM 10 FACTORS (CHECK FOR STRONG INVERSE/CONTRARIAN ALPHA!) ===")
    ranked_neg = sorted(all_res, key=lambda r: max(r["sharpe_nw_h1"], r["sharpe_nw_h2"]))
    for r in ranked_neg[:10]:
        print(
            f"  {r['factor']:30s} ({r['rebalance_h']:2d}h) | Net={r['net_pct']:+6.1f}% (Gr {r['gross_pct']:+5.1f}, Fee {r['fee_pct']:+5.1f}, Fnd {r['funding_pct']:+5.1f}) "
            f"| SR={r['sharpe_nw']:+.2f} (H1 {r['sharpe_nw_h1']:+.2f}, H2 {r['sharpe_nw_h2']:+.2f}) | DD={r['max_dd_5m_pct']:+.2f}% | BTCr={r['btc_corr']:+.3f}"
        )

    # Also test Top 10 positive + Top 5 inverse on Tier A ($25M+) immediately!
    print("\n=== TIER A ($25M+) CROSS-CHECK OF TOP FACTORS (24bps + EXACT FUNDING) ===")
    top_names = [r["factor"] for r in ranked[:10]]
    tier_a_res = []
    for fname in top_names:
        is_fast = any(tok in fname for tok in ("_2h", "_4h", "_8h", "_12h", "leadlag"))
        reb = 8 if is_fast else 24
        cfg_a = XSPortfolioConfig(
            tier="A", k_side=8, buffer_mult=1.75, rebalance_h=reb,
            weight_mode="inv_vol", beta_neutral=True, target_gross_leverage=1.0,
            min_trade_delta=0.015, fee_side_bps=6.0, use_exact_funding=True,
        )
        res = run_xs_portfolio_sim(p1, p5, micro, factors[fname], cfg_a, betas_btc=betas, funding_mat=fmat)
        m = res["metrics"]
        d = res["pnl_decomp"]
        rec = {"factor": fname, "tier": "A", "rebalance_h": reb, **d, "daily_pf": m["daily_pf"], "daily_pf_wo2": m["daily_pf_wo2"],
               "daily_pf_h1": m["daily_pf_h1"], "daily_pf_h2": m["daily_pf_h2"], "sharpe_nw": m["sharpe_nw"],
               "sharpe_nw_h1": m["sharpe_nw_h1"], "sharpe_nw_h2": m["sharpe_nw_h2"], "max_dd_5m_pct": m["max_dd_5m_pct"],
               "mtm_months_pos": m["mtm_months_pos"], "btc_corr": m["btc_corr"]}
        tier_a_res.append(rec)
        print(
            f"  [Tier A] {fname:26s} | Net={d['net_pct']:+6.1f}% (Gr {d['gross_pct']:+5.1f}, Fee {d['fee_pct']:+5.1f}, Fnd {d['funding_pct']:+5.1f}) "
            f"| dPF={m['daily_pf']:.2f} (H1 {m['daily_pf_h1']:.2f}, H2 {m['daily_pf_h2']:.2f}) "
            f"| SR={m['sharpe_nw']:+.2f} (H1 {m['sharpe_nw_h1']:+.2f}, H2 {m['sharpe_nw_h2']:+.2f}) | DD={m['max_dd_5m_pct']:+.2f}% | M+={m['mtm_months_pos']}/22 | BTCr={m['btc_corr']:+.3f}",
            flush=True,
        )

    out_path = out_dir / "phase5a_xs_factor_eda.json"
    out_path.write_text(json.dumps({"tier_b": all_res, "tier_a": tier_a_res}, indent=2))
    print(f"\n[Phase 5A] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
