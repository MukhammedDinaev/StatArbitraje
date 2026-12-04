"""Phase 3A-Funded: Exact Funding-Adjusted Trade Anatomy & H1/H2 Feature Audit (DEV only).

Prevents the 'basis/funding ex-dividend trap' by measuring every feature's H1/H2 PF lift
strictly AFTER 24 bps taker fees AND exact historical Binance funding settlements!
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from statarb.ch import DATA_DIR
from statarb.data_loader import load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.rel_reversal_pairs import RelRevConfig, run_rel_reversal_sim
from phase3_anatomy import audit_features, enrich_trades_with_causal_features


def main():
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()

    for lbl, cfg in [
        ("TierB_pump_L24_FUNDED", RelRevConfig(
            tier="B", direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.06,
            risk_per_trade_pct=0.75, max_concurrent_pairs=8, use_exact_funding=True,
        )),
        ("TierA_pump_L24_FUNDED", RelRevConfig(
            tier="A", direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.06,
            risk_per_trade_pct=0.75, max_concurrent_pairs=8, use_exact_funding=True,
        )),
    ]:
        tdf, _, _, _ = run_rel_reversal_sim(p1, p5, micro, cfg, funding_df=fdf)
        edf = enrich_trades_with_causal_features(tdf, p1, p5, micro)
        fb = edf["funding_bps"].to_numpy()
        print(f"\n[{lbl}] Funding bps distribution: mean={fb.mean():+.1f}, q05={np.quantile(fb,0.05):+.1f}, q10={np.quantile(fb,0.10):+.1f}, q25={np.quantile(fb,0.25):+.1f}, med={np.median(fb):+.1f}, q75={np.quantile(fb,0.75):+.1f}, q95={np.quantile(fb,0.95):+.1f}")
        print(f"  Trades with funding < -50 bps: {(fb < -50).sum()} ({(fb < -50).mean()*100:.1f}%) -> contribute {fb[fb < -50].sum() / max(abs(fb.sum()), 1e-6) * 100:.1f}% of total funding drag!")
        audit_features(edf, lbl)
        edf.to_parquet(DATA_DIR / "results" / f"anatomy_{lbl}.parquet", index=False)


if __name__ == "__main__":
    main()
