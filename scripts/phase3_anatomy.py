"""Phase 3A: Strictly Causal Trade Anatomy & H1/H2 Sign-Consistency Feature Audit (DEV only).

Records every causal entry-time feature (price/spread, basis/funding, spot/perp CVD, OI, L/S,
vol-shock, market regime) + exact 5m MFE/MAE for Track 2 pairs on DEV, then audits which
features have strong, SIGN-CONSISTENT predictive power across BOTH H1 and H2!
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from statarb.ch import DATA_DIR
from statarb.data_loader import DEV_END_MS, DEV_H2_START_MS, DEV_START_MS, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.rel_reversal_pairs import RelRevConfig, run_rel_reversal_sim
from statarb.validation import evaluate_backtest, profit_factor


def enrich_trades_with_causal_features(tdf: pd.DataFrame, p1, p5, micro) -> pd.DataFrame:
    """Attach strictly causal features measured at signal hour `h = (entry_t5 // 12) - 1`."""
    t0_1h = int(p1.ts_ms[0])
    t0_5m = int(p5.ts_ms[0])
    rows = []

    # Precompute 72h & 168h range position and 24h avg qv strictly causally
    close_1h = p1.close.astype(np.float64)
    high_1h = p1.high.astype(np.float64)
    low_1h = p1.low.astype(np.float64)
    qv_1h = p1.qv.astype(np.float64)
    btc_idx = p1.sym_to_idx["BTCUSDT"]

    for _, r in tdf.iterrows():
        la = p1.sym_to_idx[r["leg_a"]]
        lb = p1.sym_to_idx[str(r["legs_b"]).split("+")[0]]
        entry_t5 = int((int(r["entry_ts_ms"]) - t0_5m) // 300_000)
        exit_t5 = int((int(r["exit_ts_ms"]) - t0_5m) // 300_000)
        h = (entry_t5 // 12) - 1  # exact signal bar close BEFORE entry_t5 open!
        side = int(r["side"])
        stretch = -side           # +1 if leg A pumped UP, -1 if leg A dumped DOWN
        beta = float(r["beta"])

        # Exact 5m spread MFE & MAE over [entry_t5, exit_t5]
        pa_0 = float(p5.open[entry_t5, la])
        pb_0 = float(p5.open[entry_t5, lb])
        pa_path = p5.close[entry_t5:exit_t5 + 1, la].astype(np.float64)
        pb_path = p5.close[entry_t5:exit_t5 + 1, lb].astype(np.float64)
        ok_p = np.isfinite(pa_path) & np.isfinite(pb_path) & (pa_path > 0) & (pb_path > 0)
        if ok_p.any():
            sp_path = side * (np.log(pa_path[ok_p] / pa_0) - beta * np.log(pb_path[ok_p] / pb_0))
            mfe_bps = float(np.max(sp_path) * 1e4)
            mae_bps = float(np.min(sp_path) * 1e4)
        else:
            mfe_bps, mae_bps = 0.0, 0.0

        # Strictly causal entry features at hour h (<= h)
        # 1. Price / Pump structure on stretched leg A
        w72_hi = np.nanmax(high_1h[max(0, h - 71):h + 1, la])
        w72_lo = np.nanmin(low_1h[max(0, h - 71):h + 1, la])
        range_pos_72h_a = (close_1h[h, la] - w72_lo) / max(w72_hi - w72_lo, 1e-12)
        ret_1h_sp = side * (float(micro.ret_1h[h, la]) - beta * float(micro.ret_1h[h, lb])) * 1e4  # positive = already pulling back!
        ret_4h_a = (micro.log_close[h, la] - micro.log_close[max(0, h - 4), la]) * 1e4
        ret_72h_a = (micro.log_close[h, la] - micro.log_close[max(0, h - 72), la]) * 1e4
        # Upper wick ratio on signal bar h
        rng_h = max(high_1h[h, la] - low_1h[h, la], 1e-12)
        upper_wick_a = (high_1h[h, la] - max(float(p1.open[h, la]), close_1h[h, la])) / rng_h
        # Volume climax: 4h qv / trailing 7d avg 4h qv
        qv_4h = np.nansum(qv_1h[max(0, h - 3):h + 1, la])
        qv_7d_4h = np.nanmean(qv_1h[max(0, h - 167):h + 1, la]) * 4.0
        vol_climax_a = qv_4h / max(qv_7d_4h, 1.0)

        # 2. Liquidity ratio
        liq_a_m = float(p1.rolling_30d_daily_qv[h, la]) / 1e6
        liq_b_m = float(p1.rolling_30d_daily_qv[h, lb]) / 1e6

        # 3. Basis & Funding proxy
        basis_a_bps = float(p1.basis_last[h, la]) * 1e4
        basis_b_bps = float(p1.basis_last[h, lb]) * 1e4
        basis_diff_bps = stretch * (basis_a_bps - basis_b_bps)
        basis_z_a = stretch * float(micro.basis_z_168h[h, la])
        basis_z_diff = stretch * (float(micro.basis_z_168h[h, la]) - float(micro.basis_z_168h[h, lb]))
        fund_carry_8h_bps = (-side * float(micro.funding_proxy_8h[h, la]) + side * beta * float(micro.funding_proxy_8h[h, lb])) * 1e4

        # 4. Spot vs Perp Flow (klines delta)
        spot_imb_a = stretch * float(micro.spot_imb_4h[h, la])
        perp_imb_a = stretch * float(micro.perp_imb_4h[h, la])
        perp_minus_spot_a = stretch * float(micro.perp_minus_spot_imb_4h[h, la])
        spot_share_a = float(micro.spot_vol_share_4h[h, la])
        spot_imb_b = float(micro.spot_imb_4h[h, lb])

        # 5. OI & L/S (futures_metrics)
        oi_chg_4h_a = float(micro.oi_chg_4h[h, la]) * 100.0
        oi_chg_12h_a = float(micro.oi_chg_12h[h, la]) * 100.0
        oi_z_4h_a = float(micro.oi_z_4h[h, la])
        oi_chg_4h_b = float(micro.oi_chg_4h[h, lb]) * 100.0
        ls_retail_z_a = float(micro.ls_retail_z_168h[h, la])
        ls_top_z_a = float(micro.ls_top_z_168h[h, la])
        whale_minus_retail_a = float(micro.whale_minus_retail_z[h, la])
        ls_taker_a = float(p1.ls_taker[h, la])
        ls_top_raw_a = float(p1.ls_top_pos[h, la])
        ls_glob_raw_a = float(p1.ls_global_cnt[h, la])

        # 6. Volatility & Market regime
        vol_shock_a = float(micro.vol_shock_ratio[h, la])
        vol_shock_b = float(micro.vol_shock_ratio[h, lb])
        csd_ratio = float(micro.csd_1h[h] / max(float(micro.csd_p95[h]), 1e-6)) if math.isfinite(micro.csd_p95[h]) else np.nan
        btc_ret_4h = float(micro.btc_ret_4h[h]) * 100.0
        btc_ret_24h = (micro.log_close[h, btc_idx] - micro.log_close[max(0, h - 24), btc_idx]) * 100.0

        rows.append({
            "is_h2": int(int(r["entry_ts_ms"]) >= DEV_H2_START_MS),
            "mfe_bps": mfe_bps,
            "mae_bps": mae_bps,
            "mfe_frac": mfe_bps / max(float(r["init_spread_bps"]), 1.0),
            "mae_frac": mae_bps / max(float(r["init_spread_bps"]), 1.0),
            "range_pos_72h_a": range_pos_72h_a,
            "ret_1h_sp_turn": ret_1h_sp,
            "ret_4h_a_bps": ret_4h_a,
            "ret_72h_a_bps": ret_72h_a,
            "upper_wick_a": upper_wick_a,
            "vol_climax_a": vol_climax_a,
            "liq_a_m": liq_a_m,
            "liq_b_m": liq_b_m,
            "basis_a_bps": basis_a_bps,
            "basis_diff_bps": basis_diff_bps,
            "basis_z_a": basis_z_a,
            "basis_z_diff": basis_z_diff,
            "fund_carry_8h_bps": fund_carry_8h_bps,
            "spot_imb_a": spot_imb_a,
            "perp_imb_a": perp_imb_a,
            "perp_minus_spot_a": perp_minus_spot_a,
            "spot_share_a": spot_share_a,
            "spot_imb_b": spot_imb_b,
            "oi_chg_4h_a": oi_chg_4h_a,
            "oi_chg_12h_a": oi_chg_12h_a,
            "oi_z_4h_a": oi_z_4h_a,
            "oi_chg_4h_b": oi_chg_4h_b,
            "ls_retail_z_a": ls_retail_z_a,
            "ls_top_z_a": ls_top_z_a,
            "whale_minus_retail_a": whale_minus_retail_a,
            "ls_taker_a": ls_taker_a,
            "ls_top_raw_a": ls_top_raw_a,
            "ls_glob_raw_a": ls_glob_raw_a,
            "vol_shock_a": vol_shock_a,
            "vol_shock_b": vol_shock_b,
            "csd_ratio": csd_ratio,
            "btc_ret_4h": btc_ret_4h,
            "btc_ret_24h": btc_ret_24h,
        })

    return pd.concat([tdf.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def audit_features(df: pd.DataFrame, label: str) -> None:
    print(f"\n==================== ANATOMY: {label} (N={len(df)}, PF={profit_factor(df['pnl_eq_pct'].to_numpy()):.3f}) ====================")
    print("Exit reasons:", df["exit_reason"].value_counts().to_dict())
    print(
        f"MFE_frac quantiles (25/50/75/90): {np.quantile(df['mfe_frac'], [0.25, 0.5, 0.75, 0.90]).round(2)} | "
        f"MAE_frac quantiles (10/25/50/75): {np.quantile(df['mae_frac'], [0.10, 0.25, 0.5, 0.75]).round(2)}"
    )
    print(
        f"MFE_bps  quantiles (25/50/75/90): {np.quantile(df['mfe_bps'], [0.25, 0.5, 0.75, 0.90]).round(0)} | "
        f"MAE_bps  quantiles (10/25/50/75): {np.quantile(df['mae_bps'], [0.10, 0.25, 0.5, 0.75]).round(0)}"
    )

    feat_cols = [
        "init_spread_bps", "z_entry", "sigma_bps", "beta",
        "range_pos_72h_a", "ret_1h_sp_turn", "ret_4h_a_bps", "ret_72h_a_bps",
        "upper_wick_a", "vol_climax_a", "liq_a_m", "liq_b_m",
        "basis_a_bps", "basis_diff_bps", "basis_z_a", "basis_z_diff", "fund_carry_8h_bps",
        "spot_imb_a", "perp_imb_a", "perp_minus_spot_a", "spot_share_a", "spot_imb_b",
        "oi_chg_4h_a", "oi_chg_12h_a", "oi_z_4h_a", "oi_chg_4h_b",
        "ls_retail_z_a", "ls_top_z_a", "whale_minus_retail_a", "ls_taker_a", "ls_top_raw_a", "ls_glob_raw_a",
        "vol_shock_a", "vol_shock_b", "csd_ratio", "btc_ret_4h", "btc_ret_24h",
    ]

    h1 = df[df["is_h2"] == 0]
    h2 = df[df["is_h2"] == 1]

    print(
        f"\n{'Feature':22s} | {'Bot33 PF(H1/H2)':>17s} | {'Mid33 PF':>8s} | {'Top33 PF(H1/H2)':>17s} "
        f"| {'ΔPF(T-B)':>8s} | {'SignOK':>6s} | {'Cut33/67':>18s}"
    )
    print("-" * 112)

    scored = []
    for col in feat_cols:
        s = df[col]
        ok = np.isfinite(s)
        if ok.sum() < 200:
            continue
        q33, q67 = np.nanquantile(s[ok], [0.333, 0.667])
        if q67 <= q33:
            continue

        def _pf(sub, mask):
            v = sub.loc[mask, "pnl_eq_pct"].to_numpy()
            return profit_factor(v) if len(v) >= 20 else 0.0

        b_all = _pf(df, df[col] <= q33)
        m_all = _pf(df, (df[col] > q33) & (df[col] < q67))
        t_all = _pf(df, df[col] >= q67)

        b_h1 = _pf(h1, h1[col] <= q33)
        t_h1 = _pf(h1, h1[col] >= q67)
        b_h2 = _pf(h2, h2[col] <= q33)
        t_h2 = _pf(h2, h2[col] >= q67)

        d_all = t_all - b_all
        d_h1 = t_h1 - b_h1
        d_h2 = t_h2 - b_h2
        sign_ok = (d_h1 > 0.05 and d_h2 > 0.05) or (d_h1 < -0.05 and d_h2 < -0.05)
        scored.append((abs(d_all) * (2.0 if sign_ok else 0.5), col, b_all, b_h1, b_h2, m_all, t_all, t_h1, t_h2, d_all, sign_ok, q33, q67))

    scored.sort(key=lambda x: x[0], reverse=True)
    for _, col, b_all, b_h1, b_h2, m_all, t_all, t_h1, t_h2, d_all, sign_ok, q33, q67 in scored:
        mark = "YES" if sign_ok else "no"
        print(
            f"{col:22s} | {b_all:4.2f} ({b_h1:4.2f}/{b_h2:4.2f}) | {m_all:8.2f} | {t_all:4.2f} ({t_h1:4.2f}/{t_h2:4.2f}) "
            f"| {d_all:+8.2f} | {mark:>6s} | {q33:8.2f}/{q67:8.2f}"
        )


def main():
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)

    for lbl, cfg in [
        ("TierB_pump_L24_z28_s6", RelRevConfig(tier="B", direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.06)),
        ("TierA_pump_L24_z28_s6", RelRevConfig(tier="A", direction_mode="pump_fade", lookback_h=24, z_entry=2.8, min_spread_pct=0.06)),
    ]:
        tdf, _, _, _ = run_rel_reversal_sim(p1, p5, micro, cfg)
        edf = enrich_trades_with_causal_features(tdf, p1, p5, micro)
        audit_features(edf, lbl)
        edf.to_parquet(DATA_DIR / "results" / f"anatomy_{lbl}.parquet", index=False)


if __name__ == "__main__":
    main()
