"""Phase 1: Raw Spread Physics EDA (strictly on DEV 2024-09..2026-06, LOCKBOX sealed!).

Measures:
1. Causal Tier A ($25M+) and Tier B ($10M+) universe dynamics.
2. Binance Funding Proxy calibration (8h basis_mean formula vs exact binance.funding_rate).
3. OOS Pair Persistence across formation methods (Distance, All-Coint, Cluster-Coint Raw/Resid,
   KNN-Coint Resid, Peer-Twin K=3) on both Tier A and Tier B:
   - % stationary OOS (7d & 14d), OOS half-life, 2-sigma spread amplitude in bps vs 24-40 bps fees.
4. Unconditional forward spread reversion after |z| >= 2.0 / 2.5 (gross bps vs 24 bps cost)
   at horizons 6h, 12h, 24h, 48h.
5. Microstructure conditioning (basis, spot vs perp CVD, OI change, L/S, vol_shock, CSD)
   raw effect on 24h forward spread reversion.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from statarb.ch import DATA_DIR
from statarb.data_loader import load_funding_rates, load_panel_1h
from statarb.microstructure import compute_micro_features
from statarb.pairs import form_pairs_1v1, form_pairs_peer_twin
from statarb.spread import fast_adf_ou, mad_scale


def audit_funding_proxy(p1, micro) -> dict:
    """Calibrate Binance 8h basis_mean funding formula against exact historical funding_rate on DEV."""
    fdf = load_funding_rates().to_pandas()
    dev_mask = (fdf["calc_ts_ms"] >= int(p1.ts_ms[p1.dev_start_idx])) & (fdf["calc_ts_ms"] < int(p1.ts_ms[-1]))
    fdf = fdf[dev_mask].copy()
    t0 = int(p1.ts_ms[0])
    step = 3_600_000

    actuals = []
    proxies = []
    for sym, grp in fdf.groupby("symbol"):
        j = p1.sym_to_idx.get(sym)
        if j is None:
            continue
        hi = np.round((grp["calc_ts_ms"].to_numpy() - t0) / step).astype(np.int64) - 1
        ok = (hi >= p1.dev_start_idx) & (hi < len(p1.ts_ms))
        if not ok.any():
            continue
        hi = hi[ok]
        act = grp["funding_rate"].to_numpy()[ok]
        # Filter to Tier B active cells
        in_b = p1.in_tier_b[hi, j]
        prx = micro.funding_proxy_8h[hi, j].astype(np.float64)
        m = in_b & np.isfinite(prx) & np.isfinite(act)
        if m.any():
            actuals.append(act[m])
            proxies.append(prx[m])

    a = np.concatenate(actuals)
    p = np.concatenate(proxies)
    r2_all = float(np.corrcoef(a, p)[0, 1] ** 2)
    mae_bps = float(np.mean(np.abs(a - p)) * 1e4)

    # Outside ±0.05% dead-zone (i.e. |actual - 0.0001| > 1e-5)
    nz = np.abs(a - 0.0001) > 2e-5
    r2_outside = float(np.corrcoef(a[nz], p[nz])[0, 1] ** 2) if nz.sum() > 100 else 0.0
    mae_out_bps = float(np.mean(np.abs(a[nz] - p[nz])) * 1e4) if nz.sum() > 100 else 0.0
    return {
        "n_settlements": int(len(a)),
        "frac_deadzone": round(float(1.0 - nz.mean()), 3),
        "r2_all": round(r2_all, 4),
        "mae_all_bps": round(mae_bps, 2),
        "r2_outside_deadzone": round(r2_outside, 4),
        "mae_outside_bps": round(mae_out_bps, 2),
        "mean_actual_bps": round(float(np.mean(a) * 1e4), 2),
        "p95_abs_actual_bps": round(float(np.percentile(np.abs(a), 95) * 1e4), 2),
    }


def run_persistence_and_reversion_eda(p1, micro) -> dict:
    """Measure OOS pair persistence, 2-sigma spread amplitude, and raw forward reversion on DEV."""
    btc_idx = p1.sym_to_idx["BTCUSDT"]
    log_c = micro.log_close
    start_h = p1.dev_start_idx
    end_h = len(p1.ts_ms) - 14 * 24 - 1  # leave 14d OOS evaluation room strictly inside DEV!

    w_hours = 21 * 24  # 21-day formation
    oos_h = 7 * 24     # 7-day OOS evaluation
    sample_hs = list(range(start_h, end_h, 14 * 24))  # ~45 biweekly snapshots across 22m DEV

    configs = [
        ("TierA_distance",         "A", "1v1",       "distance",      "unit", False),
        ("TierA_all_coint_raw",    "A", "1v1",       "all_coint",     "tls",  False),
        ("TierA_cluster_raw",      "A", "1v1",       "cluster_coint", "tls",  False),
        ("TierA_cluster_btcresid", "A", "1v1",       "cluster_coint", "tls",  True),
        ("TierA_knn_btcresid",     "A", "1v1",       "knn_coint",     "tls",  True),
        ("TierA_peertwin_k3",      "A", "peer_twin", "knn_coint",     "tls",  True),
        ("TierB_distance",         "B", "1v1",       "distance",      "unit", False),
        ("TierB_cluster_raw",      "B", "1v1",       "cluster_coint", "tls",  False),
        ("TierB_cluster_btcresid", "B", "1v1",       "cluster_coint", "tls",  True),
        ("TierB_knn_btcresid",     "B", "1v1",       "knn_coint",     "tls",  True),
        ("TierB_peertwin_k3",      "B", "peer_twin", "knn_coint",     "tls",  True),
    ]

    summary = {}
    micro_events = []  # collect TierB_cluster_btcresid & TierA_cluster_btcresid |z|>=2.0 events for microstructure EDA

    for name, tier, arch, method, hmode, use_resid in configs:
        t0 = time.time()
        tier_mask = p1.in_tier_a if tier == "A" else p1.in_tier_b
        n_pairs_per_snap = []
        oos_adf_pass_05 = []
        oos_adf_pass_10 = []
        oos_hl_list = []
        amp_2sig_bps = []
        rev_by_h = {6: [], 12: [], 24: [], 48: []}
        rev25_by_h = {6: [], 12: [], 24: [], 48: []}
        collect_micro = name in ("TierA_cluster_btcresid", "TierB_cluster_btcresid")

        for h in sample_hs:
            act = np.flatnonzero(tier_mask[h])
            win_lp = log_c[h - w_hours + 1:h + 1]
            if arch == "1v1":
                pairs = form_pairs_1v1(
                    win_lp, act, btc_idx,
                    method=method, hedge_mode=hmode, use_btc_resid=use_resid,
                    max_pairs=60, exclude_btc_as_leg=True,
                )
            else:
                pairs = form_pairs_peer_twin(
                    win_lp, act, btc_idx,
                    k_peers=3, use_btc_resid=use_resid, max_pairs=60,
                )
            n_pairs_per_snap.append(len(pairs))

            # Evaluate OOS persistence & forward reversion on [h+1, h+oos_h]
            for sp in pairs:
                la = sp.leg_a
                s_oos = log_c[h + 1:h + 1 + oos_h, la].copy()
                xb_oos = np.zeros(oos_h, dtype=np.float64)
                for b, w in zip(sp.legs_b, sp.weights_b):
                    xb_oos += w * log_c[h + 1:h + 1 + oos_h, b]
                s_oos = s_oos - sp.beta * xb_oos
                if np.isfinite(s_oos).mean() < 0.95:
                    continue
                s_clean = s_oos[np.isfinite(s_oos)]
                adf_oos, hl_oos, _, _ = fast_adf_ou(s_clean)
                oos_adf_pass_05.append(adf_oos < -2.86)
                oos_adf_pass_10.append(adf_oos < -2.57)
                if hl_oos < 500:
                    oos_hl_list.append(hl_oos)
                # 2-sigma spread amplitude normalized to 1-leg unit (same denominator as 24 bps 4-leg fee!)
                amp_2sig_bps.append(2.0 * sp.sigma * 1e4)

                # Forward reversion from |z| >= 2.0 (non-overlapping every 12h per pair inside OOS window)
                z_oos = (s_oos - sp.alpha) / sp.sigma
                last_sig = -999
                for k in range(oos_h - 48):
                    if k - last_sig < 12 or not math.isfinite(z_oos[k]):
                        continue
                    zk = float(z_oos[k])
                    if abs(zk) < 2.0:
                        continue
                    last_sig = k
                    side = -1.0 if zk > 0 else 1.0  # +1 Long spread, -1 Short spread
                    hk = h + 1 + k
                    # Enter at next bar (k+1) to be strictly causal!
                    if not math.isfinite(s_oos[k + 1]):
                        continue
                    for horiz in (6, 12, 24, 48):
                        if k + 1 + horiz < oos_h and math.isfinite(s_oos[k + 1 + horiz]):
                            # Spread move in bps per leg-A notional (direct comparison to 24 bps round-trip!)
                            # Scale by 1 / (0.5 * (1 + beta)) so beta!=1 is comparable to 24 bps on beta=1
                            gain_bps = side * (s_oos[k + 1 + horiz] - s_oos[k + 1]) * 1e4 / (0.5 * (1.0 + sp.beta))
                            rev_by_h[horiz].append(gain_bps)
                            if abs(zk) >= 2.5:
                                rev25_by_h[horiz].append(gain_bps)

                    if collect_micro and k + 25 < oos_h and math.isfinite(s_oos[k + 25]):
                        gain24 = side * (s_oos[k + 25] - s_oos[k + 1]) * 1e4 / (0.5 * (1.0 + sp.beta))
                        stretch = -side
                        sp_a = float(micro.spot_imb_4h[hk, la])
                        sp_b = float(sum(w * float(micro.spot_imb_4h[hk, b]) for b, w in zip(sp.legs_b, sp.weights_b)))
                        div_a = float(micro.perp_minus_spot_imb_4h[hk, la])
                        div_b = float(sum(w * float(micro.perp_minus_spot_imb_4h[hk, b]) for b, w in zip(sp.legs_b, sp.weights_b)))
                        bz_a = float(micro.basis_z_168h[hk, la])
                        bz_b = float(sum(w * float(micro.basis_z_168h[hk, b]) for b, w in zip(sp.legs_b, sp.weights_b)))
                        oi_a = float(micro.oi_chg_4h[hk, la])
                        oi_b = float(sum(w * float(micro.oi_chg_4h[hk, b]) for b, w in zip(sp.legs_b, sp.weights_b)))
                        oiz_a = float(micro.oi_z_4h[hk, la])
                        oiz_b = float(sum(w * float(micro.oi_z_4h[hk, b]) for b, w in zip(sp.legs_b, sp.weights_b)))
                        wr_a = float(micro.whale_minus_retail_z[hk, la])
                        wr_b = float(sum(w * float(micro.whale_minus_retail_z[hk, b]) for b, w in zip(sp.legs_b, sp.weights_b)))
                        vs_max = max(float(micro.vol_shock_ratio[hk, la]), max(float(micro.vol_shock_ratio[hk, b]) for b in sp.legs_b))
                        csd_hi = int(math.isfinite(micro.csd_1h[hk]) and math.isfinite(micro.csd_p95[hk]) and micro.csd_1h[hk] > micro.csd_p95[hk])
                        micro_events.append({
                            "tier": tier,
                            "abs_z": abs(zk),
                            "sigma_bps": sp.sigma * 1e4,
                            "hl": sp.half_life,
                            "gain24_bps": gain24,
                            "spot_confirm": stretch * (sp_a - sp_b) if (math.isfinite(sp_a) and math.isfinite(sp_b)) else np.nan,
                            "perp_overshoot": stretch * (div_a - div_b) if (math.isfinite(div_a) and math.isfinite(div_b)) else np.nan,
                            "basis_stretch": stretch * (bz_a - bz_b) if (math.isfinite(bz_a) and math.isfinite(bz_b)) else np.nan,
                            "oi_stretched": (oi_a if stretch > 0 else oi_b),
                            "oiz_max": max(oiz_a if math.isfinite(oiz_a) else 0.0, oiz_b if math.isfinite(oiz_b) else 0.0),
                            "whale_fade": -stretch * (wr_a - wr_b) if (math.isfinite(wr_a) and math.isfinite(wr_b)) else np.nan,
                            "vol_shock": vs_max,
                            "csd_hi": csd_hi,
                        })

        rec = {
            "avg_pairs_formed": round(float(np.mean(n_pairs_per_snap)), 1),
            "oos_adf_05_pct": round(float(np.mean(oos_adf_pass_05) * 100.0), 1) if oos_adf_pass_05 else 0.0,
            "oos_adf_10_pct": round(float(np.mean(oos_adf_pass_10) * 100.0), 1) if oos_adf_pass_10 else 0.0,
            "oos_hl_median_h": round(float(np.median(oos_hl_list)), 1) if oos_hl_list else 0.0,
            "amp_2sig_bps_p25": round(float(np.percentile(amp_2sig_bps, 25)), 1) if amp_2sig_bps else 0.0,
            "amp_2sig_bps_med": round(float(np.median(amp_2sig_bps)), 1) if amp_2sig_bps else 0.0,
            "amp_2sig_bps_p75": round(float(np.percentile(amp_2sig_bps, 75)), 1) if amp_2sig_bps else 0.0,
            "n_events_z20": len(rev_by_h[24]),
            "rev_z20_mean_bps": {f"{h}h": round(float(np.mean(rev_by_h[h])), 1) if rev_by_h[h] else 0.0 for h in (6, 12, 24, 48)},
            "rev_z20_med_bps": {f"{h}h": round(float(np.median(rev_by_h[h])), 1) if rev_by_h[h] else 0.0 for h in (6, 12, 24, 48)},
            "rev_z20_hit_pct": {f"{h}h": round(float((np.array(rev_by_h[h]) > 24.0).mean() * 100.0), 1) if rev_by_h[h] else 0.0 for h in (6, 12, 24, 48)},
            "rev_z25_mean_bps": {f"{h}h": round(float(np.mean(rev25_by_h[h])), 1) if rev25_by_h[h] else 0.0 for h in (6, 12, 24, 48)},
            "n_events_z25": len(rev25_by_h[24]),
            "elapsed_s": round(time.time() - t0, 1),
        }
        summary[name] = rec
        print(
            f"  {name:24s} | pairs={rec['avg_pairs_formed']:4.1f} | OOS_ADF5%={rec['oos_adf_05_pct']:4.1f}% "
            f"| HL={rec['oos_hl_median_h']:4.1f}h | 2σ={rec['amp_2sig_bps_med']:5.0f}bps "
            f"| z2.0 rev(12/24/48h)={rec['rev_z20_mean_bps']['12h']:+5.1f}/{rec['rev_z20_mean_bps']['24h']:+5.1f}/{rec['rev_z20_mean_bps']['48h']:+5.1f}bps "
            f"| z2.5(24h)={rec['rev_z25_mean_bps']['24h']:+5.1f}bps (n={rec['n_events_z25']})",
            flush=True,
        )

    # Analyze microstructure conditioning on collected |z| >= 2.0 events
    mdf = pd.DataFrame(micro_events)
    micro_summary = {}
    if len(mdf) > 0:
        for tier in ("A", "B"):
            sub = mdf[mdf["tier"] == tier]
            if len(sub) < 50:
                continue
            ms = {"base_n": int(len(sub)), "base_mean_24h_bps": round(float(sub["gain24_bps"].mean()), 1), "base_med_24h_bps": round(float(sub["gain24_bps"].median()), 1)}
            checks = [
                ("spot_breakout_hi (spot_confirm>0.15 & oi>0)", (sub["spot_confirm"] > 0.15) & (sub["oi_stretched"] > 0)),
                ("no_spot_breakout", ~((sub["spot_confirm"] > 0.15) & (sub["oi_stretched"] > 0))),
                ("perp_overshoot (>0.10)", sub["perp_overshoot"] > 0.10),
                ("basis_stretch (>1.0σ)", sub["basis_stretch"] > 1.0),
                ("oi_deleveraging (oi<0)", sub["oi_stretched"] < 0),
                ("oi_expansion (oiz_max>2.0)", sub["oiz_max"] > 2.0),
                ("whale_fade (>0.5)", sub["whale_fade"] > 0.5),
                ("vol_shock (>2.5)", sub["vol_shock"] > 2.5),
                ("vol_normal (<=2.0)", sub["vol_shock"] <= 2.0),
                ("csd_panic (>P95)", sub["csd_hi"] == 1),
                ("sigma_wide (>=120bps)", sub["sigma_bps"] >= 120.0),
                ("sigma_tight (<80bps)", sub["sigma_bps"] < 80.0),
            ]
            buckets = {}
            for lbl, mask in checks:
                s2 = sub[mask.fillna(False)]
                buckets[lbl] = {
                    "n": int(len(s2)),
                    "mean_24h_bps": round(float(s2["gain24_bps"].mean()), 1) if len(s2) else 0.0,
                    "med_24h_bps": round(float(s2["gain24_bps"].median()), 1) if len(s2) else 0.0,
                    "net24_hit_pct": round(float((s2["gain24_bps"] > 24.0).mean() * 100.0), 1) if len(s2) else 0.0,
                }
            ms["buckets"] = buckets
            micro_summary[f"Tier_{tier}"] = ms

    return {"persistence": summary, "microstructure": micro_summary}


def main():
    out_dir = DATA_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Phase 1] Loading DEV 1h panel (LOCKBOX strictly excluded)...", flush=True)
    p1 = load_panel_1h("dev")
    micro = compute_micro_features(p1)

    print("\n[Phase 1.1] Calibrating Binance 8h Funding Proxy against exact funding_rate (DEV)...", flush=True)
    f_audit = audit_funding_proxy(p1, micro)
    print(json.dumps(f_audit, indent=2), flush=True)

    print("\n[Phase 1.2] Running OOS Pair Persistence & Forward Spread Reversion EDA (DEV)...", flush=True)
    eda = run_persistence_and_reversion_eda(p1, micro)

    print("\n[Phase 1.3] Microstructure Conditioning on 24h Spread Reversion (DEV):", flush=True)
    for tk, td in eda["microstructure"].items():
        print(f"\n  === {tk} (base n={td['base_n']}, mean={td['base_mean_24h_bps']:+.1f} bps, med={td['base_med_24h_bps']:+.1f} bps) ===")
        for lbl, b in td["buckets"].items():
            print(f"    {lbl:46s} | n={b['n']:5d} | mean={b['mean_24h_bps']:+6.1f} bps | med={b['med_24h_bps']:+6.1f} bps | >24bps={b['net24_hit_pct']:4.1f}%")

    report = {"funding_proxy_audit": f_audit, **eda}
    (out_dir / "phase1_eda.json").write_text(json.dumps(report, indent=2))
    print(f"\n[Phase 1] Saved -> {out_dir / 'phase1_eda.json'}", flush=True)


if __name__ == "__main__":
    main()
