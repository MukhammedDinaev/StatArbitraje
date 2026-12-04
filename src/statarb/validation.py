"""Rigorous metrics, monthly tables, Newey-West Sharpe, DSR, and Go/No-Go validation."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm


def newey_west_sharpe(daily_ret: np.ndarray, max_lag: int = 5) -> float:
    """Annualized Sharpe ratio with Newey-West HAC standard error adjustment."""
    r = np.asarray(daily_ret, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 20:
        return 0.0
    mu = float(np.mean(r))
    c = r - mu
    gamma0 = float(np.dot(c, c) / n)
    if gamma0 <= 1e-18:
        return 0.0
    lrv = gamma0
    L = min(max_lag, n // 4)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gl = float(np.dot(c[lag:], c[:-lag]) / n)
        lrv += 2.0 * w * gl
    if lrv <= 1e-18:
        return 0.0
    # Annualized Sharpe (365 trading days/year for crypto)
    return (mu / math.sqrt(lrv)) * math.sqrt(365.0)


def deflated_sharpe_ratio(
    daily_ret: np.ndarray,
    n_trials: int,
    sr_trials_std: float | None = None,
) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR probability in [0, 1])."""
    r = np.asarray(daily_ret, dtype=np.float64)
    r = r[np.isfinite(r)]
    T = len(r)
    if T < 30 or np.std(r) < 1e-12:
        return 0.0
    sr_hat = float(np.mean(r) / np.std(r, ddof=1))  # non-annualized daily SR
    z = (r - np.mean(r)) / np.std(r, ddof=1)
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))

    M = max(1, int(n_trials))
    if M == 1:
        sr0 = 0.0
    else:
        euler = 0.5772156649
        # Expected maximum of M standard normals scaled by cross-trial SR std
        var_sr = sr_trials_std if sr_trials_std is not None else (1.0 / math.sqrt(T))
        sr0 = var_sr * ((1.0 - euler) * norm.ppf(1.0 - 1.0 / M) + euler * norm.ppf(1.0 - 1.0 / (M * math.e)))

    denom_sq = 1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * (sr_hat ** 2)
    if denom_sq <= 1e-12:
        return 0.0
    stat = (sr_hat - sr0) * math.sqrt(T - 1.0) / math.sqrt(denom_sq)
    return float(norm.cdf(stat))


def profit_factor(pnls: np.ndarray) -> float:
    pos = float(pnls[pnls > 0].sum())
    neg = float(-pnls[pnls < 0].sum())
    if neg <= 1e-12:
        return 99.0 if pos > 0 else 0.0
    return pos / neg


def evaluate_backtest(
    trades_df: pd.DataFrame,
    mtm_ts_ms: np.ndarray,
    mtm_equity: np.ndarray,
    btc_5m_ts_ms: np.ndarray,
    btc_5m_close: np.ndarray,
    eval_start_ms: int,
    eval_end_ms: int,
    h2_split_ms: int | None = None,
) -> dict[str, Any]:
    """Compute full standardized metrics suite + monthly table."""
    days = max(1.0, (eval_end_ms - eval_start_ms) / 86_400_000.0)

    # Filter equity curve strictly to [eval_start_ms, eval_end_ms)
    eq_mask = (mtm_ts_ms >= eval_start_ms) & (mtm_ts_ms < eval_end_ms)
    ts_e = mtm_ts_ms[eq_mask]
    eq = mtm_equity[eq_mask].astype(np.float64)

    # 5m MTM Max Drawdown (% of equity / deposit: additive equity starts at 1.0)
    if len(eq) > 0:
        # Equity curve is in equity-fraction terms (1.0 + cumulative PnL % of initial deposit)
        # We compute both relative peak-to-trough DD and additive-deposit DD (worst of the two reported clearly)
        run_max = np.maximum.accumulate(eq)
        dd_rel = (eq - run_max) / np.maximum(run_max, 1e-9)
        dd_add = eq - run_max
        max_dd_pct = float(np.min(dd_rel) * 100.0)
        max_dd_add_pct = float(np.min(dd_add) * 100.0)
        net_eq_pct = float((eq[-1] - eq[0]) * 100.0)
    else:
        max_dd_pct = 0.0
        max_dd_add_pct = 0.0
        net_eq_pct = 0.0

    # Daily equity PnL & BTC correlation
    s_eq = pd.Series(eq, index=pd.to_datetime(ts_e, unit="ms", utc=True))
    daily_eq = s_eq.resample("1D").last().dropna()
    daily_pnl = daily_eq.diff().dropna()

    btc_mask = (btc_5m_ts_ms >= eval_start_ms) & (btc_5m_ts_ms < eval_end_ms)
    s_btc = pd.Series(
        btc_5m_close[btc_mask].astype(np.float64),
        index=pd.to_datetime(btc_5m_ts_ms[btc_mask], unit="ms", utc=True),
    )
    daily_btc = s_btc.resample("1D").last().pct_change().dropna()
    joined = pd.concat([daily_pnl.rename("pnl"), daily_btc.rename("btc")], axis=1).dropna()
    if len(joined) >= 10 and joined["pnl"].std() > 1e-12 and joined["btc"].std() > 1e-12:
        btc_corr = float(joined["pnl"].corr(joined["btc"]))
    else:
        btc_corr = 0.0

    sharpe_nw = newey_west_sharpe(daily_pnl.to_numpy()) if len(daily_pnl) >= 20 else 0.0

    if len(trades_df) == 0:
        return {
            "n": 0, "trades_per_day": 0.0, "wr_pct": 0.0, "pf": 0.0,
            "pf_wo2": 0.0, "pf_h1": 0.0, "pf_h2": 0.0,
            "net_pct": 0.0, "max_dd_5m_pct": max_dd_pct, "max_dd_add_pct": max_dd_add_pct,
            "calmar": 0.0, "sharpe_nw": 0.0, "btc_corr": btc_corr,
            "months_pos": 0, "months_total": 0, "months_pos_pct": 0.0,
            "worst_month_pct": 0.0, "avg_hold_h": 0.0, "avg_gross_bps": 0.0,
            "avg_cost_bps": 0.0, "avg_net_bps": 0.0, "monthly": [],
            "exit_reasons": {},
        }

    tdf = trades_df.copy()
    tdf = tdf[(tdf["entry_ts_ms"] >= eval_start_ms) & (tdf["entry_ts_ms"] < eval_end_ms)].copy()
    if len(tdf) == 0:
        return evaluate_backtest(pd.DataFrame(), mtm_ts_ms, mtm_equity, btc_5m_ts_ms, btc_5m_close, eval_start_ms, eval_end_ms, h2_split_ms)

    pnls = tdf["pnl_eq_pct"].to_numpy(dtype=np.float64)  # in % of equity (e.g. +1.2 means +1.2%)
    n = len(pnls)
    wr_pct = float((pnls > 0).mean() * 100.0)
    pf = profit_factor(pnls)
    net_sum_pct = float(pnls.sum())

    # Monthly breakdown (assigned by exit month, standard MTM convention; also compute 5m MTM DD per month)
    tdf["month"] = pd.to_datetime(tdf["exit_ts_ms"], unit="ms", utc=True).dt.strftime("%Y-%m")
    all_months = sorted(pd.date_range(
        pd.to_datetime(eval_start_ms, unit="ms", utc=True),
        pd.to_datetime(eval_end_ms - 1, unit="ms", utc=True),
        freq="MS",
    ).strftime("%Y-%m").tolist())

    monthly_rows = []
    month_net_map = {}
    for ym in all_months:
        sub = tdf[tdf["month"] == ym]
        m_pnls = sub["pnl_eq_pct"].to_numpy(dtype=np.float64)
        # 5m MTM DD inside month
        ms0 = int(pd.Timestamp(f"{ym}-01", tz="UTC").value // 10**6)
        next_m = pd.Timestamp(f"{ym}-01", tz="UTC") + pd.offsets.MonthBegin(1)
        ms1 = min(eval_end_ms, int(next_m.value // 10**6))
        m_days = max(1.0, (ms1 - ms0) / 86_400_000.0)
        mmask = (ts_e >= ms0) & (ts_e < ms1)
        meq = eq[mmask]
        if len(meq) > 0:
            m_rm = np.maximum.accumulate(meq)
            m_dd = float(np.min((meq - m_rm) / np.maximum(m_rm, 1e-9)) * 100.0)
            m_mtm_net = float((meq[-1] - meq[0]) * 100.0)
        else:
            m_dd = 0.0
            m_mtm_net = 0.0
        mb = s_btc[(s_btc.index >= pd.Timestamp(ms0, unit="ms", tz="UTC")) & (s_btc.index < pd.Timestamp(ms1, unit="ms", tz="UTC"))]
        btc_m_ret = float((mb.iloc[-1] / mb.iloc[0] - 1.0) * 100.0) if len(mb) >= 2 else 0.0

        m_net = float(m_pnls.sum()) if len(m_pnls) else 0.0
        month_net_map[ym] = m_net
        monthly_rows.append({
            "month": ym,
            "n": int(len(m_pnls)),
            "trades_per_day": round(len(m_pnls) / m_days, 2),
            "wr_pct": round(float((m_pnls > 0).mean() * 100.0), 1) if len(m_pnls) else 0.0,
            "pf": round(profit_factor(m_pnls), 2) if len(m_pnls) else 0.0,
            "net_pct": round(m_net, 2),
            "mtm_net_pct": round(m_mtm_net, 2),
            "dd_5m_pct": round(m_dd, 2),
            "btc_ret_pct": round(btc_m_ret, 1),
        })

    # PF without 2 best months (wo2)
    sorted_m = sorted(month_net_map.items(), key=lambda kv: kv[1], reverse=True)
    top2_months = {kv[0] for kv in sorted_m[:2]}
    wo2_pnls = tdf[~tdf["month"].isin(top2_months)]["pnl_eq_pct"].to_numpy(dtype=np.float64)
    pf_wo2 = profit_factor(wo2_pnls) if len(wo2_pnls) else 0.0

    # H1 / H2 split
    if h2_split_ms is not None:
        h1_pnls = tdf[tdf["entry_ts_ms"] < h2_split_ms]["pnl_eq_pct"].to_numpy(dtype=np.float64)
        h2_pnls = tdf[tdf["entry_ts_ms"] >= h2_split_ms]["pnl_eq_pct"].to_numpy(dtype=np.float64)
        pf_h1 = profit_factor(h1_pnls) if len(h1_pnls) else 0.0
        pf_h2 = profit_factor(h2_pnls) if len(h2_pnls) else 0.0
    else:
        pf_h1 = pf
        pf_h2 = pf

    months_pos = sum(1 for r in monthly_rows if r["net_pct"] > 0)
    months_total = len(monthly_rows)
    worst_month = min((r["net_pct"] for r in monthly_rows), default=0.0)
    calmar = net_sum_pct / abs(max_dd_pct) if abs(max_dd_pct) > 1e-6 else 0.0

    exit_counts = tdf["exit_reason"].value_counts().to_dict() if "exit_reason" in tdf.columns else {}

    return {
        "n": n,
        "trades_per_day": round(n / days, 3),
        "wr_pct": round(wr_pct, 2),
        "pf": round(pf, 3),
        "pf_wo2": round(pf_wo2, 3),
        "pf_h1": round(pf_h1, 3),
        "pf_h2": round(pf_h2, 3),
        "net_pct": round(net_sum_pct, 2),
        "mtm_net_pct": round(net_eq_pct, 2),
        "max_dd_5m_pct": round(max_dd_pct, 2),
        "max_dd_add_pct": round(max_dd_add_pct, 2),
        "calmar": round(calmar, 2),
        "sharpe_nw": round(sharpe_nw, 2),
        "btc_corr": round(btc_corr, 3),
        "months_pos": months_pos,
        "months_total": months_total,
        "months_pos_pct": round(100.0 * months_pos / max(1, months_total), 1),
        "worst_month_pct": round(worst_month, 2),
        "avg_hold_h": round(float(tdf["hold_h"].mean()), 2) if "hold_h" in tdf.columns else 0.0,
        "avg_gross_bps": round(float(tdf["gross_bps"].mean()), 1) if "gross_bps" in tdf.columns else 0.0,
        "avg_cost_bps": round(float(tdf["cost_bps"].mean()), 1) if "cost_bps" in tdf.columns else 0.0,
        "avg_net_bps": round(float(tdf["net_bps"].mean()), 1) if "net_bps" in tdf.columns else 0.0,
        "exit_reasons": exit_counts,
        "monthly": monthly_rows,
    }


def check_go_nogo_dev(m: dict[str, Any], m_stress36: dict[str, Any] | None = None, m_lag5m: dict[str, Any] | None = None) -> dict[str, bool]:
    """Automated DEV Go/No-Go gate check against user's locked-in criteria."""
    checks = {
        "pf_ge_1.50": m["pf"] >= 1.50,
        "pf_wo2_ge_1.30": m["pf_wo2"] >= 1.30,
        "pf_h1_ge_1.30": m["pf_h1"] >= 1.30,
        "pf_h2_ge_1.30": m["pf_h2"] >= 1.30,
        "months_pos_ge_75pct": m["months_pos_pct"] >= 75.0,
        "n_ge_300": m["n"] >= 300,
        "tpd_ge_0.5": m["trades_per_day"] >= 0.5,
        "max_dd_le_15pct": abs(m["max_dd_5m_pct"]) <= 15.0,
        "btc_corr_lt_0.15": abs(m["btc_corr"]) < 0.15,
    }
    if m_stress36 is not None:
        checks["stress_36bps_pf_ge_1.25"] = m_stress36["pf"] >= 1.25
    if m_lag5m is not None:
        checks["lag_5m_pf_ge_1.35"] = m_lag5m["pf"] >= 1.35
    checks["ALL_PASS"] = all(checks.values())
    return checks


def check_go_nogo_lockbox(m: dict[str, Any], m_stress36: dict[str, Any] | None = None) -> dict[str, bool]:
    """Automated LOCKBOX Go/No-Go gate check."""
    checks = {
        "pf_ge_1.35": m["pf"] >= 1.35,
        "months_pos_ge_4_of_5": m["months_pos"] >= 4,
        "n_ge_60": m["n"] >= 60,
        "max_dd_le_15pct": abs(m["max_dd_5m_pct"]) <= 15.0,
        "btc_corr_lt_0.20": abs(m["btc_corr"]) < 0.20,
    }
    if m_stress36 is not None:
        checks["stress_36bps_pf_ge_1.15"] = m_stress36["pf"] >= 1.15
    checks["ALL_PASS"] = all(checks.values())
    return checks
