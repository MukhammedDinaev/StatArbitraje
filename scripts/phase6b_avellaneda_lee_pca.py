"""Phase 6B: Avellaneda & Lee (2010) Multi-Factor PCA (`K = 1, 3, 5`) Ornstein-Uhlenbeck `s-score`
Cross-Sectional Statistical Arbitrage Portfolio — STRICTLY ON DEV ONLY (`split="dev"`).

Implements the exact institutional Avellaneda & Lee (2010) algorithm:
  1. Every 24h (strictly causal using `[h - W + 1 .. h]`), extract top-K PCA eigenportfolios via SVD
     of standardized 1h active-universe returns (capturing BTC + sector/beta factors!).
  2. Regress each active coin's 1h returns on the K eigenportfolios -> residual returns `eps_i(t)`.
  3. Fit discrete AR(1)/OU model to each coin's cumulative residual `X_i(t)` over `[h - W + 1 .. h]`:
       `X_{t} = a + b * X_{t-1} + eta_t` -> half-life `HL = -ln(2) / ln(b)` (require `HL <= max_hl`),
       equilibrium mean `m_i = a / (1 - b)`, equilibrium std `sigma_eq = std(eta) / sqrt(1 - b^2)`.
  4. Compute causal `s-score`: `s_i(h) = (X_i(h) - m_i) / sigma_eq` (with drift-adjusted `m_i`).
  5. Entry/Exit hysteresis on every rebalance (`rebalance_h = 4h` or `8h` or `12h`):
       - Open LONG coin `i` when `s_i <= -s_entry`; close when `s_i >= -s_exit` (or `|s_i| >= s_stop`!).
       - Open SHORT coin `i` when `s_i >= +s_entry`; close when `s_i <= +s_exit` (or `|s_i| >= s_stop`!).
  6. Portfolio is Dollar- & BTC-Beta-Neutralized (with optional PCA-neutralization), executed on
     exact 5m `open` bars with `24 bps` taker fees AND exact historical `binance.funding_rate`!
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from statarb.ch import DATA_DIR
from statarb.data_loader import load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.simulator import _build_funding_lookup
from statarb.validation import evaluate_backtest, newey_west_sharpe, profit_factor
from statarb.xs_engine import compute_causal_btc_betas_1h


def compute_avellaneda_lee_s_scores(
    panel_1h,
    micro,
    *,
    tier: str = "B",
    n_pca: int = 3,
    win_h: int = 336,       # 14d (336h) or 21d (504h) or 7d (168h)
    rebal_h: int = 4,       # compute s-scores every rebal_h hours
    max_hl_h: float = 72.0, # only mean-reverting OU residuals with HL <= max_hl_h!
) -> np.ndarray:
    """Strictly causal Avellaneda-Lee (2010) PCA OU s-score matrix [T_1h, N_sym].
    Positive return value = LONG preference (i.e., `-s_score`, so deeply negative s_score -> high +alpha).
    """
    n_h, n_sym = panel_1h.close.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    tier_mask = panel_1h.in_tier_a if tier.upper() == "A" else panel_1h.in_tier_b
    r1 = micro.ret_1h.astype(np.float64)
    start_h = panel_1h.dev_start_idx

    s_mat = np.full((n_h, n_sym), np.nan, dtype=np.float32)

    for h in range(start_h, n_h, rebal_h):
        if h < win_h + 2:
            continue
        act = np.flatnonzero(tier_mask[h])
        act = act[act != btc_idx]
        if len(act) < max(20, n_pca + 10):
            continue

        R = r1[h - win_h + 1:h + 1, act]  # [W, M]
        ok_col = np.isfinite(R).mean(axis=0) >= 0.96
        act = act[ok_col]
        R = R[:, ok_col]
        M = len(act)
        if M < max(20, n_pca + 10):
            continue

        R_clean = np.nan_to_num(R, nan=0.0)
        # Clip extreme >35% single-hour spikes purely for SVD stability
        R_clip = np.clip(R_clean, -0.35, 0.35)
        mu_c = R_clip.mean(axis=0)
        sd_c = np.maximum(R_clip.std(axis=0), 1e-5)
        Z = (R_clip - mu_c) / sd_c

        # Causal SVD -> top-K eigenportfolio factor returns F [W, K]
        try:
            U, S, Vt = np.linalg.svd(Z, full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        K = min(n_pca, U.shape[1])
        F = U[:, :K] * S[:K]  # orthogonal factor time series [W, K]
        # Add intercept column
        X_reg = np.column_stack([np.ones(win_h), F])  # [W, K+1]
        # Vectorized OLS for all M coins simultaneously!
        coef, _, _, _ = np.linalg.lstsq(X_reg, R_clean, rcond=None)
        eps = R_clean - X_reg @ coef  # [W, M] residual 1h returns (zero mean!)

        # Cumulative residual process X_t = cumsum(eps) [W, M]
        X_cum = np.cumsum(eps, axis=0)
        X_lag = X_cum[:-1]  # [W-1, M]
        X_cur = X_cum[1:]   # [W-1, M]

        # Vectorized AR(1) fit: X_cur = a + b * X_lag + eta
        mx = X_lag.mean(axis=0)
        my = X_cur.mean(axis=0)
        dx = X_lag - mx
        dy = X_cur - my
        var_x = (dx * dx).mean(axis=0)
        cov_xy = (dx * dy).mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            b = np.where(var_x > 1e-12, cov_xy / var_x, 1.0)
        a = my - b * mx
        eta = X_cur - (a + b * X_lag)
        var_eta = np.var(eta, axis=0)

        # Stationary OU filter: 0.05 < b < exp(-ln(2)/max_hl_h)
        b_max = math.exp(-math.log(2.0) / max_hl_h)
        valid_ou = (b > 0.05) & (b < b_max) & (var_eta > 1e-10)
        with np.errstate(divide="ignore", invalid="ignore"):
            m_eq = np.where(valid_ou, a / (1.0 - b), 0.0)
            sig_eq = np.where(valid_ou, np.sqrt(var_eta / np.maximum(1.0 - b * b, 1e-6)), np.nan)
            # s-score at current bar `h` = (X_cum[-1] - m_eq) / sig_eq (Avellaneda-Lee eq. 14)
            s_val = np.where(valid_ou & (sig_eq > 1e-4), (X_cum[-1] - m_eq) / sig_eq, np.nan)

        s_mat[h, act] = s_val.astype(np.float32)

    return s_mat


def run_al_s_score_sim(
    panel_1h,
    panel_5m,
    micro,
    s_mat: np.ndarray,
    betas_btc: np.ndarray,
    funding_mat: np.ndarray | None,
    *,
    tier: str = "B",
    rebal_h: int = 4,
    s_entry: float = 2.0,
    s_exit: float = 0.25,
    s_stop: float = 4.5,
    max_per_side: int = 12,
    target_gross: float = 1.0,
    fee_side_bps: float = 6.0,
    use_exact_funding: bool = True,
    entry_lag_5m: int = 0,
) -> dict:
    """Exact 5m MTM perpetual-futures simulator for Avellaneda-Lee s-score hysteresis trading."""
    n_1h, n_sym = panel_1h.close.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]
    start_h = panel_1h.dev_start_idx
    end_h = n_1h - 1
    start_t5 = start_h * 12
    end_t5 = min(len(panel_5m.ts_ms), (end_h + 1) * 12)
    eq_5m = np.full(end_t5 - start_t5, 1.0, dtype=np.float64)

    equity = 1.0
    qty = np.zeros(n_sym, dtype=np.float64)
    last_mark = np.zeros(n_sym, dtype=np.float64)
    side_state = np.zeros(n_sym, dtype=np.int8)  # +1 Long, -1 Short, 0 Flat
    fee_rate = fee_side_bps * 1e-4
    tot_gr = 0.0; tot_fee = 0.0; tot_fnd = 0.0; tot_turn = 0.0
    tier_mask = panel_1h.in_tier_a if tier.upper() == "A" else panel_1h.in_tier_b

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
            # Delisting guard
            for j in np.flatnonzero(qty != 0.0):
                lv = int(panel_5m.last_valid_5m[j])
                if lv < end_t5 - 1 and t5 >= lv:
                    notl = abs(qty[j] * last_mark[j])
                    f = notl * (fee_rate + 50e-4)
                    equity -= f; tot_fee += f; tot_turn += notl
                    qty[j] = 0.0; side_state[j] = 0
            eq_5m[t5 - start_t5] = equity

        exec_t5 = (h + 1) * 12
        trade_t5 = exec_t5 + entry_lag_5m
        if exec_t5 >= end_t5:
            break

        if use_exact_funding and funding_mat is not None and np.any(qty != 0.0) and (h + 1) < n_1h:
            _mark(panel_5m.open[exec_t5])
            oi = np.flatnonzero(qty != 0.0)
            f_sum = float((-qty[oi] * last_mark[oi] * funding_mat[h + 1, oi]).sum())
            equity += f_sum; tot_fnd += f_sum

        if (h - start_h) % rebal_h != 0 or trade_t5 >= end_t5:
            continue

        s_row = s_mat[h]
        # Update hysteresis state strictly causally from s_row
        for j in np.flatnonzero(side_state != 0):
            sv = float(s_row[j])
            if not math.isfinite(sv) or not tier_mask[h, j]:
                side_state[j] = 0
            elif side_state[j] == 1 and (sv >= -s_exit or sv <= -s_stop):
                side_state[j] = 0
            elif side_state[j] == -1 and (sv <= s_exit or sv >= s_stop):
                side_state[j] = 0

        # New entries
        elig = tier_mask[h] & np.isfinite(s_row) & (side_state == 0)
        elig = elig.copy(); elig[btc_idx] = False
        long_cands = np.flatnonzero(elig & (s_row <= -s_entry))
        short_cands = np.flatnonzero(elig & (s_row >= s_entry))

        cur_L = list(np.flatnonzero(side_state == 1))
        cur_S = list(np.flatnonzero(side_state == -1))

        if len(long_cands) and len(cur_L) < max_per_side:
            for j in long_cands[np.argsort(s_row[long_cands])]:
                if len(cur_L) >= max_per_side: break
                side_state[int(j)] = 1; cur_L.append(int(j))
        if len(short_cands) and len(cur_S) < max_per_side:
            for j in short_cands[np.argsort(s_row[short_cands])[::-1]]:
                if len(cur_S) >= max_per_side: break
                side_state[int(j)] = -1; cur_S.append(int(j))

        # Balance dollar/BTC-beta neutrality across active longs & shorts (stay FLAT if either side empty!)
        target_w = np.zeros(n_sym, dtype=np.float64)
        if len(cur_L) >= 2 and len(cur_S) >= 2:
            # Scale gross proportionally to fill rate (up to target_gross) so 2 coins don't get 50% weight!
            fill = min(1.0, min(len(cur_L), len(cur_S)) / 6.0)
            g_use = target_gross * fill
            bL = float(np.mean(betas_btc[h, cur_L]))
            bS = float(np.mean(betas_btc[h, cur_S]))
            ratio = float(np.clip(bS / max(bL, 0.2), 0.70, 1.43))
            gS = g_use / (1.0 + ratio)
            gL = g_use - gS
            for j in cur_L:
                target_w[j] = +gL / len(cur_L)
            for j in cur_S:
                target_w[j] = -gS / len(cur_S)

        # Execute trades at open[trade_t5]
        open_row = panel_5m.open[trade_t5]
        _mark(open_row)
        cur_val = qty * last_mark
        for j in range(n_sym):
            tw = float(target_w[j]); cv = float(cur_val[j])
            if tw == 0.0 and cv == 0.0:
                continue
            p = float(open_row[j])
            if not (math.isfinite(p) and p > 0.0):
                continue
            dv = tw - cv
            if tw != 0.0 and cv != 0.0 and (tw * cv > 0.0) and abs(dv) < 0.015:
                continue
            f = abs(dv) * fee_rate
            equity -= f; tot_fee += f; tot_turn += abs(dv)
            qty[j] = 0.0 if tw == 0.0 else (qty[j] + dv / p)
            last_mark[j] = p

    # Close at end
    _mark(panel_5m.close[end_t5 - 1])
    for j in np.flatnonzero(qty != 0.0):
        notl = abs(qty[j] * last_mark[j])
        f = notl * fee_rate
        equity -= f; tot_fee += f; tot_turn += notl
        qty[j] = 0.0
    eq_5m[-1] = equity

    ts_slice = panel_5m.ts_ms[start_t5:end_t5]
    days = (int(ts_slice[-1]) - int(ts_slice[0])) / 86_400_000.0
    s_eq = pd.Series(eq_5m, index=pd.to_datetime(ts_slice, unit="ms", utc=True))
    d_eq = s_eq.resample("1D").last().dropna()
    d_pnl = d_eq.diff().dropna()
    d_arr = d_pnl.to_numpy(dtype=np.float64)
    h2_dt = pd.to_datetime(int(panel_1h.ts_ms[panel_1h.h2_start_idx]), unit="ms", utc=True)
    d_h1 = d_pnl[d_pnl.index < h2_dt].to_numpy(dtype=np.float64)
    d_h2 = d_pnl[d_pnl.index >= h2_dt].to_numpy(dtype=np.float64)
    rm = np.maximum.accumulate(eq_5m)
    dd = float(np.min((eq_5m - rm) / rm) * 100.0)
    s_btc = pd.Series(panel_5m.close[start_t5:end_t5, btc_idx].astype(np.float64), index=s_eq.index).resample("1D").last().pct_change().dropna()
    jdf = pd.concat([d_pnl.rename("p"), s_btc.rename("b")], axis=1).dropna()
    bc = float(jdf["p"].corr(jdf["b"])) if jdf["p"].std() > 1e-12 else 0.0
    m_eq = s_eq.resample("ME").last().dropna()
    m_pos = int((m_eq.diff().fillna(m_eq.iloc[0] - 1.0) > 0).sum())
    return {
        "net_pct": round((equity - 1.0) * 100.0, 1),
        "gross_pct": round(tot_gr * 100.0, 1),
        "fee_pct": round(-tot_fee * 100.0, 1),
        "fund_pct": round(tot_fnd * 100.0, 1),
        "turn_d": round(tot_turn / days, 2),
        "dPF": round(profit_factor(d_arr), 2),
        "H1": round(profit_factor(d_h1), 2),
        "H2": round(profit_factor(d_h2), 2),
        "SR": round(newey_west_sharpe(d_arr), 2),
        "DD5m": round(dd, 2),
        "M_pos": f"{m_pos}/{len(m_eq)}",
        "BTCr": round(bc, 3),
    }


def main():
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev", mmap=True)
    micro = compute_micro_features(p1)
    fdf = load_funding_rates()
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)
    betas = compute_causal_btc_betas_1h(p1, micro, 504)

    hdr = (
        f"{'Avellaneda-Lee PCA OU (DEV 22m)':34s} | {'Net%':>6s} | {'Gr%':>6s} | {'Fee%':>6s} | {'Fnd%':>6s} "
        f"| {'T/d':>4s} | {'dPF':>4s} | {'H1':>4s} | {'H2':>4s} | {'SR':>5s} | {'DD5m%':>6s} | {'M+':>5s} | {'BTCr':>6s}"
    )
    print("\n=== PHASE 6B: AVELLANEDA & LEE (2010) MULTI-FACTOR PCA OU s-SCORE (DEV ONLY, 24bps + EXACT FUNDING) ===")
    print(hdr); print("-" * len(hdr))

    grid = [
        ("AL_B_PCA1_W14d_4h_s20",  "B", 1, 336,  4, 48.0, 2.0, 0.25),
        ("AL_B_PCA3_W14d_4h_s20",  "B", 3, 336,  4, 48.0, 2.0, 0.25),
        ("AL_B_PCA3_W14d_4h_s25",  "B", 3, 336,  4, 48.0, 2.5, 0.25),
        ("AL_B_PCA5_W14d_4h_s20",  "B", 5, 336,  4, 48.0, 2.0, 0.25),
        ("AL_B_PCA5_W14d_4h_s25",  "B", 5, 336,  4, 48.0, 2.5, 0.25),
        ("AL_B_PCA3_W07d_4h_s20",  "B", 3, 168,  4, 24.0, 2.0, 0.25),
        ("AL_B_PCA5_W07d_4h_s20",  "B", 5, 168,  4, 24.0, 2.0, 0.25),
        ("AL_B_PCA3_W21d_8h_s20",  "B", 3, 504,  8, 72.0, 2.0, 0.25),
        ("AL_B_PCA5_W21d_8h_s20",  "B", 5, 504,  8, 72.0, 2.0, 0.25),
        ("AL_B_PCA5_W21d_8h_s25",  "B", 5, 504,  8, 72.0, 2.5, 0.25),
        ("AL_A_PCA3_W14d_4h_s20",  "A", 3, 336,  4, 48.0, 2.0, 0.25),
        ("AL_A_PCA5_W14d_4h_s20",  "A", 5, 336,  4, 48.0, 2.0, 0.25),
        ("AL_A_PCA5_W21d_8h_s20",  "A", 5, 504,  8, 72.0, 2.0, 0.25),
    ]

    cache = {}
    out = []
    for nm, tier, k_pca, win_h, reb_h, max_hl, s_en, s_ex in grid:
        ck = (tier, k_pca, win_h, reb_h, max_hl)
        if ck not in cache:
            cache[ck] = compute_avellaneda_lee_s_scores(p1, micro, tier=tier, n_pca=k_pca, win_h=win_h, rebal_h=reb_h, max_hl_h=max_hl)
        s_mat = cache[ck]
        for fn, sfx in [(False, "_noF"), (True, "_wF")]:
            m = run_al_s_score_sim(
                p1, p5, micro, s_mat, betas, (fmat if fn else None),
                tier=tier, rebal_h=reb_h, s_entry=s_en, s_exit=s_ex, use_exact_funding=fn,
            )
            m["name"] = nm + sfx
            out.append(m)
            print(
                f"{m['name']:34s} | {m['net_pct']:+6.1f} | {m['gross_pct']:+6.1f} | {m['fee_pct']:+6.1f} | {m['fund_pct']:+6.1f} "
                f"| {m['turn_d']:4.2f} | {m['dPF']:4.2f} | {m['H1']:4.2f} | {m['H2']:4.2f} | {m['SR']:+5.2f} "
                f"| {m['DD5m']:+6.2f} | {m['M_pos']:>5s} | {m['BTCr']:+6.3f}",
                flush=True,
            )

    (DATA_DIR / "results" / "phase6b_avellaneda_lee_pca.json").write_text(json.dumps(out, indent=2))
    print(f"\n[Phase 6B] Saved {len(out)} runs", flush=True)


if __name__ == "__main__":
    main()
