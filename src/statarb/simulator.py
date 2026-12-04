"""Honest 5-minute execution & 5-minute MTM portfolio simulator for crypto pairs trading.

Key invariants (zero look-ahead):
1. Pair formation runs every `rebalance_days` on strictly causal trailing window `[h - W, h]`.
2. Signals evaluated at close of hour `h` execute at `open` of 5m bar `(h + 1) * 12 + entry_lag_5m`.
3. Exits triggered at close of 5m bar `t5` execute at `open[t5 + 1]` (or `close[t5]` on delisting).
4. Every 5m bar records exact mark-to-market equity (`eq_5m[t5]`) across all open positions.
5. Exact per-leg taker fee accounting (`fee_side_bps` per side on EVERY leg notional:
   6 bps/side * 4 legs = 24 bps per unit leg notional when beta=1).
6. Hub-coin protection: Maximum Weight Graph Matching (or per-coin cap <= 1 active pair).
7. Kalman filter freezes `Q = 0` while a trade is open (anti-overadaptation).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from statarb.data_loader import Panel1H, Panel5M
from statarb.microstructure import MicroFeatures1H
from statarb.pairs import PairSpec, form_pairs_1v1, form_pairs_peer_twin
from statarb.spread import kalman_step_1d, mad_scale


@dataclass
class SimConfig:
    # Universe & formation
    tier: str = "B"                  # "A" ($25M) or "B" ($10M)
    architecture: str = "1v1"        # "1v1" or "peer_twin"
    formation_method: str = "cluster_coint"  # "cluster_coint" | "knn_coint" | "all_coint" | "distance"
    hedge_mode: str = "tls"          # "tls" | "ols" | "inv_vol" | "unit"
    use_btc_resid: bool = True
    n_pca: int = 0
    k_peers: int = 3                 # for peer_twin
    formation_days: int = 21         # W in days (1h bars = W*24)
    rebalance_days: int = 5          # re-form pair list every N days (with hysteresis)
    knn_k: int = 8
    min_corr: float = 0.25
    adf_max: float = -2.86
    hl_min: float = 4.0
    hl_max: float = 48.0
    hurst_max: float = 0.45
    vr_max: float = 0.95
    zc_min: int = 6
    max_btc_beta_gap: float = 0.65
    max_pairs_pool: int = 120
    exclude_btc_as_leg: bool = True

    # Spread & z-score tracking
    use_kalman: bool = False
    kalman_q_ratio: float = 1e-5     # Q_beta / R_obs
    z_window_hours: int = 168        # rolling MAD window (0 = use formation alpha/sigma)
    use_mad_scale: bool = True       # True = robust MAD; False = classic rolling std
    btc_3leg_hedge: bool = False     # 3rd leg BTC hedge for residual BTC beta

    # Entry & Exit geometry
    z_entry: float = 2.2
    z_exit: float = 0.25             # Leung-Li early exit (>0)
    z_stop: float = 4.5              # hard z-score break stop (0 = disabled)
    hard_stop_eq_r: float = 1.5      # hard pair loss cap in R multiples on 5m close (mandatory risk stop!)
    hl_time_mult: float = 3.0        # time stop = clip(hl_time_mult * half_life, min_hold_h, max_hold_h)
    min_time_stop_h: float = 18.0
    max_time_stop_h: float = 72.0
    cost_floor_kappa: float = 2.0    # require expected reversion >= kappa * round_trip_cost
    partial_tp1_z: float = -99.0     # if > z_exit (e.g. 0.75), close 50% at TP1 and move stop to BE
    be_buffer_bps: float = 0.0       # breakeven buffer after TP1

    # Portfolio & Risk
    risk_per_trade_pct: float = 1.0  # 1R = 1.0% of initial deposit
    max_pair_gross_notional: float = 0.40  # max gross notional of a single pair as fraction of equity (40%)
    max_concurrent_pairs: int = 10
    max_pairs_per_coin: int = 1      # anti-hub-coin cap (1 = strict non-overlapping graph matching)
    max_gross_leverage: float = 3.0
    cooldown_hours: int = 6          # cooldown per pair key after exit

    # Microstructure & Structural-Break filters (Phase 3 ablations, all off by default in Phase 2!)
    veto_spot_breakout: float = 0.0      # >0: veto if stretched leg has spot_imb_4h aligned >= thr AND oi_chg_4h > 0
    veto_oi_inflow: float = 0.0          # >0: veto if stretched leg oi_z_4h >= thr
    req_perp_overshoot: float = 0.0      # >0: require |perp_minus_spot_imb_4h| on stretched leg aligned >= thr
    req_basis_stretch: float = 0.0       # >0: require basis_z diff aligned >= thr
    req_oi_deleverage: bool = False      # require stretched leg oi_chg_4h < 0
    veto_vol_shock: float = 0.0          # >0: veto entry if either leg vol_shock_ratio >= thr (e.g. 2.5)
    exit_vol_shock: float = 0.0          # >0: early exit if either leg vol_shock_ratio >= thr
    exit_corr_drop: float = 0.0          # >0: early exit if 24h pair corr drops below thr
    exit_page_hinkley: float = 0.0       # >0: early exit if Page-Hinkley stat > thr * sigma
    circuit_breaker_csd: bool = False    # block new entries when csd_1h > csd_p95 or |btc_1h| > 4%
    circuit_breaker_btc_1h: float = 0.04
    max_funding_adverse_bps: float = 0.0 # >0: veto if adverse 24h basis-proxied funding > thr bps

    # Execution & Costs
    fee_side_bps: float = 6.0            # 6 bps/side -> 24 bps round-trip on 1-vs-1 (beta=1); 9 bps -> 36 bps stress
    btc_fee_side_bps: float = 4.0        # for 3-leg BTC hedge
    extra_peer_slip_bps: float = 1.5     # extra per-side slippage bps per extra peer leg beyond 1-vs-1
    delist_penalty_bps: float = 50.0     # forced close slippage penalty on delisting
    entry_lag_5m: int = 0                # 0 = next 5m open after hour close; 1 = +5m delay stress test
    use_exact_funding: bool = False      # apply exact historical funding_rate (or basis proxy after 2026-09-30)


@dataclass
class ActivePos:
    pair_key: tuple
    spec: PairSpec
    side: int                      # +1 = Long A / Short B; -1 = Short A / Long B
    entry_h: int
    entry_t5: int
    entry_ts_ms: int
    entry_price_a: float
    entry_prices_b: tuple[float, ...]
    entry_price_btc: float
    notional_a: float              # fraction of initial deposit on leg A
    notionals_b: tuple[float, ...] # fraction of initial deposit on each leg B
    notional_btc: float            # signed BTC hedge notional (0 if disabled)
    beta_entry: float
    alpha_entry: float
    sigma_entry: float
    z_entry: float
    fee_entry_eq: float            # entry fee already paid (fraction of deposit)
    est_exit_fee_eq: float         # estimated exit fee (fraction of deposit)
    remaining_frac: float = 1.0    # 1.0 before partial TP1, 0.5 after TP1
    realized_partial_eq: float = 0.0
    tp1_hit: bool = False
    be_armed: bool = False
    max_hold_h: float = 48.0
    # Page-Hinkley online state while open
    ph_cum_pos: float = 0.0
    ph_min_pos: float = 0.0
    ph_cum_neg: float = 0.0
    ph_max_neg: float = 0.0
    funding_acc_eq: float = 0.0
    last_valid_a: float = 0.0
    last_valid_b: tuple[float, ...] = ()
    last_valid_btc: float = 0.0


@dataclass
class PairTracker:
    """Online state for a candidate pair (for Kalman + rolling spread)."""
    spec: PairSpec
    beta: float
    alpha: float
    p_var: float
    r_obs: float
    q_beta: float


def _pair_key(spec: PairSpec) -> tuple:
    return (spec.leg_a, spec.legs_b)


def _compute_pair_spread_val(log_c_row: np.ndarray, leg_a: int, legs_b: tuple[int, ...], weights_b: tuple[float, ...], beta: float) -> float:
    ya = float(log_c_row[leg_a])
    if not math.isfinite(ya):
        return math.nan
    xb = 0.0
    for j, w in zip(legs_b, weights_b):
        v = float(log_c_row[j])
        if not math.isfinite(v):
            return math.nan
        xb += w * v
    return ya - beta * xb


def _unrealized_pnl_frac(pos: ActivePos, prices_row: np.ndarray, btc_idx: int) -> float:
    """Exact mark-to-market unrealized PnL (as fraction of initial deposit) on remaining fraction.

    Falls back to last known valid price if a leg has a transient NaN 5m bar (exchange maintenance).
    """
    pa = float(prices_row[pos.spec.leg_a])
    if not (math.isfinite(pa) and pa > 0):
        pa = pos.last_valid_a
    else:
        pos.last_valid_a = pa
    ra = (pa / pos.entry_price_a) - 1.0
    pnl = pos.side * pos.notional_a * ra

    new_lb = list(pos.last_valid_b)
    for idx_b, (j, p0, nb) in enumerate(zip(pos.spec.legs_b, pos.entry_prices_b, pos.notionals_b)):
        pb = float(prices_row[j])
        if not (math.isfinite(pb) and pb > 0):
            pb = new_lb[idx_b]
        else:
            new_lb[idx_b] = pb
        rb = (pb / p0) - 1.0
        pnl -= pos.side * nb * rb
    pos.last_valid_b = tuple(new_lb)

    if abs(pos.notional_btc) > 1e-9:
        pbtc = float(prices_row[btc_idx])
        if not (math.isfinite(pbtc) and pbtc > 0):
            pbtc = pos.last_valid_btc
        else:
            pos.last_valid_btc = pbtc
        if pos.entry_price_btc > 0:
            pnl += pos.notional_btc * ((pbtc / pos.entry_price_btc) - 1.0)
    return pnl * pos.remaining_frac


def _build_funding_lookup(funding_df: pd.DataFrame | None, symbols: list[str], ts_1h: np.ndarray) -> np.ndarray | None:
    """Map exact historical funding rates onto [T_1h, N_sym] (zero on non-settlement hours)."""
    if funding_df is None or len(funding_df) == 0:
        return None
    sym_to_idx = {s: i for i, s in enumerate(symbols)}
    mat = np.zeros((len(ts_1h), len(symbols)), dtype=np.float32)
    t0 = int(ts_1h[0])
    step = 3_600_000
    f_syms = funding_df["symbol"].to_list()
    f_ts = funding_df["calc_ts_ms"].to_numpy()
    f_r = funding_df["funding_rate"].to_numpy()
    n_h = len(ts_1h)
    for s, t, r in zip(f_syms, f_ts, f_r):
        j = sym_to_idx.get(s)
        if j is None:
            continue
        # Round to nearest hour (funding settles at exact :00:00 UTC)
        hi = int(round((int(t) - t0) / step))
        if 0 <= hi < n_h:
            mat[hi, j] = float(r)
    return mat


def run_simulation(
    panel_1h: Panel1H,
    panel_5m: Panel5M,
    micro: MicroFeatures1H,
    cfg: SimConfig,
    *,
    eval_start_h: int | None = None,
    eval_end_h: int | None = None,
    funding_df: Any | None = None,
    precomputed_formations: dict[int, list[PairSpec]] | None = None,
    return_formations: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[int, list[PairSpec]] | None]:
    """Run strictly causal 5m-executed pairs trading simulation.

    Returns:
      trades_df: DataFrame of all closed trades
      ts_5m_slice: 5m timestamps covering [start_5m, end_5m)
      eq_5m_slice: 5m MTM equity curve (starting at 1.0)
      formations_out: optional dict[h -> list[PairSpec]] for fast Phase 3 ablations
    """
    n_1h, n_sym = panel_1h.close.shape
    btc_idx = panel_1h.sym_to_idx["BTCUSDT"]

    start_h = panel_1h.dev_start_idx if eval_start_h is None else eval_start_h
    end_h = n_1h - 1 if eval_end_h is None else min(eval_end_h, n_1h - 1)
    w_hours = cfg.formation_days * 24
    rebal_hours = cfg.rebalance_days * 24
    assert start_h >= w_hours, f"start_h={start_h} < formation window {w_hours}"

    tier_mask = panel_1h.in_tier_a if cfg.tier.upper() == "A" else panel_1h.in_tier_b
    log_c = micro.log_close

    funding_mat = None
    funding_cutoff_ms = int(pd.Timestamp("2026-10-01 00:00:00", tz="UTC").value // 10**6)
    if cfg.use_exact_funding and funding_df is not None:
        funding_mat = _build_funding_lookup(funding_df, panel_1h.symbols, panel_1h.ts_ms)

    start_t5 = start_h * 12
    end_t5 = min(len(panel_5m.ts_ms), (end_h + 1) * 12)
    eq_5m = np.full(end_t5 - start_t5, 1.0, dtype=np.float64)

    realized_eq = 1.0
    active_positions: dict[tuple, ActivePos] = {}
    coin_usage: dict[int, int] = {}
    cooldown_until_h: dict[tuple, int] = {}
    trackers: dict[tuple, PairTracker] = {}
    current_pool: list[PairSpec] = []
    formations_cache: dict[int, list[PairSpec]] = {} if return_formations else {}

    trades: list[dict[str, Any]] = []

    def _inc_coin(pos: ActivePos, delta: int) -> None:
        coin_usage[pos.spec.leg_a] = coin_usage.get(pos.spec.leg_a, 0) + delta
        for b in pos.spec.legs_b:
            coin_usage[b] = coin_usage.get(b, 0) + delta

    def _effective_fee_side(n_legs_b: int) -> float:
        extra = max(0, n_legs_b - 1) * cfg.extra_peer_slip_bps
        return (cfg.fee_side_bps + extra) * 1e-4

    def _close_position(
        pos: ActivePos,
        exit_t5: int,
        exit_price_row: np.ndarray,
        reason: str,
        extra_penalty_bps: float = 0.0,
    ) -> None:
        nonlocal realized_eq
        raw_pnl = _unrealized_pnl_frac(pos, exit_price_row, btc_idx)
        fee_side = _effective_fee_side(len(pos.spec.legs_b)) + extra_penalty_bps * 1e-4
        gross_notional_rem = (pos.notional_a + sum(pos.notionals_b)) * pos.remaining_frac
        exit_fee = fee_side * gross_notional_rem
        if abs(pos.notional_btc) > 1e-9:
            exit_fee += (cfg.btc_fee_side_bps * 1e-4) * abs(pos.notional_btc) * pos.remaining_frac

        net_leg_eq = raw_pnl - exit_fee
        total_net_eq = pos.realized_partial_eq + net_leg_eq - pos.fee_entry_eq + pos.funding_acc_eq
        realized_eq += net_leg_eq

        # Express gross/cost/net in bps per unit leg-A notional (consistent with 24 bps 4-leg standard!)
        denom = max(pos.notional_a, 1e-9)
        total_fees_eq = pos.fee_entry_eq + exit_fee + (pos.est_exit_fee_eq * (1.0 - pos.remaining_frac))
        total_gross_eq = total_net_eq + total_fees_eq - pos.funding_acc_eq

        trades.append({
            "pair": f"{panel_1h.symbols[pos.spec.leg_a]}/{'+'.join(panel_1h.symbols[b] for b in pos.spec.legs_b)}",
            "leg_a": panel_1h.symbols[pos.spec.leg_a],
            "legs_b": "+".join(panel_1h.symbols[b] for b in pos.spec.legs_b),
            "side": pos.side,
            "entry_ts_ms": pos.entry_ts_ms,
            "exit_ts_ms": int(panel_5m.ts_ms[exit_t5]),
            "hold_h": (exit_t5 - pos.entry_t5) / 12.0,
            "beta": round(pos.beta_entry, 4),
            "sigma_bps": round(pos.sigma_entry * 1e4, 1),
            "half_life": round(pos.spec.half_life, 2),
            "z_entry": round(pos.z_entry, 3),
            "notional_a": round(pos.notional_a, 4),
            "gross_notional": round(pos.notional_a + sum(pos.notionals_b), 4),
            "gross_bps": round((total_gross_eq / denom) * 1e4, 2),
            "cost_bps": round((total_fees_eq / denom) * 1e4, 2),
            "funding_bps": round((pos.funding_acc_eq / denom) * 1e4, 2),
            "net_bps": round((total_net_eq / denom) * 1e4, 2),
            "pnl_eq_pct": total_net_eq * 100.0,
            "tp1_hit": pos.tp1_hit,
            "exit_reason": reason,
        })
        _inc_coin(pos, -1)
        del active_positions[pos.pair_key]
        cooldown_until_h[pos.pair_key] = (exit_t5 // 12) + cfg.cooldown_hours

    # Main strictly causal chronological loop over hours `h` (with exact inner 5m loop!)
    for h in range(start_h, end_h + 1):
        # --- Step A: Process the 12 five-minute bars of hour `h`: t5 in [h*12, h*12 + 11] ---
        # Note: entries decided at close of hour `h-1` happened at `open[h*12 + entry_lag_5m]`
        for sub in range(12):
            t5 = h * 12 + sub
            if t5 >= end_t5:
                break
            close_row = panel_5m.close[t5]

            # 1. Check delistings & 5m hard stops on all currently open positions
            to_close: list[tuple[ActivePos, int, np.ndarray, str, float]] = []
            for pos in list(active_positions.values()):
                if t5 < pos.entry_t5:
                    continue
                # Delisting guard: if ANY leg hits its last valid 5m bar strictly before end of window, force-close NOW
                legs_all = (pos.spec.leg_a,) + pos.spec.legs_b
                is_delist = any((int(panel_5m.last_valid_5m[l]) < end_t5 - 1) and (t5 >= int(panel_5m.last_valid_5m[l])) for l in legs_all)
                if is_delist:
                    to_close.append((pos, t5, close_row, "delist", cfg.delist_penalty_bps))
                    continue

                # 5m close unrealized PnL check for hard equity stop & BE stop
                unr = _unrealized_pnl_frac(pos, close_row, btc_idx)
                net_so_far = pos.realized_partial_eq + unr - pos.fee_entry_eq - pos.est_exit_fee_eq * pos.remaining_frac + pos.funding_acc_eq
                hard_limit = -(cfg.hard_stop_eq_r * cfg.risk_per_trade_pct * 0.01)

                if net_so_far <= hard_limit and (t5 + 1) < end_t5:
                    to_close.append((pos, t5 + 1, panel_5m.open[t5 + 1], "hard_stop_5m", 0.0))
                elif pos.be_armed and (unr <= -(cfg.be_buffer_bps * 1e-4) * pos.notional_a * pos.remaining_frac) and (t5 + 1) < end_t5:
                    to_close.append((pos, t5 + 1, panel_5m.open[t5 + 1], "be_stop_5m", 0.0))

            for pos, ex_t5, ex_row, reason, pen in to_close:
                if pos.pair_key in active_positions:
                    _close_position(pos, ex_t5, ex_row, reason, pen)

            # 2. Record exact 5-minute MTM equity
            unr_total = 0.0
            for pos in active_positions.values():
                if t5 >= pos.entry_t5:
                    unr_total += _unrealized_pnl_frac(pos, close_row, btc_idx) - pos.est_exit_fee_eq * pos.remaining_frac
            eq_5m[t5 - start_t5] = realized_eq + unr_total

        # --- Step B: End of hour `h` closed (ts = ts_1h[h] + 60m). Next execution bar = (h+1)*12 ---
        exec_t5 = (h + 1) * 12
        if exec_t5 + cfg.entry_lag_5m >= end_t5:
            break

        # 0. Apply funding settlement at hour boundary `h+1` (if enabled)
        if cfg.use_exact_funding and active_positions:
            ts_next = int(panel_1h.ts_ms[h + 1]) if (h + 1) < n_1h else int(panel_1h.ts_ms[h] + 3_600_000)
            for pos in active_positions.values():
                if exec_t5 <= pos.entry_t5:
                    continue
                if funding_mat is not None and ts_next < funding_cutoff_ms and (h + 1) < n_1h:
                    fa = float(funding_mat[h + 1, pos.spec.leg_a])
                    f_eq = -pos.side * pos.notional_a * fa
                    for b, nb in zip(pos.spec.legs_b, pos.notionals_b):
                        fb = float(funding_mat[h + 1, b])
                        f_eq += pos.side * nb * fb
                    if abs(pos.notional_btc) > 1e-9:
                        f_eq -= pos.notional_btc * float(funding_mat[h + 1, btc_idx])
                else:
                    # Causal basis proxy at standard 00/08/16 UTC settlements
                    hour_utc = (ts_next // 3_600_000) % 24
                    if hour_utc in (0, 8, 16):
                        fa = float(micro.funding_proxy_8h[h, pos.spec.leg_a])
                        fa = fa if math.isfinite(fa) else 0.0001
                        f_eq = -pos.side * pos.notional_a * fa
                        for b, nb in zip(pos.spec.legs_b, pos.notionals_b):
                            fb = float(micro.funding_proxy_8h[h, b])
                            fb = fb if math.isfinite(fb) else 0.0001
                            f_eq += pos.side * nb * fb
                        if abs(pos.notional_btc) > 1e-9:
                            fbtc = float(micro.funding_proxy_8h[h, btc_idx])
                            f_eq -= pos.notional_btc * (fbtc if math.isfinite(fbtc) else 0.0001)
                    else:
                        f_eq = 0.0
                f_eq *= pos.remaining_frac
                pos.funding_acc_eq += f_eq
                realized_eq += f_eq

        # 1. Re-form causal pair universe every `rebalance_days`
        if (h - start_h) % rebal_hours == 0:
            if precomputed_formations is not None and h in precomputed_formations:
                current_pool = precomputed_formations[h]
            else:
                active_idx = np.flatnonzero(tier_mask[h])
                win_lp = log_c[h - w_hours + 1:h + 1]
                if cfg.architecture == "1v1":
                    current_pool = form_pairs_1v1(
                        win_lp, active_idx, btc_idx,
                        method=cfg.formation_method,
                        hedge_mode=cfg.hedge_mode,
                        use_btc_resid=cfg.use_btc_resid,
                        n_pca=cfg.n_pca,
                        knn_k=cfg.knn_k,
                        min_corr=cfg.min_corr,
                        adf_max=cfg.adf_max,
                        hl_min=cfg.hl_min,
                        hl_max=cfg.hl_max,
                        hurst_max=cfg.hurst_max,
                        vr_max=cfg.vr_max,
                        zc_min=cfg.zc_min,
                        max_btc_beta_gap=cfg.max_btc_beta_gap,
                        max_pairs=cfg.max_pairs_pool,
                        exclude_btc_as_leg=cfg.exclude_btc_as_leg,
                    )
                else:
                    current_pool = form_pairs_peer_twin(
                        win_lp, active_idx, btc_idx,
                        k_peers=cfg.k_peers,
                        use_btc_resid=cfg.use_btc_resid,
                        n_pca=cfg.n_pca,
                        min_corr=cfg.min_corr,
                        adf_max=cfg.adf_max,
                        hl_min=max(6.0, cfg.hl_min),
                        hl_max=cfg.hl_max,
                        hurst_max=cfg.hurst_max,
                        vr_max=cfg.vr_max,
                        zc_min=cfg.zc_min,
                        max_btc_beta_gap=cfg.max_btc_beta_gap,
                        max_pairs=cfg.max_pairs_pool,
                    )
                if return_formations:
                    formations_cache[h] = current_pool

            # Refresh trackers with hysteresis (keep existing open trackers untouched!)
            new_trackers: dict[tuple, PairTracker] = {}
            for pk, pos in active_positions.items():
                if pk in trackers:
                    new_trackers[pk] = trackers[pk]
            for sp in current_pool:
                pk = _pair_key(sp)
                if pk in active_positions:
                    continue
                if pk in trackers and cfg.use_kalman:
                    tr = trackers[pk]
                    tr.spec = sp
                    tr.r_obs = sp.r_obs
                    tr.q_beta = sp.r_obs * cfg.kalman_q_ratio
                    new_trackers[pk] = tr
                else:
                    new_trackers[pk] = PairTracker(
                        spec=sp,
                        beta=sp.beta,
                        alpha=sp.alpha,
                        p_var=sp.r_obs * 0.1,
                        r_obs=sp.r_obs,
                        q_beta=sp.r_obs * cfg.kalman_q_ratio,
                    )
            trackers = new_trackers

        # 2. Update Kalman states (Q=0 frozen for open positions!) & evaluate exits at hour close `h`
        log_row = log_c[h]
        open_next = panel_5m.open[exec_t5]

        for pk, pos in list(active_positions.items()):
            s_cur = _compute_pair_spread_val(log_row, pos.spec.leg_a, pos.spec.legs_b, pos.spec.weights_b, pos.beta_entry)
            if not math.isfinite(s_cur):
                continue
            z_cur = (s_cur - pos.alpha_entry) / pos.sigma_entry
            hold_h = (exec_t5 - pos.entry_t5) / 12.0

            # Page-Hinkley online update on spread deviation
            if cfg.exit_page_hinkley > 0:
                dev = s_cur - pos.alpha_entry
                delta_ph = 0.25 * pos.sigma_entry
                pos.ph_cum_pos += dev - delta_ph
                if pos.ph_cum_pos < pos.ph_min_pos:
                    pos.ph_min_pos = pos.ph_cum_pos
                pos.ph_cum_neg += dev + delta_ph
                if pos.ph_cum_neg > pos.ph_max_neg:
                    pos.ph_max_neg = pos.ph_cum_neg

            # Check Partial TP1 -> BE (if enabled)
            if cfg.partial_tp1_z > cfg.z_exit and not pos.tp1_hit:
                hit_tp1 = (pos.side == 1 and z_cur >= -cfg.partial_tp1_z) or (pos.side == -1 and z_cur <= cfg.partial_tp1_z)
                if hit_tp1:
                    half_pnl = 0.5 * _unrealized_pnl_frac(pos, open_next, btc_idx)
                    fee_side = _effective_fee_side(len(pos.spec.legs_b))
                    half_fee = 0.5 * fee_side * (pos.notional_a + sum(pos.notionals_b))
                    if abs(pos.notional_btc) > 1e-9:
                        half_fee += 0.5 * (cfg.btc_fee_side_bps * 1e-4) * abs(pos.notional_btc)
                    pos.realized_partial_eq += (half_pnl - half_fee)
                    realized_eq += (half_pnl - half_fee)
                    pos.remaining_frac = 0.5
                    pos.tp1_hit = True
                    pos.be_armed = True

            # Check full exit conditions
            reason = None
            # (a) Mean-reversion Take-Profit (Leung-Li early exit z_exit)
            if (pos.side == 1 and z_cur >= -cfg.z_exit) or (pos.side == -1 and z_cur <= cfg.z_exit):
                reason = "tp_reversion"
            # (b) Z-score stop-loss
            elif cfg.z_stop > 0 and ((pos.side == 1 and z_cur <= -cfg.z_stop) or (pos.side == -1 and z_cur >= cfg.z_stop)):
                reason = "z_stop"
            # (c) Half-life scaled time-stop
            elif hold_h >= pos.max_hold_h:
                reason = "time_stop"
            # (d) Online structural-break exits (Phase 3)
            elif cfg.exit_vol_shock > 0:
                vs_a = float(micro.vol_shock_ratio[h, pos.spec.leg_a])
                vs_b = max(float(micro.vol_shock_ratio[h, b]) for b in pos.spec.legs_b)
                if (math.isfinite(vs_a) and vs_a >= cfg.exit_vol_shock) or (math.isfinite(vs_b) and vs_b >= cfg.exit_vol_shock):
                    reason = "exit_vol_shock"
            if reason is None and cfg.exit_page_hinkley > 0:
                ph_stat = (pos.ph_max_neg - pos.ph_cum_neg) if pos.side == 1 else (pos.ph_cum_pos - pos.ph_min_pos)
                if ph_stat > cfg.exit_page_hinkley * pos.sigma_entry:
                    reason = "exit_page_hinkley"
            if reason is None and cfg.exit_corr_drop > 0 and len(pos.spec.legs_b) == 1 and h >= 24:
                ra_24 = micro.ret_1h[h - 23:h + 1, pos.spec.leg_a]
                rb_24 = micro.ret_1h[h - 23:h + 1, pos.spec.legs_b[0]]
                m24 = np.isfinite(ra_24) & np.isfinite(rb_24)
                if m24.sum() >= 18:
                    sa = float(np.std(ra_24[m24]))
                    sb = float(np.std(rb_24[m24]))
                    if sa > 1e-8 and sb > 1e-8:
                        rho_24 = float(np.corrcoef(ra_24[m24], rb_24[m24])[0, 1])
                        if rho_24 < cfg.exit_corr_drop:
                            reason = "exit_corr_drop"

            if reason is not None:
                _close_position(pos, exec_t5, open_next, reason)

        # 3. Circuit Breaker check for new entries
        if cfg.circuit_breaker_csd:
            csd_v = float(micro.csd_1h[h])
            csd_p = float(micro.csd_p95[h])
            btc_1h = abs(float(micro.btc_ret_1h[h])) if math.isfinite(micro.btc_ret_1h[h]) else 0.0
            if (math.isfinite(csd_v) and math.isfinite(csd_p) and csd_v > csd_p) or (btc_1h > cfg.circuit_breaker_btc_1h):
                # Still update inactive Kalman trackers before skipping entries
                if cfg.use_kalman:
                    for pk, tr in trackers.items():
                        if pk in active_positions:
                            continue
                        ya = float(log_row[tr.spec.leg_a])
                        xb = sum(w * float(log_row[b]) for b, w in zip(tr.spec.legs_b, tr.spec.weights_b))
                        if math.isfinite(ya) and math.isfinite(xb):
                            _, _, tr.beta, tr.p_var = kalman_step_1d(ya, xb, tr.beta, tr.alpha, tr.p_var, tr.q_beta, tr.r_obs, False)
                continue

        # 4. Scan candidate pairs for new entries
        if len(active_positions) >= cfg.max_concurrent_pairs:
            continue

        entry_t5 = exec_t5 + cfg.entry_lag_5m
        entry_open_row = panel_5m.open[entry_t5]

        candidates: list[tuple[float, PairSpec, int, float, float, float, float]] = []
        # tuple: (priority_weight, spec, side, z_val, beta_cur, alpha_cur, sigma_cur)

        for sp in current_pool:
            pk = _pair_key(sp)
            if pk in active_positions:
                continue
            if cooldown_until_h.get(pk, -1) > h:
                continue
            if coin_usage.get(sp.leg_a, 0) >= cfg.max_pairs_per_coin:
                continue
            if any(coin_usage.get(b, 0) >= cfg.max_pairs_per_coin for b in sp.legs_b):
                continue

            # Require valid 1h bar & valid entry open prices on all legs
            if not (tier_mask[h, sp.leg_a] and all(tier_mask[h, b] for b in sp.legs_b)):
                continue
            pa_in = float(entry_open_row[sp.leg_a])
            if not (math.isfinite(pa_in) and pa_in > 0):
                continue
            if any(not (math.isfinite(float(entry_open_row[b])) and float(entry_open_row[b]) > 0) for b in sp.legs_b):
                continue

            tr = trackers.get(pk)
            beta_cur = tr.beta if (tr is not None and cfg.use_kalman) else sp.beta
            alpha_cur = sp.alpha
            sigma_cur = sp.sigma

            if cfg.use_kalman and tr is not None:
                ya = float(log_row[sp.leg_a])
                xb = sum(w * float(log_row[b]) for b, w in zip(sp.legs_b, sp.weights_b))
                if not (math.isfinite(ya) and math.isfinite(xb)):
                    continue
                # Step Kalman causally using bar `h` close
                innov, _, new_b, new_p = kalman_step_1d(ya, xb, tr.beta, tr.alpha, tr.p_var, tr.q_beta, tr.r_obs, False)
                tr.beta = new_b
                tr.p_var = new_p
                beta_cur = new_b
                s_cur = ya - beta_cur * xb
            else:
                s_cur = _compute_pair_spread_val(log_row, sp.leg_a, sp.legs_b, sp.weights_b, beta_cur)
                if not math.isfinite(s_cur):
                    continue

            # Rolling z-score window (strictly <= h)
            if cfg.z_window_hours > 0 and h >= cfg.z_window_hours:
                win_a = log_c[h - cfg.z_window_hours + 1:h + 1, sp.leg_a]
                win_b = np.zeros(cfg.z_window_hours, dtype=np.float64)
                for b, w in zip(sp.legs_b, sp.weights_b):
                    win_b += w * log_c[h - cfg.z_window_hours + 1:h + 1, b]
                s_win = win_a - beta_cur * win_b
                s_win = s_win[np.isfinite(s_win)]
                if len(s_win) < cfg.z_window_hours // 2:
                    continue
                if cfg.use_mad_scale:
                    alpha_cur, sigma_cur = mad_scale(s_win)
                else:
                    alpha_cur = float(np.mean(s_win))
                    sigma_cur = float(np.std(s_win))
                if sigma_cur < 1e-4:
                    continue

            z_val = (s_cur - alpha_cur) / sigma_cur

            # Cost-aware entry threshold: require expected reversion (|z| - z_exit)*sigma >= kappa * C_RT
            fee_side = _effective_fee_side(len(sp.legs_b))
            c_rt = 2.0 * fee_side * (1.0 + beta_cur)
            if cfg.btc_3leg_hedge:
                c_rt += 2.0 * (cfg.btc_fee_side_bps * 1e-4) * abs(sp.residual_btc_beta)
            z_req = max(cfg.z_entry, cfg.z_exit + (cfg.cost_floor_kappa * c_rt) / sigma_cur)

            if abs(z_val) < z_req:
                continue
            # Also don't enter if already past z_stop!
            if cfg.z_stop > 0 and abs(z_val) >= cfg.z_stop * 0.90:
                continue

            side = -1 if z_val > 0 else 1  # z > 0 => A expensive vs B => Short A / Long B

            # --- Phase 3 Microstructure Filters (evaluated strictly at hour `h`) ---
            # Stretched leg: if side == -1 (Short A / Long B), A jumped UP (stretched=+1 on A, -1 on B)
            #                if side == +1 (Long A / Short B), A dropped DOWN (stretched=-1 on A, +1 on B)
            if cfg.veto_vol_shock > 0:
                vs_a = float(micro.vol_shock_ratio[h, sp.leg_a])
                vs_b = max(float(micro.vol_shock_ratio[h, b]) for b in sp.legs_b)
                if (math.isfinite(vs_a) and vs_a >= cfg.veto_vol_shock) or (math.isfinite(vs_b) and vs_b >= cfg.veto_vol_shock):
                    continue

            # Compute leg-differential microstructure signs oriented WITH the spread stretch (+ means moving WITH stretch)
            stretch_sign = -side  # +1 if spread stretched UP (A up vs B), -1 if spread stretched DOWN (A down vs B)
            sp_imb_a = float(micro.spot_imb_4h[h, sp.leg_a])
            sp_imb_b = float(sum(w * float(micro.spot_imb_4h[h, b]) for b, w in zip(sp.legs_b, sp.weights_b)))
            oi_a = float(micro.oi_chg_4h[h, sp.leg_a])
            oi_b = float(sum(w * float(micro.oi_chg_4h[h, b]) for b, w in zip(sp.legs_b, sp.weights_b)))

            if cfg.veto_spot_breakout > 0 and math.isfinite(sp_imb_a) and math.isfinite(sp_imb_b):
                # Veto if spot flow strongly confirms the spread stretch AND OI is expanding on the stretched leg
                spot_diff_stretch = stretch_sign * (sp_imb_a - sp_imb_b)
                oi_stretched = oi_a if stretch_sign > 0 else oi_b
                if spot_diff_stretch >= cfg.veto_spot_breakout and math.isfinite(oi_stretched) and oi_stretched > 0.0:
                    continue

            if cfg.veto_oi_inflow > 0:
                oiz_a = float(micro.oi_z_4h[h, sp.leg_a])
                oiz_b = float(sum(w * float(micro.oi_z_4h[h, b]) for b, w in zip(sp.legs_b, sp.weights_b)))
                oiz_max = max(oiz_a if math.isfinite(oiz_a) else 0.0, oiz_b if math.isfinite(oiz_b) else 0.0)
                if oiz_max >= cfg.veto_oi_inflow:
                    continue

            if cfg.req_oi_deleverage:
                # Require negative OI change on at least the stretched leg (liquidation/deleveraging dislocation)
                oi_min = min(oi_a if math.isfinite(oi_a) else 0.0, oi_b if math.isfinite(oi_b) else 0.0)
                if oi_min >= 0.0:
                    continue

            if cfg.req_perp_overshoot > 0:
                div_a = float(micro.perp_minus_spot_imb_4h[h, sp.leg_a])
                div_b = float(sum(w * float(micro.perp_minus_spot_imb_4h[h, b]) for b, w in zip(sp.legs_b, sp.weights_b)))
                if not (math.isfinite(div_a) and math.isfinite(div_b)):
                    continue
                if stretch_sign * (div_a - div_b) < cfg.req_perp_overshoot:
                    continue

            if cfg.req_basis_stretch > 0:
                bz_a = float(micro.basis_z_168h[h, sp.leg_a])
                bz_b = float(sum(w * float(micro.basis_z_168h[h, b]) for b, w in zip(sp.legs_b, sp.weights_b)))
                if not (math.isfinite(bz_a) and math.isfinite(bz_b)):
                    continue
                if stretch_sign * (bz_a - bz_b) < cfg.req_basis_stretch:
                    continue

            if cfg.max_funding_adverse_bps > 0:
                # Expected 24h (3 intervals) adverse funding carry from causal basis proxy
                fa = float(micro.funding_proxy_8h[h, sp.leg_a])
                fb = float(sum(w * float(micro.funding_proxy_8h[h, b]) for b, w in zip(sp.legs_b, sp.weights_b)))
                if math.isfinite(fa) and math.isfinite(fb):
                    carry_8h = -side * fa + side * beta_cur * fb  # positive = we receive, negative = we pay
                    adverse_24h_bps = -3.0 * carry_8h * 1e4
                    if adverse_24h_bps > cfg.max_funding_adverse_bps:
                        continue

            # Priority weight: net expected edge per unit half-life
            exp_net = (abs(z_val) - cfg.z_exit) * sigma_cur - c_rt
            prio = exp_net / math.sqrt(max(sp.half_life, 4.0))
            if prio <= 0:
                continue
            candidates.append((prio, sp, side, float(z_val), float(beta_cur), float(alpha_cur), float(sigma_cur)))

        if not candidates:
            continue

        # 5. Anti-hub-coin selection: Exact Maximum Weight Graph Matching for 1-vs-1 (cap=1), else greedy
        selected: list[tuple[float, PairSpec, int, float, float, float, float]] = []
        if cfg.architecture == "1v1" and cfg.max_pairs_per_coin == 1 and len(candidates) > 1:
            G = nx.Graph()
            edge_map: dict[tuple[int, int], tuple] = {}
            for cand in candidates:
                prio, sp = cand[0], cand[1]
                u, v = sp.leg_a, sp.legs_b[0]
                a_node, b_node = (u, v) if u < v else (v, u)
                if (a_node, b_node) not in edge_map or prio > edge_map[(a_node, b_node)][0]:
                    edge_map[(a_node, b_node)] = cand
                    G.add_edge(a_node, b_node, weight=prio)
            matching = nx.max_weight_matching(G, maxcardinality=False)
            matched_cands = []
            for u, v in matching:
                key = (u, v) if u < v else (v, u)
                matched_cands.append(edge_map[key])
            matched_cands.sort(key=lambda x: x[0], reverse=True)
            selected = matched_cands
        else:
            candidates.sort(key=lambda x: x[0], reverse=True)
            selected = candidates

        # 6. Open selected positions respecting portfolio caps & risk-normalized sizing
        cur_gross = sum((p.notional_a + sum(p.notionals_b)) * p.remaining_frac for p in active_positions.values())

        for prio, sp, side, z_val, beta_cur, alpha_cur, sigma_cur in selected:
            if len(active_positions) >= cfg.max_concurrent_pairs:
                break
            if coin_usage.get(sp.leg_a, 0) >= cfg.max_pairs_per_coin:
                continue
            if any(coin_usage.get(b, 0) >= cfg.max_pairs_per_coin for b in sp.legs_b):
                continue

            # Risk sizing: 1R loss = `risk_per_trade_pct` at stop distance `(z_stop - |z_val|)*sigma` (or 2*sigma)
            stop_z_dist = max(1.0, (cfg.z_stop - abs(z_val)) if cfg.z_stop > abs(z_val) else 2.0)
            stop_spread = stop_z_dist * sigma_cur
            notional_a = (cfg.risk_per_trade_pct * 0.01) / max(stop_spread, 0.005)
            # Hard per-pair gross notional cap
            max_na = cfg.max_pair_gross_notional / (1.0 + beta_cur)
            notional_a = min(notional_a, max_na)
            pair_gross = notional_a * (1.0 + beta_cur)
            if cur_gross + pair_gross > cfg.max_gross_leverage:
                continue

            notionals_b = tuple(notional_a * beta_cur * w for w in sp.weights_b)
            notional_btc = (-side * notional_a * sp.residual_btc_beta) if cfg.btc_3leg_hedge else 0.0

            pa_in = float(entry_open_row[sp.leg_a])
            pbs_in = tuple(float(entry_open_row[b]) for b in sp.legs_b)
            pbtc_in = float(entry_open_row[btc_idx])

            fee_side = _effective_fee_side(len(sp.legs_b))
            fee_entry = fee_side * pair_gross
            if abs(notional_btc) > 1e-9:
                fee_entry += (cfg.btc_fee_side_bps * 1e-4) * abs(notional_btc)

            realized_eq -= fee_entry
            cur_gross += pair_gross

            max_hold_h = min(cfg.max_time_stop_h, max(cfg.min_time_stop_h, cfg.hl_time_mult * sp.half_life))

            pos = ActivePos(
                pair_key=_pair_key(sp),
                spec=sp,
                side=side,
                entry_h=h,
                entry_t5=entry_t5,
                entry_ts_ms=int(panel_5m.ts_ms[entry_t5]),
                entry_price_a=pa_in,
                entry_prices_b=pbs_in,
                entry_price_btc=pbtc_in,
                notional_a=notional_a,
                notionals_b=notionals_b,
                notional_btc=notional_btc,
                beta_entry=beta_cur,
                alpha_entry=alpha_cur,
                sigma_entry=sigma_cur,
                z_entry=z_val,
                fee_entry_eq=fee_entry,
                est_exit_fee_eq=fee_entry,
                max_hold_h=max_hold_h,
                last_valid_a=pa_in,
                last_valid_b=pbs_in,
                last_valid_btc=pbtc_in,
            )
            active_positions[pos.pair_key] = pos
            _inc_coin(pos, +1)

    # Close any positions still open at the end of the evaluation window (mark at last available bar)
    last_t5 = end_t5 - 1
    last_close = panel_5m.close[last_t5]
    for pos in list(active_positions.values()):
        _close_position(pos, last_t5, last_close, "end_of_period")
    eq_5m[-1] = realized_eq

    trades_df = pd.DataFrame(trades)
    return trades_df, panel_5m.ts_ms[start_t5:end_t5], eq_5m, (formations_cache if return_formations else None)
