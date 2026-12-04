"""Phase 8: SINGLE-SHOT DOUBLE BLIND OUT-OF-SAMPLE EXAM for Frozen Path A & Path B Candidates.

STRICT SCIENTIFIC PROTOCOL:
  - Both candidates were designed and FROZEN strictly on DEV (`2024-09-01 .. 2026-07-01` UTC) in
    `src/statarb/path_ab_strategies.py`. ZERO parameter edits permitted!
  - Runs IDENTICALLY across all 3 eras (39 clean intact months):
      1. `DEV`  (`2024-09-01 .. 2026-07-01`, 22m): in-sample discovery benchmark
      2. `HIST` (`2022-05-01 .. 2023-05-01`, 12m, VIRGIN BLIND): Luna crash, 3AC, FTX, 2023 Q1 squeeze
      3. `FWD`  (`2026-07-01 .. 2026-12-03`, 5.1m, BLIND): late-2026 alt contraction & Nov crash
  - Evaluates:
      - Path A (`PATH_A_AL_A_K5`, Tier A `$25M+`, `gross=0.85`):
          `TKR_6bps`, `PCXL_2b_o0_60m` (anti-illusion VIP0), `PCXL_2b_o5_60m` (VIP0 passive), `PCXL_0b_o5_60m` (VIP4)
      - Path B (`PATH_B_CTA_2S`, `50% EWMAC_Slow_Top10A + 50% DualMom_BTC_Bot12B`, `1.35x` vol-scaled):
          `12 bps` RT standard taker + `20 bps + 5m lag` stress + individual sleeves `S1` & `S2`
      - Combined (`PATH_AB_COMBO`): `50% Path A (VIP0 o5) + 50% Path B (12 bps)`
      - Benchmarks: `BTC Buy-and-Hold` + `Vol-Targeted 15% BTC`
      - Exact historical `binance.funding_rate` audited across all covered months (`2023-01..2026-09`)
        with calibrated causal basis proxy strictly outside funding coverage.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from statarb.ch import DATA_DIR
from statarb.cta_engine import CTAConfig, run_cta_5m_sim
from statarb.data_loader import (
    LOCKBOX_START_MS,
    Panel1H,
    Panel5M,
    load_funding_rates,
    load_panel_1h,
    load_panel_5m,
)
from statarb.maker_engine import MakerExecConfig
from statarb.microstructure import compute_micro_features
from statarb.path_ab_strategies import (
    eval_5m_equity,
    run_frozen_path_a,
    run_frozen_path_b_sleeve1,
    run_frozen_path_b_sleeve2,
)
from statarb.simulator import _build_funding_lookup


HIST_EXAM_START_MS = int(datetime(2022, 5, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
HIST_EXAM_END_MS = int(datetime(2023, 5, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)


def load_hist_panels() -> tuple[Panel1H, Panel5M, pd.DataFrame]:
    p1_dir = DATA_DIR / "panels_hist" / "1h"
    p5_dir = DATA_DIR / "panels_hist" / "5m"
    symbols = json.loads((p1_dir / "symbols.json").read_text())
    sym_to_idx = {s: i for i, s in enumerate(symbols)}
    ts_1h_full = np.load(p1_dir / "ts_ms.npy")
    ts_5m_full = np.load(p5_dir / "ts_ms.npy")
    n_h_cut = int(np.searchsorted(ts_1h_full, HIST_EXAM_END_MS))
    n_5_cut = n_h_cut * 12
    ts_1h = ts_1h_full[:n_h_cut]
    ts_5m = ts_5m_full[:n_5_cut]

    def _l1(name: str) -> np.ndarray:
        return np.load(p1_dir / f"{name}.npy")[:n_h_cut]

    def _l5(name: str) -> np.ndarray:
        return np.load(p5_dir / f"{name}.npy", mmap_mode="r")[:n_5_cut]

    exam_h = int(np.searchsorted(ts_1h, HIST_EXAM_START_MS))
    h2_h = int(np.searchsorted(ts_1h, int(datetime(2022, 11, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)))

    p1 = Panel1H(
        ts_ms=ts_1h, symbols=symbols, sym_to_idx=sym_to_idx,
        bar_count=_l1("bar_count"), open=_l1("open"), high=_l1("high"), low=_l1("low"), close=_l1("close"),
        qv=_l1("qv"), tb_qv=_l1("tb_qv"), trades=_l1("trades"),
        spot_close=_l1("spot_close"), spot_qv=_l1("spot_qv"), spot_tb_qv=_l1("spot_tb_qv"),
        basis_last=_l1("basis_last"), basis_mean=_l1("basis_mean"),
        oi_contracts=_l1("oi_contracts"), oi_value=_l1("oi_value"),
        ls_top_pos=_l1("ls_top_pos"), ls_global_cnt=_l1("ls_global_cnt"), ls_taker=_l1("ls_taker"),
        rolling_30d_daily_qv=_l1("rolling_30d_daily_qv"),
        in_tier_a=_l1("in_tier_a"), in_tier_b=_l1("in_tier_b"),
        dev_start_idx=exam_h, h2_start_idx=h2_h, split="hist_blind_2022_2023",
    )
    lv_raw = np.load(p5_dir / "last_valid_5m.npy")
    p5 = Panel5M(
        ts_ms=ts_5m, symbols=symbols, sym_to_idx=sym_to_idx,
        open=_l5("open"), high=_l5("high"), low=_l5("low"), close=_l5("close"), qv=_l5("qv"),
        first_valid_5m=np.load(p5_dir / "first_valid_5m.npy"),
        last_valid_5m=np.minimum(lv_raw, n_5_cut - 1),
        split="hist_blind_2022_2023",
    )
    fdf = pd.read_parquet(DATA_DIR / "raw_hist_2022_2024" / "funding_rate_2023_2024.parquet")
    return p1, p5, fdf


def run_era(
    tag: str,
    p1: Panel1H,
    p5: Panel5M,
    fdf: pd.DataFrame,
    *,
    eval_start_h: int,
    eval_end_h: int | None = None,
    h2_ms: int | None = None,
) -> dict:
    micro = compute_micro_features(p1)
    fmat = _build_funding_lookup(fdf, p1.symbols, p1.ts_ms)
    btc_idx = p1.sym_to_idx["BTCUSDT"]
    end_h = (len(p1.ts_ms) - 1) if eval_end_h is None else eval_end_h
    start_t5 = eval_start_h * 12
    end_t5 = min(len(p5.ts_ms), (end_h + 1) * 12)
    ts_5m = p5.ts_ms[start_t5:end_t5]
    btc_5m = p5.close[start_t5:end_t5, btc_idx].astype(np.float64)

    print(f"\n==================== {tag} ====================")
    hdr = (
        f"{'Frozen Candidate / Benchmark':36s} | {'Net%':>6s} | {'Gr%':>6s} | {'Fee%':>6s} | {'Fnd%':>6s} "
        f"| {'dPF':>4s} | {'wo2':>4s} | {'H1  /H2  ':>9s} | {'SR':>5s} | {'DD5m%':>6s} | {'Calm':>5s} | {'M+':>5s} | {'BTCr':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))

    era_out = {}

    def _log(name: str, ev: dict, gr: float | None = None, fe: float | None = None, fn: float | None = None, extra: dict | None = None):
        gr_s = f"{gr:+6.1f}" if gr is not None else "    --"
        fe_s = f"{fe:+6.1f}" if fe is not None else "    --"
        fn_s = f"{fn:+6.1f}" if fn is not None else "    --"
        print(
            f"{name:36s} | {ev['net_pct']:+6.1f} | {gr_s} | {fe_s} | {fn_s} "
            f"| {ev['dPF']:4.2f} | {ev['wo2']:4.2f} | {ev['H1']:4.2f}/{ev['H2']:4.2f} "
            f"| {ev['SR']:+5.2f} | {ev['DD5m']:+6.2f} | {ev['calmar']:+5.2f} | {ev['M_pos']:>5s} | {ev['BTCr']:+5.2f}",
            flush=True,
        )
        rec = {k: v for k, v in ev.items()}
        if gr is not None:
            rec["gross_pct"] = gr; rec["fee_pct"] = fe; rec["fund_pct"] = fn
        if extra:
            rec.update(extra)
        era_out[name] = rec

    # 0. Benchmarks
    btc_eq = btc_5m / btc_5m[0]
    _log("BENCH_BTC_BuyAndHold", eval_5m_equity(btc_eq, ts_5m, btc_5m, h2_ms=h2_ms), gr=round((btc_eq[-1]-1)*100, 1), fe=0.0, fn=0.0)

    ones_sig = np.ones(p1.close.shape, dtype=np.float32)
    r_vbtc = run_cta_5m_sim(
        p1, p5, micro, ones_sig, fmat,
        CTAConfig(tier="A", top_n=1, rebalance_h=24, short_scale=0.0, target_vol_ann=0.15),
        eval_start_h=eval_start_h, eval_end_h=end_h,
    )
    _log("BENCH_VolTgt15_BTC", eval_5m_equity(r_vbtc["eq_5m"], ts_5m, btc_5m, h2_ms=h2_ms),
         gr=r_vbtc["metrics"]["gross_pct"], fe=r_vbtc["metrics"]["fee_pct"], fn=r_vbtc["metrics"]["fund_pct"])

    # 1. PATH A — Frozen Avellaneda-Lee PCA K=5 W=14d Tier A (gross=0.85)
    pa_modes = [
        ("PATHA_AL_A_K5_TKR_6bps",        MakerExecConfig(exec_mode="ideal", fee_maker_bps=6.0, use_exact_funding=True)),
        ("PATHA_AL_A_K5_VIP0_o0_60m",     MakerExecConfig(exec_mode="passive_cancel", fee_maker_bps=2.0, fee_taker_bps=6.0, offset_bps=0.0, fill_window_bars=12, use_exact_funding=True)),
        ("PATHA_AL_A_K5_VIP0_o5_60m",     MakerExecConfig(exec_mode="passive_cancel", fee_maker_bps=2.0, fee_taker_bps=6.0, offset_bps=5.0, fill_window_bars=12, use_exact_funding=True)),
        ("PATHA_AL_A_K5_VIP4_o5_60m",     MakerExecConfig(exec_mode="passive_cancel", fee_maker_bps=0.0, fee_taker_bps=6.0, offset_bps=5.0, fill_window_bars=12, use_exact_funding=True)),
    ]
    eq_pa_vip0_o5 = None
    for nm, ecfg in pa_modes:
        r_pa = run_frozen_path_a(p1, p5, micro, fmat, exec_cfg=ecfg, target_gross=0.85, eval_start_h=eval_start_h, eval_end_h=end_h)
        m_pa = r_pa["metrics"]
        ev_pa = eval_5m_equity(r_pa["eq_5m"], ts_5m, btc_5m, h2_ms=h2_ms)
        _log(nm, ev_pa, gr=m_pa["gross_pct"], fe=m_pa["fee_pct"], fn=m_pa["fund_pct"],
             extra={"fill_pct": m_pa["fill_pct"], "mkr_vol_pct": m_pa["mkr_vol_pct"], "adv_bps": m_pa["adv_bps"]})
        if nm == "PATHA_AL_A_K5_VIP0_o5_60m":
            eq_pa_vip0_o5 = r_pa["eq_5m"]

    # 2. PATH B — Frozen CTA-2S (S1 EWMAC_Slow_Top10A + S2 DualMom_BTC_Bot12B) at 12 bps RT & 20 bps+5m stress
    r_s1 = run_frozen_path_b_sleeve1(p1, p5, micro, fmat, fee_side_bps=6.0, entry_lag_5m=0, eval_start_h=eval_start_h, eval_end_h=end_h)
    r_s2 = run_frozen_path_b_sleeve2(p1, p5, micro, fmat, fee_side_bps=6.0, entry_lag_5m=0, eval_start_h=eval_start_h, eval_end_h=end_h)
    _log("PATHB_S1_EWMAC_Slow_12b", eval_5m_equity(r_s1["eq_5m"], ts_5m, btc_5m, h2_ms=h2_ms),
         gr=r_s1["metrics"]["gross_pct"], fe=r_s1["metrics"]["fee_pct"], fn=r_s1["metrics"]["fund_pct"])
    _log("PATHB_S2_DualMom_BTC_Bot12B_12b", eval_5m_equity(r_s2["eq_5m"], ts_5m, btc_5m, h2_ms=h2_ms),
         gr=r_s2["gross_pct"], fe=r_s2["fee_pct"], fn=r_s2["fund_pct"])

    eq_cta2s = 1.0 + 1.35 * (0.5 * (r_s1["eq_5m"] - 1.0) + 0.5 * (r_s2["eq_5m"] - 1.0))
    gr_2s = round(1.35 * 0.5 * (r_s1["metrics"]["gross_pct"] + r_s2["gross_pct"]), 1)
    fe_2s = round(1.35 * 0.5 * (r_s1["metrics"]["fee_pct"] + r_s2["fee_pct"]), 1)
    fn_2s = round(1.35 * 0.5 * (r_s1["metrics"]["fund_pct"] + r_s2["fund_pct"]), 1)
    _log("PATHB_CTA_2S_1.35x_12bps", eval_5m_equity(eq_cta2s, ts_5m, btc_5m, h2_ms=h2_ms), gr=gr_2s, fe=fe_2s, fn=fn_2s)

    # Stress 20 bps RT + 5m lag
    r_s1_st = run_frozen_path_b_sleeve1(p1, p5, micro, fmat, fee_side_bps=10.0, entry_lag_5m=1, eval_start_h=eval_start_h, eval_end_h=end_h)
    r_s2_st = run_frozen_path_b_sleeve2(p1, p5, micro, fmat, fee_side_bps=10.0, entry_lag_5m=1, eval_start_h=eval_start_h, eval_end_h=end_h)
    eq_cta2s_st = 1.0 + 1.35 * (0.5 * (r_s1_st["eq_5m"] - 1.0) + 0.5 * (r_s2_st["eq_5m"] - 1.0))
    gr_st = round(1.35 * 0.5 * (r_s1_st["metrics"]["gross_pct"] + r_s2_st["gross_pct"]), 1)
    fe_st = round(1.35 * 0.5 * (r_s1_st["metrics"]["fee_pct"] + r_s2_st["fee_pct"]), 1)
    fn_st = round(1.35 * 0.5 * (r_s1_st["metrics"]["fund_pct"] + r_s2_st["fund_pct"]), 1)
    _log("PATHB_CTA_2S_1.35x_20bps+5m", eval_5m_equity(eq_cta2s_st, ts_5m, btc_5m, h2_ms=h2_ms), gr=gr_st, fe=fe_st, fn=fn_st)

    # 3. Combined Path A (VIP0 o5) + Path B (CTA-2S 12bps) 50/50
    eq_combo = 1.0 + 0.5 * (eq_pa_vip0_o5 - 1.0) + 0.5 * (eq_cta2s - 1.0)
    _log("COMBO_50A_VIP0_50B_CTA2S", eval_5m_equity(eq_combo, ts_5m, btc_5m, h2_ms=h2_ms))

    return era_out


def main() -> None:
    all_out = {}

    # 1. DEV (2024-09-01 .. 2026-07-01, 22m)
    p1_dev = load_panel_1h("dev")
    p5_dev = load_panel_5m("dev", mmap=True)
    fdf_dev = load_funding_rates()
    all_out["DEV_2024_09_2026_07"] = run_era(
        "DEV (2024-09..2026-06, 22m, IN-SAMPLE)",
        p1_dev, p5_dev, fdf_dev,
        eval_start_h=p1_dev.dev_start_idx,
        h2_ms=int(p1_dev.ts_ms[p1_dev.h2_start_idx]),
    )

    # 2. VIRGIN HIST BLIND EXAM (2022-05-01 .. 2023-05-01, 12m — NEVER SEEN BY PATH A/B!)
    p1_hist, p5_hist, fdf_hist = load_hist_panels()
    all_out["HIST_2022_05_2023_05"] = run_era(
        "VIRGIN HIST BLIND EXAM (2022-05..2023-05, 12m: Luna/3AC/FTX/23Q1)",
        p1_hist, p5_hist, fdf_hist,
        eval_start_h=p1_hist.dev_start_idx,
        h2_ms=int(p1_hist.ts_ms[p1_hist.h2_start_idx]),
    )

    # 3. FWD BLIND EXAM (2026-07-01 .. 2026-12-03, 5.1m — NEVER SEEN BY PATH A/B!)
    p1_full = load_panel_1h("full_lockbox", allow_lockbox=True)
    p5_full = load_panel_5m("full_lockbox", allow_lockbox=True, mmap=True)
    fwd_start_h = int(np.searchsorted(p1_full.ts_ms, LOCKBOX_START_MS))
    all_out["FWD_2026_07_2026_12"] = run_era(
        "FWD BLIND EXAM (2026-07..2026-12, 5.1m)",
        p1_full, p5_full, fdf_dev,
        eval_start_h=fwd_start_h,
        h2_ms=None,
    )

    out_path = DATA_DIR / "results" / "phase8_path_ab_double_blind_oos.json"
    out_path.write_text(json.dumps(all_out, indent=2))
    print(f"\n[Phase 8] Saved full 3-era Double Blind OOS results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
