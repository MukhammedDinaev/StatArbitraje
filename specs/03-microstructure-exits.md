# Spec 03 — Phase 3 Microstructure Conditioning, Exit Geometry, Alternative Families & Candidate Freeze

All experiments strictly on **DEV (`2024-09-01` .. `2026-07-01` UTC)**; **LOCKBOX (`2026-07-01` .. `2026-12-03`) remains physically sealed and untouched.**
All metrics reported at **24 bps** base taker fees (`6 bps/side × 4` legs for `β=1`), and from Phase 3C onward **every candidate is audited BOTH at 24 bps AND at 24 bps + EXACT historical Binance funding (`binance.funding_rate`)**.

Scripts & saved results:
- `scripts/phase3_anatomy.py`, `scripts/phase3_anatomy_funded.py` → `data/results/anatomy_*.parquet`
- `scripts/phase3b_track1_micro.py` → `data/results/phase3b_track1_micro.json` (12 runs)
- `scripts/phase3_ablations.py` → `data/results/phase3_ablations.json` (62 runs)
- `scripts/phase3c_blowoff_pairs.py` → `data/results/phase3c_blowoff_pairs.json` (54 runs)
- `scripts/phase3d_alt_families.py` → `data/results/phase3d_alt_families.json` (20 runs)
- `scripts/phase3d_wf_meta_and_combos.py` → `data/results/phase3d_wf_meta_and_combos.json` (64 runs)
- `scripts/phase3e_pms_plateau_audit.py` → `data/results/phase3e_pms_plateau_audit.json` (66 runs)

---

## 1. Track 1 (Classic 21d Price-Level Cointegration) + Microstructure — Definitively Rejected (`NO-GO`)
Across **48 total variants** (36 Phase 2 baselines + 12 Phase 3B microstructure/structural-break upgrades: Page-Hinkley, corr-drop, vol-shock, CSD regime veto, OI/basis/CVD divergence, funding-proxy guard):
- Best Track 1 result reached `PF = 1.01` (`+28 bps` gross vs `24 bps` fees = `+4 bps` net; `H1=1.10 / H2=0.88`), dropping to **`PF = 0.95–0.96`** with exact funding.
- **Root cause:** ~82–86% of 21-day cointegrated crypto pairs lose level-stationarity OOS within 7 days (Phase 1 EDA), leaving gross reversion (`+15..+28 bps`) unable to clear `24–40 bps` taker fees.

---

## 2. Critical Microstructure Discovery #1: The Binance Ex-Dividend Funding Trap
Auditing Track 2 (`pump_fade`: Short overextended coin A / Long BTC-beta-matched correlated peer B) against exact `binance.funding_rate` exposed a major pitfall invisible in price-only backtests:
- On unfiltered `L=24h pump_fade` (`Tier B`), exact funding averaged **`-46.4 bps/trade`** (`Tier A: -39.3 bps/trade`), turning `PF = 1.07` (no-fund) into `PF = 0.99` (funded).
- **95.4% of total funding drag** came from just **12–16%** of trades (`funding < -50 bps`, `q05 = -279 bps`), while median funding was `-0.5..-0.9 bps`.
- On extreme backwardation (`basis_a_bps <= -80 bps`), `Gross = +336 bps` was **80% offset by `-268 bps` funding** (`Net = +45 bps`, `PF = 1.06`) — i.e., **ex-dividend funding pricing**.
- **Family 3 (Carry-Positive Basis/Funding Convergence Pairs — 12 variants):** Attempting to *collect* funding (Long backwardated coin A / Short calm peer B, or Short contango coin A / Long peer B) confirmed symmetric market efficiency:
  - Long backwardation collected `+85..+121 bps` funding, but lost `-52..-94 bps` gross price drift + `23 bps` fees (`PF = 1.01–1.12`, `wo2 = 0.90–1.07`, `9–13/22` M+).
  - Short contango collected only `+6..+11 bps` funding while losing `-55..-110 bps` gross (`PF = 0.72–0.89`).

---

## 3. Critical Microstructure Discovery #2: Perp-Exhaustion vs Spot-FOMO (`perp_minus_spot_imb_4h`)
Decomposing acute 4h blow-off dislocations (`BO24`: `L=24h, z >= 2.8, min_spread >= 10%, ret_4h_a >= 9%`) by `pms = perp_imb_4h - spot_imb_4h` (computed strictly from `futures_klines` and `spot_klines` taker buy volume `2*tb_qv - qv`, 99.90–100.0% finite) cleanly separated two distinct market regimes:
1. **Perp-Driven Short-Liquidation Squeeze (`pms > -0.04`):** Aggressive perp taker buying (`pi = +0.016..+0.050`), extreme backwardation (`-68..-128 bps`), brutal funding drain (`-59..-103 bps`), and poor/negative funded reversion (`PF = 0.62–1.15`).
2. **Spot-FOMO Climax with Exhausted Perp Taker Flow (`pms <= -0.04`):** Retail/spot FOMO buying (`si = +0.06..+0.16`) while perp smart money absorbs/sells (`pi ≈ +0.008..+0.011`). Because perp is NOT in a forced short-liquidation cascade, **funding stays mild (`-21..-34 bps`)** while post-climax mean-reversion delivers **`+222..+254 bps` gross (`+160..+206 bps` net after fees & exact funding)**.

### Cross-Horizon, Cross-Tier & Architecture Generalization (`pms <= -0.04`, 6/6 improved!)
| Independent Engine | Baseline `PF` (24 bps / wF) | With `pms <= -0.04` `PF` (24 bps / wF) | Funding Drag Shift | Net bps (wF) Shift |
|---|---:|---:|---:|---:|
| `L = 2h` Ultra-Fast (`z=4.5, s=9%, h=12`) | `1.24 / 1.16` | **`1.34 / 1.29`** | `-28 → -18 bps` | `+58 → +96` |
| `L = 6h` (`z=3.5, s=10%, h=18`) | `1.13 / 1.05` | **`1.18 / 1.13`** | `-30 → -19 bps` | `+32 → +57` |
| `L = 12h` (`z=3.5, s=10%, h=18`) | `1.10 / 1.02` | **`1.24 / 1.18`** | `-36 → -24 bps` | `+16 → +68` |
| `Tier A` (`>= $25M/d`, `BO24`) | `1.18 / 1.08` | **`1.30 / 1.24`** | `-43 → -24 bps` | `+65 → +137` |
| `Peer-Twin K=3` (`BO24`) | `1.23 / 1.07` | **`1.49 / 1.36`** (`H1 1.34 / H2 1.39`) | `-75 → -45 bps` | `+55 → +141` |
| **`1-vs-1 BO24` (`h=18` / `h=12`)** | `1.27 / 1.15` | **`1.52 / 1.43`** (`h12: 1.55 / 1.46`) | `-52 → -28 bps` | `+87 → +175` |

### Wide Flat Parameter Plateau Around `BO24 + pms <= -0.04` (DEV, 24 bps / Exact Funding)
- **`max_perp_minus_spot_a`:** `-0.03` (`1.47 / 1.36`), **`-0.04` (`1.52 / 1.43`)**, **`-0.05` (`1.53 / 1.46`)**, `-0.06` (`1.45 / 1.39`).
- **`max_hold_h`:** **`12h` (`1.55 / 1.46`, `H1 1.47 / H2 1.44`, `wo2 1.43`, `18/22 M+`)**, `18h` (`1.52 / 1.43`), `24h` (`1.39 / 1.29`), `36h` (`1.37 / 1.27`). Shorter holds cut funding drag monotonically (`-46 → -40 → -34 → -28 bps`) without sacrificing reversion capture.
- **`min_ret_4h_a_pct`:** `0.08` (`1.44 / 1.36`), **`0.09` (`1.52 / 1.43`)**, `0.10` (`1.64 / 1.52`), `0.12` (`1.51 / 1.39`).
- **`tp_frac / sl_frac`:** `0.45/1.00` (`1.51 / 1.42`), **`0.50/1.00` (`1.52 / 1.43`)**, `0.55/0.85` (`1.47 / 1.38`), `0.60/1.00` (`1.54 / 1.44`).
- **`min_spread_pct / z_entry`:** `8%/2.5` (`1.45 / 1.36`), **`10%/2.8` (`1.52 / 1.43`)**, `12%/3.0` (`1.63 / 1.51`).

### Purged Walk-Forward ML Meta-Ranker Control (Phase 3D-ML)
Expanding-window monthly Walk-Forward ML (`Ridge`, `LogReg`, 5-seed `HistGBDT`, 48h embargo, 28 causal features, zero `funding_rate` dependency) achieved positive OOS rank IC (`+0.148` on `L=24h`, `+0.132` on `L=2h`), confirming real cross-sectional predictability (`PF = 1.27–1.31` no-fund, `1.17–1.20` wF on broad unfiltered pool), but was **strictly dominated in both PF and simplicity** by the single clean physical rule (`BO24 + pms <= -0.04`).

### Value of the Correlated 1-vs-1 Peer Hedge (Leg Decomposition on Identical Trades, Exact Funding)
- **1-vs-1 BTC-Beta-Matched Peer Pair (`Short A / Long β·B`):** mean **`+179.3 bps`**, std **`1118 bps`**, `SR/trade = +0.160`, `PF = 1.52`, `corr(BTC) = +0.069` (daily portfolio `BTCr = +0.013`).
- **Unhedged Leg A (`Short A` alone, 12 bps fee):** mean `+175.5 bps`, std `1185 bps`, `SR/trade = +0.148`, `PF = 1.50`, `corr(BTC) = -0.220` (fails BTC neutrality).
- **Short A / Long BTC (`24 bps`):** mean `+162.9 bps`, std `1159 bps`, `SR/trade = +0.141`, `PF = 1.47`, `corr(BTC) = -0.073`.
The correlated peer hedge B earns more than its extra `12 bps` taker cost while slashing volatility and neutralizing BTC beta.

---

## 4. Frozen Final Candidate Specification (`STATARB-BO24-PMS`) — LOCKED BEFORE LOCKBOX
Selected strictly from the center of the flat DEV plateau (prioritizing high trade count `N = 526`, minimal degrees of freedom — **only 1 microstructure filter** — zero H1→H2 decay, and zero dependency on `funding_rate` or `futures_metrics`!):

```python
RelRevConfig(
    tier="B",                       # causal 30d turnover >= $10M/day, active spot, delisted preserved
    architecture="1v1",             # pure 1-vs-1 pair (A vs B)
    formation_days=21,              # 21d causal BTC-residualized peer correlation graph
    rebalance_days=3,
    use_btc_resid_corr=True,
    hedge_mode="btc_beta",          # beta = clip(beta_BTC(A) / beta_BTC(B), 0.5, 2.0)
    min_peer_corr=0.25,
    max_btc_beta_gap=0.50,
    top_k_candidates_per_coin=3,
    exclude_btc_as_leg=True,
    lookback_h=24,                  # 24h relative spread dislocation
    vol_window_h=336,               # 14d rolling vol
    z_entry=2.8,
    min_spread_pct=0.10,            # >= 10% relative dislocation to clear 24-40 bps fees
    max_spread_pct=0.60,
    direction_mode="pump_fade",     # Short overextended A / Long BTC-beta-matched calm peer B
    calm_peer_max_z=1.5,            # partner B must be calm (|z_idio(B)| <= 1.5)
    min_ret_4h_a_pct=0.09,          # acute 4h blow-off climax (>= +9%)
    max_perp_minus_spot_a=-0.04,    # perp_imb_4h - spot_imb_4h <= -0.04 (spot FOMO vs perp exhaustion)
    tp_frac=0.50,                   # 5m MTM TP at 50% spread reversion
    sl_frac=1.00,                   # 5m MTM SL at 100% spread widening
    max_hold_h=12,                  # 12h time-stop (cuts funding exposure)
    risk_per_trade_pct=1.00,        # 1R = 1.0% equity at SL
    max_pair_gross_notional=0.40,   # <= 40% gross notional per pair
    max_concurrent_pairs=6,
    max_pairs_per_coin=1,           # strict anti-hub-coin Maximum Weight Graph Matching
    max_gross_leverage=3.0,
    cooldown_hours=12,
    fee_side_bps=6.0,               # 24 bps round-trip base taker
    delist_penalty_bps=50.0,
)
```

*(Engineering note: During Phase 3E audit, a final-hour boundary bug in `rel_reversal_pairs.py` and `simulator.py` — `for h in range(start_h, end_h)` leaving the final 11 5m bars of `eq_5m` at `1.0` — was discovered and fixed to `range(start_h, end_h + 1)`, with a regression test added in `tests/test_replay_parity.py`. Fixing it revealed the true 5m MTM Max DD of `STATARB-BO24-PMS` at `risk=1.00%` is `-5.10%` (`-5.69%` with exact funding), well below the `-15%` limit.)*
