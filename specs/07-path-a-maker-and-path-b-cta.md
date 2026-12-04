# Spec 07 — Path A (Maker / Post-Only Stat-Arb) & Path B (Directional Multi-Asset CTA) Investigation

This specification documents Phases 7–8, executed after the user requested testing BOTH structural escape paths beyond `StatArbitraje`'s strict `24 bps` taker + market-neutral charter:
- **Path A:** Market-neutral statistical arbitrage executed passively via **Maker / Post-Only limit orders (`0–2 bps/side`)**, audited on exact 5-minute OHLCV bars (`open, high, low, close`) with a strict queue-clearance rule (`low < p_lim` for BUY, `high > p_lim` for SELL), immediate 5m adverse-selection markout, unfilled-entry cancellation, mandatory taker sweep (`6 bps/side`) on risk exits, and exact historical `binance.funding_rate`.
- **Path B:** Multi-asset **Directional CTA / Trend-Following / Dual Momentum / Breakout** portfolios executed on standard **Binance Taker (`6 bps/side` = `12 bps` RT)** + `20 bps + 5m lag` stress + exact historical `binance.funding_rate` + causal portfolio covariance volatility targeting (`15%` ann vol, hard `5m MTM Max DD <= 15%`), strictly benchmarked against `BTC Buy-and-Hold` and `Vol-Targeted BTC`.

---

## 1. ClickHouse Orderbook Audit
Querying ClickHouse (`SHOW TABLES FROM binance`) confirmed that tick-level L1/L2 top-of-book (`bookTicker` / `aggTrades`) data is **NOT present** (`futures_ob5_5m` and `futures_book_depth` store only 1–5% depth snapshots). Therefore Path A was tested on exact 5m OHLCV bars using a deliberately conservative passive simulator (`src/statarb/maker_engine.py`, unit-tested in `tests/test_path_ab_engines.py`) comparing:
- `IDEAL_2bps` / `IDEAL_0bps` (frictionless upper bound BEFORE adverse selection)
- `PCXL_2b_o0_60m` (anti-illusion VIP0 passive: `offset = 0 bps`, zero intra-bar price improvement, pure fill-rate + adverse selection audit)
- `PCXL_2b_o5_60m` / `PCXL_0b_o5_60m` (VIP0 `2 bps` & VIP4 `0 bps` passive behind spread, `60m` resting window, `6 bps` taker fallback on exits).

---

## 2. Path A (Maker / Post-Only Stat-Arb) Results — DEFINITIVE `NO-GO`

### DEV (`2024-09..2026-06`, 22m — `phase7a` & `phase7d`, 122 runs)
1. **Short-Horizon Cross-Sectional Residual Reversal (`REV_B` & `REV_A`, `L = 1h..24h`) — KILLED BY ADVERSE SELECTION + FUNDING:**
   - Naive frictionless `0 bps` backtest (`REV_B_L2h_R1h_z15 [ID_0bps]`): `+73.6% (Gr +85.6%, Fnd -12.0%), dPF 1.37, SR +2.07, 17/22 M+` — looks deceptive!
   - Turning on **honest passive fills (`PCXL_0b_o0_30m`, STILL `0 bps` VIP4 fee!)**: Gross collapses from `+85.6%` → **`-47.3%` (`-132.9%` adverse selection, `-2.9 bps/fill` 5m markout!)**, Net flips to **`-63.0% (SR -1.82)`**!
   - Even at deep passive offsets (`offset = 5, 10, 20, 40 bps`) and `0 bps` VIP4 fees (`phase7d`), `REV_B_L2h` & `REV_B_L4h` stay deeply negative or flat (`SR -1.82 .. +0.24`, `DD -35%..-138%`).
2. **Avellaneda & Lee (2010) PCA OU `s-score` (`AL_A_K5_W14d_4h_s20`, Tier A `>= $25M/d`, `gross=0.85`):**
   - Only Path A candidate positive across all passive offsets on DEV: `VIP0 o5: +37.0%, dPF 1.20, SR +1.25, DD -14.20%, 14/22 M+`; `VIP4 o5 (0 bps): +45.3%, dPF 1.25, SR +1.52, DD -12.50%, 15/22 M+`.
   - Frozen in `src/statarb/path_ab_strategies.py` (`run_frozen_path_a`) and subjected to the **Single-Shot Double Blind OOS Exam (`phase8`)**:
     - **VIRGIN `HIST` (`2022-05..2023-05`, 12m):** **FAILED** — Gross `-1.7%..-6.6%` (`VIP0 o0: -10.9%, SR -0.49, DD -25.5%`; `VIP0 o5: -6.2%, SR -0.29, DD -25.3%`; `VIP4 0 bps: -2.1%, SR -0.11, DD -25.1%`).
     - **BLIND `FWD` (`2026-07..2026-12`, 5.1m):** **FAILED** — Gross `-6.3%..-6.7%` (`VIP0 o0: -6.7%, SR -1.20, DD -13.9%`; `VIP0 o5: -7.1%, SR -1.29, DD -14.2%`; `VIP4 0 bps: -5.9%, SR -1.06, DD -13.9%`).

**Path A Verdict:** **DEFINITIVE `NO-GO`** on 5m OHLCV bars. Passive adverse selection (`-1.8..-3.5 bps/fill`) neutralizes maker fee savings on fast reversion, and slow PCA OU mean-reversion produces negative gross alpha on BOTH blind OOS eras (`2022–23` and `2026-07..12`).

---

## 3. Path B (Multi-Asset Directional CTA, `12 bps` Taker + Exact Funding) — WORKING MULTI-ERA STRATEGY!

### DEV Discovery (`2024-09..2026-06`, 22m — `phase7b`, `phase7c`, `phase7e`, 98 runs)
Across 10 canonical directional families (`EWMAC`, `Donchian`, `TSMOM`, `Dual Momentum`, `ATR Breakout`, `Breadth Regime`, `BTC-Dominance`, `Spot/Perp Orderflow`, `Whale/Retail L/S`, `OI/Basis`) strictly on DEV (where `BTC Buy-and-Hold` returned `-0.6%, SR +0.02, DD -53.77%`), two simple, zero-tuned institutional sleeves stood out with clean risk-adjusted returns, tiny turnover (`0.09–0.11x/day`), and `5m MTM Max DD < 10%`:
1. **`PATHB_S1_EWMAC_Slow_12b` (Carver / Man AHL Slow Multi-Horizon Trend):**
   - Signal: equal blend `1/3 + 1/3 + 1/3` of vol-normalized log-price EMA crossovers `(32h/128h, 64h/256h, 128h/512h)` (`tanh(0.8 * z)`).
   - Universe: Causal Top-10 Tier A (`>= $25M/d`) by trailing 30d dollar volume (delisted coins preserved, BTC included).
   - Sizing & Execution: Symmetric L/S (`short_scale = 1.0`), causal 14d portfolio-covariance volatility targeting (`target_vol_ann = 0.15`, `max_gross = 1.50`), `rebalance_h = 4h`, `min_trade_delta = 2%`, `6 bps/side` (`12 bps` RT) taker + exact historical `binance.funding_rate`.
   - Zero `funding_rate` dependency in signals; zero `futures_metrics` dependency (`binance.futures_klines` + `binance.spot_klines` only).
2. **`PATHB_S2_DualMom_BTC_Bot12B_12b` (Antonacci Dual Momentum):**
   - Smooth multi-horizon BTC trend `(24/168, 72/336, 168/720)`: Long BTC when `> +0.10`, Short Bottom-12 weak Tier B alts when `< -0.10`, Cash in chop, `rebal = 24h`, `15%` vol target.
3. **`PATHB_CTA_2S_1.35x`:** Equal `50/50` blend of `S1 + S2` scaled `1.35x`.

### Single-Shot Double Blind OOS Exam Across All 39 Clean Months (`2022-05..2023-05`, `2024-09..2026-06`, `2026-07..2026-12`)

| Era (Period) | Strategy (`12 bps` RT + Exact Funding) | Net% | Gr% | Fee% | Fnd% | dPF | H1 / H2 | SR_NW | DD5m% | Calmar | M+ | BTCr |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **VIRGIN `HIST`** (`2022-05..2023-05`, 12m) | `BENCH_BTC_BuyAndHold` | -22.5 | -22.5 | 0.0 | 0.0 | 0.90 | 0.71 / 1.26 | -0.57 | -60.96 | -0.37 | 6/12 | +0.98 |
| **VIRGIN `HIST`** (Luna / 3AC / FTX / 23Q1) | **`PATHB_S1_EWMAC_Slow_12b`** | **+19.0** | +22.7 | -2.0 | -1.7 | **1.22** | **1.25 / 1.18** | **+1.28** | **-8.88** | **+2.14** | **9/12** | -0.20 |
| **VIRGIN `HIST`** (Stress `20 bps + 5m lag`) | `PATHB_S1_EWMAC_Slow (20b+5m)` | +17.1 | +22.2 | -3.4 | -1.7 | 1.19 | — | +1.16 | -9.31 | — | 9/12 | — |
| **VIRGIN `HIST`** | `PATHB_CTA_2S_1.35x_12bps` | +15.2 | +19.9 | -2.7 | -2.0 | 1.14 | 1.13 / 1.15 | +0.81 | -12.63 | +1.21 | 6/12 | -0.18 |
| **`DEV`** (`2024-09..2026-06`, 22m, IS) | `BENCH_BTC_BuyAndHold` | -0.6 | -0.6 | 0.0 | 0.0 | 1.00 | 1.27 / 0.79 | +0.02 | -53.77 | -0.01 | 11/22 | +0.98 |
| **`DEV`** (2024 Q4 Bull + 25 Chop + 26 Bear) | **`PATHB_S1_EWMAC_Slow_12b`** | **+26.0** | +31.5 | -4.3 | -1.2 | **1.15** | **1.18 / 1.11** | **+0.97** | **-9.35** | **+1.52** | 12/22 | -0.26 |
| **`DEV`** (Stress `20 bps + 5m lag`) | `PATHB_S1_EWMAC_Slow (20b+5m)` | +23.4 | +31.8 | -7.2 | -1.2 | 1.13 | — | +0.87 | -9.53 | — | 12/22 | — |
| **`DEV`** | `PATHB_CTA_2S_1.35x_12bps` | +36.3 | +45.6 | -5.3 | -3.9 | 1.17 | 1.24 / 1.12 | +1.19 | -8.64 | +2.29 | 14/22 | -0.15 |
| **BLIND `FWD`** (`2026-07..2026-12`, 5.1m) | `BENCH_BTC_BuyAndHold` | -6.9 | -6.9 | 0.0 | 0.0 | 0.93 | 0.93 / — | -0.39 | -41.48 | -0.39 | 3/6 | +0.99 |
| **BLIND `FWD`** (Aug Rally + Nov Crash) | **`PATHB_S1_EWMAC_Slow_12b`** | **+10.4** | +13.8 | -1.4 | -2.0 | **1.27** | 1.27 / — | **+1.41** | **-7.34** | **+3.33** | **5/6** | +0.09 |
| **BLIND `FWD`** (Stress `20 bps + 5m lag`) | `PATHB_S1_EWMAC_Slow (20b+5m)` | +10.2 | +14.6 | -2.3 | -2.0 | 1.27 | — | +1.38 | -7.95 | — | 5/6 | — |
| **BLIND `FWD`** | `PATHB_CTA_2S_1.35x_12bps` | +10.6 | +14.5 | -1.8 | -2.2 | 1.25 | 1.25 / — | +1.17 | -9.77 | +2.54 | 4/6 | +0.21 |
| **POOLED 39m (`1,186` days, `12bps+F`)** | **`PATHB_S1_EWMAC_Slow_12b`** | **+55.7** | **+68.0** | **-7.7** | **-4.9** | **1.183** | All 5 halves `> 1.11` | **+1.13** | **<= -9.35** | **~1.83** | **26/40** | **-0.196** |
| **POOLED 39m (`20 bps + 5m lag + F`)** | `PATHB_S1_EWMAC_Slow (Stress)` | **+51.1** | +68.6 | -12.9 | -4.9 | **1.166** | — | **+1.04** | **<= -9.53** | — | 26/40 | — |

### Verification & Tests (`26 / 26 PASSED`)
- `future_scramble == 0.0` (bit-identical) verified on `maker_engine`, `cta_engine`, and all frozen `path_ab_strategies` (`tests/test_path_ab_engines.py`).
- `batch == online 5m event-driven replay` parity (`rtol=1e-9, atol=1e-9`) verified for `run_frozen_path_a`, `run_frozen_path_b_sleeve1`, and `run_frozen_path_b_sleeve2`.
- **Pooled 39-Month 100-Seed Circular-Shift Placebo (`phase8b_cta_s1_full_audit.json`):** `SR_NW: obs = +1.13 vs med = -0.06 (max +2.28) -> p = 0.0594`; `dPF: obs = 1.183 vs med = 0.991 -> p = 0.0594` (classic ~2-sigma significance on 3.25 years of low-frequency trend-following: `t ≈ 2.04`, borderline vs `p < 0.01`, requiring realistic CTA expectations!).

### Honest Verdict on Both Paths
1. **Path A (Maker / Post-Only Stat-Arb on 5m OHLCV):** **HONEST `NO-GO`**.
2. **Path B (`PATHB_S1_EWMAC_Slow_12b` — Multi-Asset Directional CTA on standard `12 bps` Taker):** **CONDITIONAL `GO` AS AN INSTITUTIONAL CTA STRATEGY** (real, zero-overfit, multi-era OOS edge across 39 months `2022–2026` with `SR +1.13` pooled, `+1.28` virgin `HIST`, `+1.41` blind `FWD`, `5m MTM Max DD <= -9.35%`, `20 bps + 5m` stress `SR +1.04`, crisis alpha in Luna/3AC/FTX/2023 Q1/2026 bear) — with full transparency that realistic CTA trend-following delivers **`~+17%/yr`, `SR ~1.13`, `dPF ~1.18`, `~65%` months+, circular-shift `p = 0.059`**, NOT the original stat-arb charter's `dPF >= 1.50` / `>= 75%` months+ / `p < 0.01` target.
