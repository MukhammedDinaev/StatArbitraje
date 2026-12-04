# Spec 05 — Phase 5 Cross-Sectional Multi-Factor Market-Neutral Stat-Arb (`XS-3P-MS`) Design & DEV Lock

Following the honest `NO-GO` on noisy `1-vs-1` pairs (`std = 1118 bps/trade`, high taker turnover), Phase 5 shifted to **Cross-Sectional Dollar- & BTC-Beta-Neutral Stat-Arb Portfolios** (`src/statarb/xs_engine.py`, `src/statarb/xs_strategy.py`), reducing idiosyncratic variance by `~10×` while using a turnover-minimizing hysteresis band (`enter top-K, hold up to 1.75K, min_trade_delta = 1.5%`) so unchanged positions pay `0 bps`.

All discovery and parameter verification occurred **strictly on DEV (`2024-09-01` .. `2026-07-01` UTC)**.
Both **`HIST-LOCKBOX` (`2022-05-01` .. `2024-07-01`, 26 months, not yet downloaded!)** and **`FWD-OOS` (`2026-07-01` .. `2026-12-03`, 5.1 months)** remained strictly sealed during Phase 5A–5D.

---

## 1. Phase 5A — Unbiased 92-Factor Scan on DEV (`24 bps` + Exact Historical Funding)
Scripts: `scripts/phase5a_xs_factor_eda.py`, `scripts/phase5b_multifactor_xs.py`, `scripts/phase5c_plateau_check.py`.

Out of `92` textbook crypto factors spanning Momentum, Reversal, Spot/Perp Orderflow, Whale/Retail L/S, Open Interest, Basis/Carry, Low-Vol/MAX/Skew, Liquidity, and BTC Lead-Lag, **three low-turnover, nearly orthogonal (`corr = -0.15, -0.12, +0.22`) institutional pillars** emerged cleanly across BOTH H1 & H2 and BOTH Tier B (`>= $10M/d`) & Tier A (`>= $25M/d`):

1. **Pillar 1 — Perpetual Taker Orderflow Imbalance (`OF`):** `(2*tb_qv - qv) / qv` over `7d (168h)` & `14d (336h)`.
   - Single-factor DEV (`168h / 336h`, Tier B, `gross=1.0`): **`+98.0% / +98.5%`**, `Fee -14.6% / -8.4%`, **`Exact Funding +36.2% / +38.2%`**, **`SR +2.03 / +2.05` (`H1 +2.13 / H2 +1.96`)**, `BTCr = -0.002..-0.024`.
2. **Pillar 2 — Low Idiosyncratic Volatility / Quality (`LV`):** `-log(std(resid_1h))` over `14d` & `21d` (betting against high-vol lottery altcoins).
   - Single-factor DEV (`14d`, Tier B, `gross=1.0`): **`+94.5%` (`Gross +171.1%`, `Fee -6.2%`, `Funding -70.4%`)**, **`SR +1.70` (`H1 +2.18 / H2 +1.18`)**, `17/22 M+`, `BTCr = +0.036`; Tier A `SR +1.61`.
3. **Pillar 3 — Skip-1d BTC-Residual Momentum Information Ratio (`MO`):** `resid_ret / (std * sqrt(L))` over `21d` & `30d` skipping last `24h`.
   - Single-factor DEV (`30d`, Tier B, `gross=1.0`): **`+62.2%` (`Gross +64.7%`, `Fee -9.8%`, `Funding +7.2%`)**, **`SR +1.12` (`H1 +1.01 / H2 +1.26`)**, `15/22 M+`; Tier A `SR +0.95`.

---

## 2. Frozen Strategy Specification (`XS-3P-MS`) — LOCKED BEFORE BLIND EXAMS
Defined identically in `src/statarb/xs_strategy.py` (`compute_xs_3p_ms_alpha` + `frozen_xs_3p_ms_config`):
- **Live Data Dependency:** `binance.futures_klines` ONLY for alpha/vol/beta (plus `binance.spot_klines` solely for the causal active-spot universe gate). **ZERO `funding_rate` dependency in signals; ZERO `futures_metrics` dependency.**
- **Alpha (ZERO optimized weights — pure `1/3 + 1/3 + 1/3` equal rank-z blend):**
  - `P_OF = 0.5 * rank_z(perp_imb_168h) + 0.5 * rank_z(perp_imb_336h)`
  - `P_LV = 0.5 * rank_z(low_idio_vol_14d) + 0.5 * rank_z(low_idio_vol_21d)`
  - `P_MO = 0.5 * rank_z(mom_ir_21d_sk1d) + 0.5 * rank_z(mom_ir_30d_sk1d)`
  - `Alpha = (rank_z(P_OF) + rank_z(P_LV) + rank_z(P_MO)) / 3`
- **Portfolio Construction & Risk:**
  - Universe: Causal `Tier B` (`>= $10M/d` trailing 30d turnover, active spot, delisted preserved, BTC excluded); `Tier A` (`>= $25M/d`, `K=8`) tracked as liquidity control.
  - Positions: `K = 10` Long / `K = 10` Short, hysteresis buffer `1.75×` (`hold rank = 18`), `min_trade_delta = 1.5%`, rebalanced every `24h` at `00:00 UTC` next-bar `open`.
  - Weighting & Neutrality: `inv_vol` (7d realized vol, capped `25%` per side/coin) + exact causal `21d` BTC-beta neutralization (`max_beta_ratio = 1.45`), conservative `target_gross_leverage = 0.85` (`~42.5% L / ~42.5% S`).
  - Costs: `6 bps/side` (`24 bps` full L+S round-trip), `50 bps` forced-delist penalty, audited with exact historical `binance.funding_rate`.

---

## 3. Complete DEV Validation Summary (`2024-09-01` .. `2026-07-01` UTC, `phase5d_dev_validation.py`)

| DEV Scenario (`XS-3P-MS`, `gross=0.85`) | Net% | Gr% | Fee% | Fnd% | T/d | Daily PF | wo2 | H1 | H2 | SR_NW | sH1 / sH2 | DD5m% | M+ | BTCr | Leg PF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`BASE_24bps_noFund`** | **+111.3** | +117.8 | -6.4 | 0.0 | 0.16 | **1.54** | **1.43** | **1.67** | **1.40** | **+2.64** | `+3.09 / +2.15` | **-10.90** | **18/22** | **-0.020** | 1.42 |
| **`BASE_24bps_EXACT_FUND`** | **+103.0** | +117.8 | -6.4 | -8.3 | 0.16 | **1.49** | **1.37** | **1.66** | **1.32** | **+2.44** | `+3.06 / +1.75` | **-11.11** | **18/22** | **-0.019** | 1.39 |
| `STRESS_36bps_EXACT_FUND` | +99.8 | +117.8 | -9.6 | -8.3 | 0.16 | **1.47** | 1.35 | 1.64 | 1.30 | +2.37 | `+2.99 / +1.67` | -11.26 | 18/22 | -0.019 | 1.37 |
| `STRESS_40bps_EXACT_FUND` | +98.8 | +117.8 | -10.7 | -8.3 | 0.16 | **1.47** | 1.35 | 1.63 | 1.29 | +2.34 | `+2.97 / +1.64` | -11.31 | 18/22 | -0.019 | 1.37 |
| `STRESS_lag5m_24bps_EXACT_F` | +102.3 | +117.0 | -6.4 | -8.3 | 0.16 | **1.48** | 1.37 | 1.66 | 1.31 | +2.43 | `+3.09 / +1.71` | -11.27 | 19/22 | -0.018 | 1.38 |
| `STRESS_40bps_lag5m_EXACT_F` | +98.0 | +117.0 | -10.7 | -8.3 | 0.16 | **1.46** | 1.34 | 1.63 | 1.28 | +2.33 | `+3.00 / +1.59` | -11.47 | 17/22 | -0.018 | 1.36 |
| `TIERA_24bps_EXACT_FUND` (`K=8`) | +92.5 | +112.7 | -6.7 | -13.6 | 0.17 | 1.39 | 1.22 | 1.74 | 1.04 | +2.00 | `+3.31 / +0.31` | -11.45 | 14/22 | -0.002 | 1.34 |

- **Matched-Turnover AR(1) Random-Portfolio Placebo (`100` seeds, `24 bps + EXACT FUNDING`):** median `SR = -0.45`, `max = +1.59` vs observed **`+2.44`** → **`p = 0.0099 < 0.01`**; median `dPF = 0.936`, `max = 1.294` vs **`1.489`** (`p = 0.0099`).
- **Symbol-Permutation Placebo:** `-17.7%`, `dPF = 0.90`, `SR = -0.63`; **Stale Alpha Decay:** `+14d` → `+69.9%` (`SR +1.98`), `+30d` → `+32.5%` (`SR +1.04`).
- **`future_scramble == 0`:** `max_eq_5m_diff = 0.00e+00` (**PASS**).
- **Full 22m `batch == online 5m event-driven replay`:** `1,192` legs, `max_eq_5m_diff = 0.00e+00`, exact column parity (**PASS**).
- **DSR:** `0.836` (`M=153` no-fund) / `0.755` (`M=153` exact-fund) — therefore the **26-month virgin historical blind exam (`2022-05..2024-07`) + 5-month forward OOS (`2026-07..2026-12`)** is the decisive proof of real out-of-sample edge.
