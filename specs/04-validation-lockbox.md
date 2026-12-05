# Spec 04 — Phase 4 Validation Battery, Single-Shot Blind LOCKBOX Exam & Final Verdict (`NO-GO`)

- **Frozen Candidate:** `STATARB-BO24-PMS` (exact `RelRevConfig` locked in `specs/03-microstructure-exits.md` **before** opening LOCKBOX; zero parameters altered after viewing LOCKBOX).
- **Scripts & Saved Artifacts:**
  - `scripts/phase4_dev_validation.py` → `data/results/phase4_dev_validation.json`
  - `scripts/phase4_lockbox_exam.py` → `data/results/phase4_lockbox_exam.json`, `data/results/lockbox_trades_funded.parquet`
- **Final Verdict:** **ЧЕСТНЫЙ `NO-GO`**. Кандидат прошёл все гейты на 22-месячном DEV (включая точный фандинг, 36/40 bps, +5m лаг, плацебо `p < 0.01`, `future_scramble == 0`, `batch == 5m replay`), но **провалил слепой 5-месячный LOCKBOX (`PF = 0.93` без фандинга / `0.91` с фандингом, `2/5` активных мес+, Lockbox Random-Pair `p = 0.535`)**.

---

## 1. Phase 4A — Complete DEV Validation Summary (`2024-09-01` .. `2026-07-01` UTC, 22 мес.)

| Scenario (DEV 22m, `risk=1.0%`) | N | tr/d | WR% | PF | wo2 | H1 | H2 | Net% | DD5m% | M+ | BTCr | SR_NW | Gr / C / F / Nt (bps) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`BASE_24bps_noFund`** | 526 | 0.79 | 70.2 | **1.55** | **1.53** | **1.53** | **1.58** | +42.6 | **-5.10** | **18/22** | **+0.013** | 3.07 | `+226 / 23 / 0 / +203` |
| **`BASE_24bps_EXACT_FUND`** | 526 | 0.79 | 69.2 | **1.46** | **1.43** | **1.47** | **1.44** | +36.9 | **-5.69** | **18/22** | **+0.013** | 2.65 | `+226 / 23 / -28 / +175` |
| `BASE_24bps_PROXY_FUND` | 526 | 0.79 | 68.8 | 1.49 | 1.46 | 1.50 | 1.47 | +38.5 | -5.31 | 18/22 | +0.012 | 2.77 | `+226 / 23 / -19 / +184` |
| `STRESS_36bps_noFund` | 526 | 0.79 | 70.0 | **1.50** | 1.48 | 1.48 | 1.54 | +39.4 | -5.34 | 18/22 | +0.010 | 2.86 | `+226 / 35 / 0 / +191` |
| `STRESS_36bps_EXACT_FUND` | 526 | 0.79 | 69.2 | **1.42** | 1.38 | 1.43 | 1.40 | +33.6 | -5.94 | 17/22 | +0.011 | 2.44 | `+226 / 35 / -28 / +163` |
| `STRESS_40bps_noFund` | 526 | 0.79 | 70.0 | **1.49** | 1.47 | 1.47 | 1.52 | +38.4 | -5.42 | 18/22 | +0.010 | 2.79 | `+226 / 39 / 0 / +188` |
| `STRESS_40bps_EXACT_FUND` | 526 | 0.79 | 68.8 | **1.40** | 1.37 | 1.41 | 1.38 | +32.6 | -6.03 | 17/22 | +0.010 | 2.36 | `+226 / 39 / -28 / +159` |
| `STRESS_lag5m_24bps_noFund` | 524 | 0.78 | 68.7 | **1.44** | 1.36 | 1.43 | 1.47 | +34.6 | -5.38 | 19/22 | +0.014 | 2.58 | `+204 / 23 / 0 / +181` |
| `STRESS_lag5m_24bps_EXACT_F` | 524 | 0.78 | 67.6 | **1.35** | 1.28 | 1.37 | 1.33 | +28.8 | -6.00 | 18/22 | +0.014 | 2.13 | `+204 / 23 / -29 / +152` |
| `STRESS_36bps_lag5m_EXACT_F` | 524 | 0.78 | 66.8 | 1.31 | 1.24 | 1.33 | 1.29 | +25.6 | -6.26 | 17/22 | +0.012 | 1.91 | `+204 / 35 / -29 / +140` |
| `CONTROL_PeerTwinK3_24bps` | 298 | 0.45 | 70.1 | 1.58 | 1.44 | 1.45 | 1.80 | +24.8 | -4.75 | 15/22 | +0.026 | 2.27 | `+228 / 35 / 0 / +192` |
| `CONTROL_PeerTwinK3_EXACT_F` | 298 | 0.45 | 68.8 | 1.46 | 1.31 | 1.37 | 1.59 | +20.4 | -4.77 | 14/22 | +0.027 | 1.88 | `+228 / 35 / -37 / +155` |

### DEV Falsification, Integrity & Multiple-Testing Checks
- **Equal-N Random-Pair Placebo (`100` seeds, 24 bps):** median `PF = 0.861`, `p95 = 1.026`, `max = 1.186` vs observed `1.552` (`1.460` funded) → **`0/100` beat strategy (`p = 0.0099 < 0.01`)**.
- **Signal-Timing Shift Placebo (exact same 526 pairs, entry shifted):** `+24h PF = 0.766` (`Net -15.0%`), `-24h PF = 0.084` (`Net -96.1%`), `+72h PF = 0.812` (`Net -9.8%`).
- **Partner-B Hedge Quality Ablation (`20` seeds, fixed Leg A):** Matched BTC-beta Peer B `PF = 1.552, SR/tr = 0.173` vs Random Active Tier-B Partner median `PF = 1.351` (`p90 = 1.425`), median `SR/tr = 0.118`.
- **Concentration:** `246` unique `leg_a` coins, `499` unique pairs out of `526` trades, `0` delist exits; `PF without top-3 coins = 1.400`, `PF without top-5 trades = 1.404` (funded).
- **Deflated Sharpe Ratio (`M = 339` total Phase 2+3 tests):** `DSR = 0.8043` (no-fund), **`DSR = 0.6400`** (exact funding) — **early warning signal of multiple-testing inflation below 0.95**.
- **`future_scramble == 0`:** `n_pre = 320`, `max_eq_5m_diff = 0.0`, `trades_bit_identical = True` (**PASS**).
- **Full-DEV `batch == 5m event-driven replay`:** `526/526` trades, `max_eq_5m_diff = 0.00e+00`, exact column-by-column parity; note: raw-5m independent ledger audit had `max_cost_bps_err = 0.005 bps`, `max_gross_bps_err = 0.24 bps` (due to 4-decimal rounding of logged `beta`, which exceeded the strict JSON tolerance flag `pass=false` in `phase4_dev_validation.json`), `max_concurrent_pairs_per_coin = 1`.

---

## 2. Phase 4B — Single-Shot Blind LOCKBOX Exam (`2026-07-01` .. `2026-12-03 16:00` UTC, 5 мес.)

| LOCKBOX Scenario (5.1m) | N | tr/d | WR% | PF | wo2 | Net% | DD5m% | M+ | BTCr | SR_NW | Gr / C / F / Nt (bps) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`LB_BASE_24bps_noFund`** | 66 | 0.42 | 59.1 | **0.93** | 0.74 | **-0.9** | -4.09 | **2/5** | -0.084 | -0.55 | `+82 / 23 / 0 / +59` |
| **`LB_BASE_24bps_FUNDED`** | 66 | 0.42 | 59.1 | **0.91** | 0.74 | **-1.2** | -4.14 | **2/5** | -0.082 | -0.68 | `+82 / 23 / -14 / +45` |
| `LB_STRESS_36bps_noFund` | 66 | 0.42 | 59.1 | 0.90 | 0.72 | -1.3 | -4.16 | 2/5 | -0.086 | -0.71 | `+82 / 34 / 0 / +47` |
| `LB_STRESS_36bps_FUNDED` | 66 | 0.42 | 59.1 | 0.88 | 0.71 | -1.6 | -4.21 | 2/5 | -0.084 | -0.83 | `+82 / 34 / -14 / +34` |
| `LB_STRESS_40bps_noFund` | 66 | 0.42 | 59.1 | 0.89 | 0.72 | -1.4 | -4.18 | 2/5 | -0.087 | -0.76 | `+82 / 38 / 0 / +43` |
| `LB_STRESS_40bps_FUNDED` | 66 | 0.42 | 59.1 | 0.87 | 0.71 | -1.7 | -4.23 | 2/5 | -0.084 | -0.88 | `+82 / 38 / -14 / +30` |
| `LB_STRESS_lag5m_24bps_noFund` | 66 | 0.42 | 62.1 | 1.03 | 0.84 | +0.4 | -3.57 | 3/5 | -0.083 | -0.03 | `+114 / 23 / 0 / +91` |
| `LB_STRESS_lag5m_24bps_FUNDED` | 66 | 0.42 | 62.1 | 1.01 | 0.86 | +0.1 | -3.62 | 3/5 | -0.080 | -0.15 | `+114 / 23 / -12 / +78` |
| `LB_CONTROL_PeerTwinK3_24bps` | 43 | 0.28 | 60.5 | 0.88 | 0.61 | -1.0 | -4.50 | 3/5 | +0.016 | -0.63 | `+13 / 34 / 0 / -21` |
| `LB_CONTROL_PeerTwinK3_FUNDED` | 43 | 0.28 | 60.5 | 0.86 | 0.60 | -1.1 | -4.50 | 3/5 | +0.017 | -0.69 | `+13 / 34 / -8 / -29` |

*(Note: `2026-12` covers only 3 days `Dec 1–3` with 0 trades; active monthly win rate is `2/5` months: `Aug +0.70%`, `Nov +0.96%` vs `Jul -0.38%`, `Sep -2.16%`, `Oct -0.29%`.)*

- **Funding Sub-Periods on Lockbox:**
  - `Jul–Sep 2026` (exact `binance.funding_rate`): `N=42, WR=57.1%, PF=0.81, Net=-1.84%, Gr=+4, F=-1, Nt=-20 bps`.
  - `Oct–Dec 2026` (calibrated basis proxy): `N=24, WR=62.5%, PF=1.20, Net=+0.66%, Gr=+218, F=-36, Nt=+158 bps`.
- **LOCKBOX Equal-N Random-Pair Placebo (`100` seeds):** median `PF = 0.970`, `p95 = 1.836` vs observed `0.931` (`p = 0.535`) / `0.909` (`p = 0.564`).
- **LOCKBOX `batch == 5m replay` Parity:** `66/66` trades, `max_eq_5m_diff = 0.00e+00`, `col_parity = True`, `max_coin_conc = 1` (**PASS**).

### LOCKBOX Monthly Breakdown (`LB_BASE_24bps_FUNDED`)
| Month | N | tr/d | WR% | PF | Net% | DD5m% | BTC% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `2026-07` | 4 | 0.13 | 50.0 | 0.69 | -0.38 | -1.31 | +7.1 |
| `2026-08` | 12 | 0.39 | 66.7 | 1.46 | +0.70 | -1.81 | +24.8 |
| `2026-09` | 26 | 0.87 | 53.8 | 0.68 | -2.16 | -3.22 | +6.3 |
| `2026-10` | 16 | 0.52 | 56.2 | 0.89 | -0.29 | -1.72 | -7.2 |
| `2026-11` | 8 | 0.27 | 75.0 | 2.51 | +0.96 | -0.91 | -23.1 |
| `2026-12` (3d) | 0 | 0.00 | 0.0 | 0.00 | +0.00 | +0.00 | -8.0 |

---

## 3. Go / No-Go Scorecard & Root-Cause Post-Mortem

| Gate | Requirement | DEV Observed (`24bps / wF`) | LOCKBOX Observed (`24bps / wF`) | Status |
|---|---|---|---|---|
| **Profit Factor** | DEV `>= 1.50` (`wF >= 1.40`); LB `>= 1.35` | `1.55 / 1.46` (PASS) | **`0.93 / 0.91`** | **FAIL (LB)** |
| **Stability (`wo2`, `H1/H2`)** | DEV `wo2, H1, H2 >= 1.30` | `1.53 / 1.53 / 1.58` (`wF 1.43 / 1.47 / 1.44`) | `wo2 = 0.74` | **FAIL (LB)** |
| **Monthly Consistency** | DEV `>= 17/22`; LB `>= 4/5` | `18/22` (PASS) | **`2/5`** | **FAIL (LB)** |
| **Trade Count** | DEV `>= 300`; LB `>= 60` | `526` (`0.79/d`) (PASS) | `66` (`0.42/d`) | PASS |
| **5m MTM Max DD** | `<= 15%` (target LB `<= 8%`) | `-5.10% / -5.69%` (PASS) | `-4.09% / -4.14%` | PASS |
| **BTC Neutrality** | DEV `< 0.15`; LB `< 0.20` | `+0.013` (PASS) | `-0.084 / -0.082` | PASS |
| **Fee Stress (`36–40 bps`)** | DEV `>= 1.25`; LB `>= 1.15` | `1.50–1.49` (`wF 1.42–1.40`) | **`0.90–0.89`** (`wF 0.88–0.87`) | **FAIL (LB)** |
| **Delay Stress (`+5m`)** | DEV `>= 1.35` | `1.44` (`wF 1.35`) (PASS) | `1.03` (`wF 1.01`) | PASS (DEV) |
| **Placebo & Integrity** | `p < 0.01`, `scramble=0`, `replay=0` | `p=0.0099`, `0.0`, `0.0` (PASS) | `p=0.535`, `replay=0.0` | **FAIL (LB)** |

### Why Edge Failed to Hold in Blind Lockbox (Strictly Diagnostic, Zero Re-Tuning)
1. **Multiple-Testing Selection Bias (`DSR = 0.64`):** Across `339` Phase 2–3 backtests, discovering a single microstructure cut (`pms <= -0.04`) that raised DEV PF from `1.27/1.15` to `1.55/1.46` carried material selection bias already flagged by `DSR = 0.640` (< `0.95`).
2. **Altcoin Liquidity Contraction & Regime Shift:** Active Tier B breadth contracted `40%` (`181 → 109` coins), cutting frequency from `0.79/d` to `0.42/d` and shifting triggered signals from retail mid-cap parabolic pumps to moderate `10–18%` large-cap trend breakouts (`BCH`, `ARB`, `HYPE`, `QNT`, `DASH`: `N=27, WR=44%, Net=-206 bps, -4.35% eq`), while `>18%` blow-offs (`N=39`) still delivered `WR=69.2%, Net=+219 bps, +3.17% eq`.
3. **Inverse-Spread Sizing Amplification:** Equal-notional Lockbox average return remained slightly positive (`+44.9 bps` funded, equal-notional `PF = 1.112`), but inverse-spread sizing (`1% / sl_dist`) allocated `2.5–3×` larger notional to the failing `10–18%` spreads than to `>18%` blow-offs, pulling risk-sized PF down to `0.909` (still well below `1.35` even on equal notional!).
4. **Structural Conclusion for Binance 5m Taker Pairs Trading:** Across **all 4 architectures** (`21d cointegration`, `basis/funding carry`, `1–3h ultra-fast`, and `24h acute blow-off + microstructure`) and both `1-vs-1` and `Peer-Twin K=3`, **taker `24–40 bps` round-trip fees + Binance funding settlements + regime non-stationarity** consume any sustainable `PF >= 1.35–1.50` edge on 5m OHLCV + metrics alone. Viable crypto stat-arb requires **maker/post-only execution (`0–4 bps` round-trip)** and/or **sub-second L2 orderbook microstructure**.
