# Spec 06 — Phase 5–6 Double Blind OOS Exam (`XS-3P-MS`), Intraday 5m Baskets, Avellaneda-Lee PCA & Definitive `NO-GO`

This specification documents the second full research cycle (`Phases 5–6`) executed under `/goal разработать рабочую стратегию`, expanding beyond `1-vs-1` pairs into **Cross-Sectional Dollar- & BTC-Beta-Neutral Stat-Arb Portfolios**, **5-minute Event-Gated Intraday Baskets**, **Active Spot-Perp Cash-and-Carry**, and **Avellaneda & Lee (2010) Multi-Factor PCA (`K=1, 3, 5`) Ornstein-Uhlenbeck `s-score`** portfolios — strictly honoring all `AGENTS.md` constraints (`24 bps` taker base, `36–40 bps` stress, `+5m` lag, exact `binance.funding_rate` audit, `5m MTM Max DD <= 15%`, `|BTCr| < 0.15`, zero look-ahead, zero survivorship bias).

- **Scripts & Artifacts:**
  - `src/statarb/xs_engine.py`, `src/statarb/xs_strategy.py`, `tests/test_xs_engine.py`
  - `scripts/phase5a_xs_factor_eda.py` → `data/results/phase5a_xs_factor_eda.json` (92 single factors)
  - `scripts/phase5b_multifactor_xs.py` → `data/results/phase5b_multifactor_xs.json` (38 runs)
  - `scripts/phase5c_plateau_check.py` → `data/results/phase5c_plateau_check.json` (23 runs)
  - `scripts/phase5d_dev_validation.py` → `data/results/phase5d_dev_validation.json`
  - `scripts/phase5e_download_hist_2022_2024.py` → `data/panels_hist/`, `data/meta/phase5e_hist_audit.json`
  - `scripts/phase5f_double_blind_oos.py` → `data/results/phase5f_double_blind_oos.json`
  - `scripts/phase6a_intraday_5m_eda.py` → `data/results/phase6a_intraday_5m_eda.json` (27 runs)
  - `scripts/phase6b_avellaneda_lee_pca.py` → `data/results/phase6b_avellaneda_lee_pca.json` (26 runs)
- **Definitive Verdict:** **ЧЕСТНЫЙ `NO-GO`** для рыночно-нейтрального стат-арбитража на 5m свечах Binance при тейкер-исполнении (`24–40 bps` + фандинг).

---

## 1. Phase 5F — Single-Shot Double Blind OOS Exam of Frozen `XS-3P-MS`

### Virgin Historical Data Integrity Audit (`2022-03 .. 2024-06`)
Downloading ClickHouse `2022-03..2024-06` (`276` crypto perp+spot symbols, `0` TradFi/stablecoins, all delisted coins preserved) revealed that ClickHouse `binance.futures_klines` had complete continuous coverage (`114–164` active Tier B coins/mo, `1.21M–1.52M` rows/mo) for **`2022-05-01 .. 2023-05-01` (12 full months: Luna crash, 3AC, FTX collapse, 2023 Q1 rally)**, whereas `2023-05..2024-06` only contained `3–4` ingested coins. Therefore **Exam #1 (`HIST`)** evaluated strictly the **12 clean intact months `2022-05-01 .. 2023-05-01`**.

### Double Blind Scorecard (`XS-3P-MS`, Frozen Config, `gross = 0.85`, ZERO parameter edits)

| Period / Scenario | Net% | Gr% | Fee% | Fnd% | T/d | Daily PF | wo2 | SR_NW | DD5m% | M+ | BTCr | Leg PF | Placebo `p` | 5m Replay Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DEV (`2024-09..2026-06`, 22m) `24bps`** | +111.3 | +117.8 | -6.4 | 0.0 | 0.16 | **1.54** | 1.43 | **+2.64** | -10.90 | **18/22** | -0.020 | 1.42 | `0.0099` | `0.0` |
| **DEV (`2024-09..2026-06`, 22m) `24bps+F`** | **+103.0** | +117.8 | -6.4 | -8.3 | 0.16 | **1.49** | 1.37 | **+2.44** | -11.11 | **18/22** | -0.019 | 1.39 | `0.0099` | `0.0` (`1192`) |
| **DEV `40bps + 5m lag + EXACT_F`** | +98.0 | +117.0 | -10.7 | -8.3 | 0.16 | 1.46 | 1.34 | +2.33 | -11.47 | 17/22 | -0.018 | 1.36 | — | — |
| **HIST (`2022-05..2023-05`, 12m, VIRGIN) `24bps`** | **-14.4** | -11.3 | -3.0 | 0.0 | 0.14 | **0.88** | 0.81 | **-0.98** | -18.96 | 7/12 | -0.035 | 0.91 | — | — |
| **HIST (`2022-05..2023-05`, 12m, VIRGIN) `24bps+F`** | **-14.1** | -11.3 | -3.0 | +0.3 | 0.14 | **0.88** | 0.80 | **-0.94** | **-19.48** | **7/12** | -0.027 | 0.91 | **`0.6733`** | `0.0` (`566`) |
| **HIST `40bps + 5m lag + F`** | -16.3 | -11.6 | -5.1 | +0.4 | 0.14 | 0.86 | 0.78 | -1.10 | -21.51 | 7/12 | -0.011 | 0.90 | — | — |
| **FWD (`2026-07..2026-12`, 5.1m) `24bps`** | +11.3 | +12.9 | -1.6 | 0.0 | 0.18 | 1.23 | 1.00 | +1.73 | -6.19 | 4/6 | -0.083 | 1.18 | — | — |
| **FWD (`2026-07..2026-12`, 5.1m) `24bps+F`** | **+5.4** | +12.9 | -1.6 | -5.9 | 0.18 | **1.09** | 0.88 | **+0.72** | -7.62 | **3/5** | -0.073 | 1.09 | **`0.2079`** | `0.0` (`293`) |
| **FWD `40bps + 5m lag + F`** | +4.3 | +12.9 | -2.7 | -5.9 | 0.18 | 1.07 | 0.86 | +0.54 | -7.97 | 3/5 | -0.072 | 1.07 | — | — |

### Pillar-Level Post-Mortem (Why `XS-3P-MS` Failed Blind `HIST` & Weakened in `FWD`)
Decomposing every individual pillar across all 3 eras exposed **severe regime non-stationarity** (and classic Daniel–Moskowitz momentum/low-vol crash in Jan 2023 when `BTC +39.9%` squeezed beaten-down shorts `GMT -75%`, `LPT -53%`, `RSR -42%` for `-12.23%` in a single month, plus May 2022 `-9.37%`):

| Single Pillar (`gross=0.85`, `24bps+F`) | DEV (`2024-09..26-06`) | HIST (`2022-05..23-05`, VIRGIN) | FWD (`2026-07..26-12`) | Verdict |
|---|---:|---:|---:|---|
| `OF_168h` (7d Perp Orderflow) | `+98.0%`, `SR +2.03` | `+13.0%`, `SR +0.68`, `DD -26%` | `-6.4%`, `SR -0.72` | Unstable across regimes |
| `OF_336h` (14d Perp Orderflow) | `+98.5%`, `SR +2.05` | **`-21.7%`, `SR -1.14`** | **`-10.5%`, `SR -1.51`** | 2024–26 regime artifact |
| `LV_14d` (Low Idio Vol) | `+94.5%`, `SR +1.70` | **`-3.6%`, `SR -0.17`, `DD -54%`** | **`-2.8%`, `SR -0.32`** | Momentum/squeeze crash risk |
| `MO_30d` (30d Resid Mom IR) | `+62.2%`, `SR +1.12` | **`-32.1%`, `SR -1.99`** | **`-13.7%`, `SR -1.76`** | 2024–26 regime artifact |
| `BC_72h` (Basis Carry) | `+41.7%`, `SR +1.00`, `DD -27.5%` | `2023-01..04 EXACT`: **`-9.1%`, `SR -1.56`** | `Jul-Sep EXACT`: `+11.8%`, `BTCr -0.23` | Fails `PF>=1.5`, `DD<=15%`, 2023 exact `-9.1%` |

- **Active Spot-Perp Cash-and-Carry Control (`32 bps` RT taker, exact `funding_rate`):** Positive funding carry on Binance yielded only `+7.93%` over 22m DEV (`+4.3%/yr`) vs `-19.07%` rotation fees and catastrophic delist-squeeze basis risk (`2023-01..04 EXACT`: `-0.78%`, `SR -1.20`).

---

## 2. Phase 6 — Final Untested Architectures Strictly on DEV (`2024-09..2026-06`)

### Phase 6A — 5-Minute Event-Gated Intraday Cross-Sectional Baskets (`27` runs)
- **Intraday Residual Reversal (`L=15m..4h`, `H=30m..6h`, high spread gates `4–22%`):** Max `PF24 = 1.20` (`N=99`), `PF40 <= 1.12`; **Tier A (`$25M+`) negative even gross (`-19..-20 bps`, `PF24 = 0.71–0.79`)**.
- **Asymmetric Spike-Short Basket:** Max `PF24 = 1.13` (`H1 0.91 / H2 1.36`), `PF40 = 1.05`.
- **BTC-Shock Lead-Lag (`|BTC_L| >= 1.0–2.5%`):** Gross `+5..+26 bps` vs `24 bps` taker fees → `PF24 <= 1.04`, `PF40 <= 0.78`, AND decays within 5 minutes (`PF+5m = 0.49–0.69`).
- **Short-Horizon Momentum (`L=1h..4h`):** Negative even gross (`-9..-100 bps`, `PF24 = 0.64–0.83`).

### Phase 6B — Avellaneda & Lee (2010) Multi-Factor PCA (`K = 1, 3, 5`) OU `s-score` (`26` runs)
- **Key Economic Finding:** Genuine gross market-neutral mean-reversion exists on 14d PCA residuals (`AL_B_PCA1_W14d`: `Gross = +73.7%`, `BTCr +0.071`; `AL_A_PCA5_W14d`: `Gross = +70.7%`, `BTCr +0.035`), **but `24 bps` taker fees (`-31.3%..-37.5%`) + exact funding (`-7.4%..-16.9%`) consume 60–85% of the gross alpha**, capping funded performance at `dPF = 1.04–1.14`, `SR = +0.28..+0.93`, `12–14/22` мес+, `DD5m = -13.4%..-24.0%`.

---

## 3. Master Exhaustion Summary Across All 6 Stat-Arb Architectures (`545+` Backtests, `39` Clean Months)

| # | Strategy Family | Variants Tested | Best DEV (`24bps` / `+EXACT_F`) | Blind OOS Verdict | Primary Failure Mechanism |
|---|---|---:|---|---|---|
| 1 | **21d Cointegration (`1v1` & `Peer-Twin`)** | 48 | `PF 1.01 / 0.96` (`+28 bps` gross) | Not advanced | ~85% OOS cointegration breakdown; `24 bps` taker eats `+15..+28 bps` gross |
| 2 | **1-vs-1 Short-Horizon Dislocations (`BO24-PMS` + WF ML)** | 260+ | `PF 1.55 / 1.46` (`18/22 M+`) | **FAIL** `FWD`: `PF 0.93 / 0.91`, `2/5 M+`, `p=0.535` | High 1v1 variance (`std 1118 bps`), DSR `0.64`, alt liquidity drop `181→109` |
| 3 | **Basis/Funding Carry & Spot-Perp Cash-and-Carry** | 20+ | `1v1 PF<=1.12`; `XS BC_72h dPF 1.16, DD -27.5%` | **FAIL** `2023 EXACT`: `-9.1%, SR -1.56` | Ex-dividend price drift cancels funding; `+4.3%/yr` spot-perp < `32 bps` fees |
| 4 | **Cross-Sectional Multi-Factor (`XS-3P-MS`, 92 factors)** | 153 | `dPF 1.54 / 1.49`, `SR +2.44`, `18/22 M+` | **FAIL** `HIST`: `-14.1%, SR -0.94`; `FWD`: `+5.4%, SR +0.72` | All 3 pillars (`OF/LV/MO`) regime-specific to 2024–26; 2022–23 crash `-12.2%` |
| 5 | **5m Event-Gated Intraday (`REV / ASYM / BTC Lead-Lag`)** | 27 | `PF24 <= 1.20` (`PF40 <= 1.12`) | Not advanced | Gross `+5..+60 bps` insufficient vs `24–40 bps` taker; lead-lag dies in `+5m` |
| 6 | **Avellaneda-Lee (2010) PCA `K=1,3,5` OU `s-score`** | 26 | `Gr +71..+74%`, funded `dPF 1.04–1.14, SR 0.28–0.93` | Not advanced | Taker fees (`-31..-38%`) + funding (`-7..-17%`) eat 60–85% of gross reversion |

**Final Engineering Conclusion:**
Under the hard charter constraints of `StatArbitraje` (`Binance 5m OHLCV + metrics`, **market-neutral `|BTCr| < 0.15`**, **taker `24–40 bps` round-trip**, **exact historical funding**), **no sustainable `PF >= 1.35–1.50` strategy exists** — the honest verdict is **DEFINITIVE `NO-GO`**. To build a genuinely profitable crypto stat-arb system, the execution boundary itself must change to **maker/post-only (`0–4 bps` round-trip) with L2 orderbook/tick simulation** (unlocking the verified `+70..+177%` gross reversion in PCA OU and 2h–4h intraday lead-lag), or the mandate must move outside market-neutral taker stat-arb.
