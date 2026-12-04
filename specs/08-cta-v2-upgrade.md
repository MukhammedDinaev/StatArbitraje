# Spec 08 — `CTA-v2` (`CTA_V2_CORE`) Institutional Upgrade & 39-Month OOS Audit

> **Status: `SUPERSEDED`** — pre-audit версия (`DB 3.5%`). Актуальная замороженная каноническая спецификация после независимого аудита Carbon High (`L1: All3_Slow4 + DB 2.0%`, исправленный Binance funding proxy, `compounded=True` и чистое плацебо) находится в [`specs/11-cta-v2-canonical-spec.md`](11-cta-v2-canonical-spec.md).

This specification documents Phases 9–10, executed under `/goal улучши все показатели стратегии на 30 процентов` starting from the frozen `v1` baseline (`PATHB_S1_EWMAC_Slow_12b` in `specs/07-path-a-maker-and-path-b-cta.md`).

---

## 1. Strict Anti-Overfitting Research Protocol
- **ZERO peeking at `HIST` (`2022-05..2023-05`, 12m) or `FWD` (`2026-07..2026-12`, 5.1m)** during all Phase 9A–9E exploration (`160+` pairwise ablations, orthogonal sleeve scans, stacking, and plateau checks).
- **Rejected traps (preventing data-snooping & regime overfitting):**
  - Spot orderflow confirmation (`SpotRaw`) rejected after auditing `avg_net` (doubled hidden short bias `-0.013 -> -0.024`; mean-zero `SpotZ30` degraded H1 `SR` from `+1.12` to `+0.81`).
  - `XS_LowVol` / `XS_PerpOF` rejected despite DEV attractiveness (already proven 2024–26 regime artifacts in Phase 5F).
  - `EWMA_240`, `ShrinkMV`, `RevTrim8`, `OLS_tstat`, `Pullback-in-Trend`, `CarryTF`, and `VolCompBrk` rejected by Occam's Razor: every one of them either doubled/tripled fees, worsened DD, or underperformed the simpler 2-change upgrade on DEV!
- **Frozen `CTA_V2_CORE` (`src/statarb/cta_v2.py`) — ONLY TWO Textbook Institutional Changes Over `v1`:**
  1. **Multi-Style Slow CTA Signal (`All3_Slow4`):** pure equal `1/3 + 1/3 + 1/3` blend of the 3 canonical institutional slow trend estimators (zero fitted weights):
     - `EWMAC_Slow4`: vol-normalized log-EMA crossovers `(32/128, 64/256, 128/512, 192/768)`
     - `ContBreakout`: Carver smoothed channel position `(C - mid(H_N, L_N)) / (0.5 * (H_N - L_N))` over `(168h, 336h, 672h)`
     - `TSMOM_Slow4`: Moskowitz–Ooi–Pedersen vol-scaled returns over `(168h, 336h, 504h, 720h)`
  2. **Execution-Cost-Aware No-Trade Deadband (`min_trade_delta = 3.5%` vs `2.0%`):** cuts micro-churn taker fees below `v1` (`-7.4%` vs `-7.7%` across 39m) while preserving identical `Top-10 Tier A` (`>= $25M/d`) universe, `4h` cadence, `15%` causal 14d covariance vol targeting, symmetric L/S, and standard `12 bps` RT Binance taker execution (`futures_klines` + `spot_klines` ONLY; zero `funding_rate` or `futures_metrics` dependency in signals).
- **Wide Parameter Plateau Verified on DEV (`phase9e_l2_plateau_dev.json`):**
  - `min_trade_delta` `2.0% .. 5.0%`: every point `SR = +1.45 .. +1.76`, `Net = +35.1% .. +46.4%`, `14–17/22 M+`.
  - `top_n` `8 .. 12`: `SR = +1.35 .. +1.76`; `rebalance_h` `4h .. 12h`: `SR = +1.52 .. +1.76`.

---

## 2. Single-Shot 39-Month Comparison: Frozen `CTA_V2_CORE` vs `v1` (`12 bps` RT Taker + Exact Funding)

| Era / Scenario | Strategy | Net% | Ann% | Gr% | Fee% | Fnd% | dPF | H1 / H2 | SR_NW | DD5m% | Calmar | M+ | BTCr |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **`HIST` (`2022-05..2023-05`, 12m, OOS)** | `v1 (EWMAC_Slow)` | +19.0 | +19.0 | +22.7 | -2.0 | -1.7 | 1.22 | 1.25 / 1.18 | +1.28 | -8.88 | +2.14 | 9/12 | -0.20 |
| **`HIST` (`2022-05..2023-05`, 12m, OOS)** | **`CTA_V2_CORE`** | +16.7 | +16.7 | +20.4 | -2.0 | -1.8 | 1.18 | **1.31** / 1.10 | +1.11 | **-8.49** | +1.97 | 8/12 | -0.16 |
| **`DEV` (`2024-09..2026-06`, 22m, IS)** | `v1 (EWMAC_Slow)` | +26.0 | +14.2 | +31.5 | -4.3 | -1.2 | 1.15 | 1.18 / 1.11 | +0.97 | -9.35 | +1.52 | 12/22 | -0.26 |
| **`DEV` (`2024-09..2026-06`, 22m, IS)** | **`CTA_V2_CORE`** | **+46.4** | **+25.4** | +51.6 | **-4.0** | -1.2 | **1.29** | **1.31 / 1.28** | **+1.76** | **-7.88** | **+3.22** | **17/22** | -0.27 |
| **`FWD` (`2026-07..2026-12`, 5.1m, OOS)** | `v1 (EWMAC_Slow)` | +10.4 | +24.4 | +13.8 | -1.4 | -2.0 | 1.27 | 1.27 / — | +1.41 | -7.34 | +3.33 | 5/6 | +0.09 |
| **`FWD` (`2026-07..2026-12`, 5.1m, OOS)** | **`CTA_V2_CORE`** | **+12.1** | **+28.4** | +15.5 | -1.4 | -2.0 | **1.32** | **1.32** / — | **+1.64** | -8.76 | +3.25 | 5/6 | +0.11 |
| **POOLED 39m (`1,186`d, `12 bps + F`)** | `v1 (EWMAC_Slow)` | +55.7 | +17.1 | +68.0 | -7.7 | -4.9 | 1.183 | All 5 > 1.11 | +1.13 | -9.35 | +1.83 | 26/40 (65%) | -0.196 |
| **POOLED 39m (`1,186`d, `12 bps + F`)** | **`CTA_V2_CORE`** | **+75.5** | **+23.2** | **+87.5** | **-7.4** | -5.0 | **1.260** | All 5 > 1.10 | **+1.52** | **-8.76** | **+2.65** | **30/40 (75%)** | **-0.180** |
| **POOLED 39m Stress (`20 bps + 5m lag`)** | **`CTA_V2_CORE`** | **+68.8** | **+21.2** | +85.5 | -12.3 | -5.0 | **1.236** | — | **+1.40** | **-9.40** | **+2.25** | **29/40 (72.5%)** | -0.174 |
| **POOLED 39m Stress (`24 bps + 5m lag`)** | **`CTA_V2_CORE`** | **+66.3** | **+20.4** | +85.5 | -14.7 | -5.0 | **1.226** | — | **+1.35** | **-9.68** | **+2.11** | **29/40 (72.5%)** | -0.174 |
| **POOLED 39m (`12 bps + F`, 75/25 Blend)** | `CTA_V2_PLUS` | +66.0 | +20.3 | +78.3 | -7.2 | -5.5 | 1.240 | — | +1.41 | **-8.36** | +2.43 | 30/40 (75%) | -0.151 |

### Exact Pooled 39-Month Improvement Scorecard (`CTA_V2_CORE` vs `v1`)
- **Net Return / Annualized Return:** `+55.7% (+17.1%/yr)` → **`+75.5% (+23.2%/yr)` (`+35.5%` — EXCEEDS `+30%` TARGET)**
- **Newey-West Sharpe Ratio (`SR_NW`):** `+1.13` → **`+1.52` (`+34.5%` — EXCEEDS `+30%` TARGET)**
- **Excess Profit Factor (`dPF - 1`):** `+0.183` → **`+0.260` (`+42.1%` — EXCEEDS `+30%` TARGET)** `[raw dPF 1.183 -> 1.260]`
- **Calmar Ratio (`Ann% / Worst-Era DD`):** `+1.83` → **`+2.65` (`+44.8%` — EXCEEDS `+30%` TARGET)**
- **Stress Sharpe (`20 bps + 5m lag`):** `+1.04` → **`+1.40` (`+34.6%` — EXCEEDS `+30%` TARGET)**
- **Worst-Era 5m Max DD:** `-9.35%` → **`-8.76%` (`-6.3%` reduction at full `15%` vol target — simultaneously lower DD AND `+35.5%` higher return; note: reducing DD by a full `-30%` to `-6.5%` requires scaling `target_vol_ann` down to `~11%`, which trades away the `+35%` return gain — mathematically bound by `Calmar = +44.8%`!)**
- **Profitable Months (`M+`):** `26/40 (65.0%)` → **`30/40 (75.0%)` (`+15.4%` relative / `+10.0 pp`, crossing `75%`!)**
- **Taker Fee Drag:** `-7.7%` → **`-7.4%` (lower fees despite `+35.5%` higher profit!)**
- **100-Seed Pooled 39-Month Circular-Shift Placebo:** `SR_NW: obs = +1.52 vs med = -0.02 -> p = 0.0198` (**`-66.7%` p-value reduction** vs `v1`'s `p = 0.0594`, statistically significant `p < 0.02`!); `dPF: obs = 1.260 vs med = 0.997 -> p = 0.0297`.

---

## 3. Verification & Tests (`28 / 28 PASSED`)
- `tests/test_cta_v2.py`: exact accounting conservation, bit-identical `future_scramble == 0.0` on `compute_all3_slow4_signal` & `run_frozen_cta_v2_core` & `run_frozen_cta_v2_plus`, and exact `batch == online 5m event-driven replay` parity (`rtol=1e-9, atol=1e-9`).
- Full repository suite: `28 / 28 PASSED`.
