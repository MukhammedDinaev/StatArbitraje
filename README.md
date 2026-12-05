# StatArbitraje — Crypto Perpetuals Research & 2-Sleeve Portfolio (`PM2`)

End-to-end Spec-Driven quantitative research repository for Binance USDT-M crypto perpetuals covering **14 research phases** across **39 intact months (`1,189` trading days, `2022-05..2023-05` & `2024-09..2026-12`)**:

### Research Verdict Across 10 Strategy Classes
- **Closed as Honest `NO-GO` (8 classes):**
  1. 1-vs-1 Market-Neutral Pairs Stat-Arb (`24 bps` taker, Phases 0–4)
  2. Cross-Sectional Multi-Factor Equity & 5m Avellaneda–Lee PCA `K=5` (Phases 5–6)
  3. 5m Post-Only Maker Fast Mean-Reversion (adverse selection `-1.9..-3.0 bps/fill`, Phase 7A)
  4. Slow Pure-Perp Cross-Sectional Funding Carry (Phase 11, Family B)
  5. Short-Horizon Extreme Mean-Reversion `24h–72h` (Phase 13, Family C)
  6. Slow Cross-Sectional Short-Term Reversal `24h–72h` (Phase 13, Family D)
  7. Spot-Led Institutional Orderflow `SpotLead` (passed DEV, failed both blind OOS `HIST` and `FWD`, Phases 13–14, Family E)
  8. Volatility-Squeeze Breakout, XS Skewness & Low-Vol Momentum (Phase 13, Family F)
- **Validated & Frozen (`GO` across all 3 eras `HIST`, `DEV`, `FWD`):**
  1. **Sleeve 1 — `CTA_V2_CORE` (`L1: All3_Slow4 + DB 2.0%`, [`specs/11-cta-v2-canonical-spec.md`](specs/11-cta-v2-canonical-spec.md)):** Multi-asset slow trend-following on causal `Top-10 Tier A` (`12 bps` RT taker, `4h` cadence, `15%` causal 14d covariance vol-targeting, `Corr BTC = -0.20`).
  2. **Sleeve 2 — `CARRY_MAJORS_V1` ([`specs/13-orthogonal-sleeves-research-spec.md`](specs/13-orthogonal-sleeves-research-spec.md)):** `1.0x` unlevered delta-neutral Spot-Perp Cash-and-Carry on liquid majors (`spot_qv >= $100M` entry / `< $50M` exit, `|basis| <= 1.5%`, weekly check, `32 bps` RT standard taker, **zero USDT borrow cost**, `Corr CTA ≈ 0.00`).

---

## Final 2-Sleeve Portfolio Performance (`PM2 = 1.0x CTA_V2_CORE + 1.0x CARRY_MAJORS_V1`)

*(Portfolio Margin capital model: `$1` equity holds up to `$1` Long Spot + `$1` Short Perp as collateral, with `1.0x CTA_V2_CORE` overlay on free margin — avg CTA gross is only `0.31x`, zero USDT borrowing. Base fees: `12 bps` RT CTA + `32 bps` RT Carry + exact historical `binance.funding_rate`.)*

| Period / Mode | `CTA_L1` Alone | `CARRY_32b` (1.0x) | Corr | **`PM2 (1+1) 32b`** | `PM2 (1+1) 16b VIP` | `PM2 Stress (20b5m+40b1h)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HIST_12m`** (`2022-05..2023-05`, OOS #1) | +20.7% (`SR +1.23`, `DD -8.34%`) | +1.1% (`SR +2.34`, `DD -0.21%`) | **-0.073** | **+22.0% (`SR +1.30`, `DD -7.82%`)** | +22.7% (`SR +1.33`) | +19.8% (`SR +1.18`) |
| **`DEV_22m`** (`2024-09..2026-07`, Dev) | +51.0% (`SR +1.69`, `DD -7.74%`) | +8.7% (`SR +3.67`, `DD -0.21%`) | **-0.021** | **+64.1% (`SR +2.00`, `DD -7.60%`)** | +64.9% (`SR +2.02`) | +58.8% (`SR +1.86`) |
| **`FWD_5m`** (`2026-07..2026-12`, OOS #2) | +12.8% (`SR +1.68`, `DD -7.19%`) | +1.2% (`SR +9.48`, `DD -0.08%`) | +0.129 | **+14.2% (`SR +1.84`, `DD -6.96%`)** | +14.4% (`SR +1.86`) | +13.4% (`SR +1.68`) |
| **Pooled 39m (`1,189` d, incl. Day 0)** | +105.6% (`+24.8%` CAGR, `SR +1.53`, `DD -10.91%`, `Calm 2.27`) | +11.2% (`+3.3%` CAGR, `SR +3.29`, `DD -0.32%`) | **~0.00** | **+128.7% (`+28.9%` CAGR, `SR +1.74`, `DD -10.12%`, `Calm 2.86`)** | **+131.5% (`+29.4%` CAGR, `SR +1.76`, `DD -9.75%`, `Calm 3.01`)** | +115.5% (`+26.6%` CAGR, `SR +1.60`) |
| **Pooled OOS (`HIST+FWD`, `17.1m`)** | +36.1% (`SR +1.37`, `DD -14.64%`, `Calm 1.65`) | +2.3% (`SR +3.70`, `DD -0.21%`) | ~0.00 | **+39.3% (`SR +1.46`, `DD -13.71%`, `Calm 1.91`)** | **+40.4% (`SR +1.49`, `DD -13.35%`)** | +35.8% (`SR +1.33`) |

### Key Verification Checks & Realistic Live Expectations
- **Unit & Parity Tests:** `31/31 PASSED` (`future_scramble == 0.0` for `lag=0` and `lag=1` on both `CTA_V2_CORE` and `CARRY_MAJORS_V1`, independent 5m event-driven ledger parity, `batch == online 5m replay` at `1e-9`, exact Binance funding formula, strictly causal delisting).
- **4-Phase Rebalance Robustness (`CTA_V2_CORE`, 39m):** `SR_NW = +1.53 / +1.52 / +1.47 / +1.52` across all 4 hourly offsets.
- **100-Seed Clean In-Era Circular-Shift Placebo (`CTA_V2_CORE`):** `obs SR = +1.53` vs `med = -0.48`, `max = +0.61` → **`p = 0.0099`**.
- **Realistic Live Haircut:** After accounting for multiple testing across 14 phases and market-efficiency drift, expected live Sharpe is **`~0.85–1.10`** for `CTA_V2_CORE` alone and **`~1.15–1.35`** for the 2-sleeve **`PM2`** portfolio. Mandatory **30-day `PAPER`** prospective exam ([`specs/12-live-execution-spec.md`](specs/12-live-execution-spec.md)) is required before live capital.

---

## Repository Structure

```text
src/statarb/
  cta_v2.py              # Frozen Sleeve 1: CTA_V2_CORE (L1) & CTA_V2_PLUS
  cta_engine.py          # 5m MTM CTA simulator (additive & compounded, pending_rebal, causal delisting)
  carry_engine.py        # Frozen Sleeve 2: CARRY_MAJORS_V1 (1.0x Spot-Perp Cash-and-Carry)
  path_ab_strategies.py  # Frozen v1 (PATHB_S1) & Sleeve 2 (DualMom) baselines
  maker_engine.py        # Post-Only 5m limit-order simulator (Path A NO-GO)
  data_loader.py         # Causal 1h/5m panel loaders + lockbox seal enforcement
  microstructure.py      # Causal 1h returns, volatility, basis, OI features
  validation.py          # Newey-West Sharpe, DSR, Profit Factor, walk-forward metrics
  replay.py              # Online 5m -> 1h event-driven parity builder
scripts/
  phase0_download.py .. phase14_sleeve3_oos_exam.py  # Full chronological 14-phase research log
  export_audit_bundle.py # Exports daily CSV, 4h positions parquet, monthly CSV & 100-seed placebo
tests/                   # 31 pytest regression, causality & independent-ledger tests
specs/                   # Spec-Driven Development hub (see specs/README.md)
  README.md              # Master spec index, statuses & SDD workflow
  00..10-*.md            # Phases 0-10 research log & independent Carbon High audit
  11-cta-v2-canonical-spec.md           # FROZEN canonical spec for Sleeve 1 (CTA_V2_CORE / L1)
  12-live-execution-spec.md             # DRAFT spec for Paper / Live Execution Service (PM2)
  13-orthogonal-sleeves-research-spec.md # FROZEN canonical spec for Sleeve 2 (CARRY_MAJORS_V1) & PM2
  14-sleeve3-orthogonal-alpha-spec.md   # NO-GO spec for Sleeve 3 exhaustion
```

---

## Reproduction

[Пошаговая инструкция и готовое задание для субагента](REPRODUCE.md) · [Frozen PM2 DEV dataset](https://github.com/MukhammedDinaev/StatArbitraje/releases/tag/pm2-repro-v1) · [Published portfolio results](reference/phase12_portfolio_oos_exam.json)

From a clean checkout of release `pm2-repro-v1`, use Python 3.12. The source and release assets are publicly downloadable.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-pm2.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python scripts/fetch_pm2_dev.py
.venv/bin/python scripts/reproduce_pm2_dev.py
STATARB_DATA_DIR="$PWD/data/pm2-dev-v1" .venv/bin/python -m pytest -q
```

The released market inputs cover warmup and DEV. The runner recalculates both sleeves and matches the net monthly returns for all 22 DEV months. For HIST and FWD use the archived Phase 12 results. Their reported portfolio drawdowns are measured at daily closes.
