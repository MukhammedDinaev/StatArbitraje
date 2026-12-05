# StatArbitraje — Crypto Perpetuals Research & `CTA_V2_CORE` (`L1`)

End-to-end quantitative research repository for Binance USDT-M crypto perpetuals covering 10 research phases across **39 intact months (`1,186` trading days, `2022-05..2023-05` & `2024-09..2026-12`)**:
- **Phases 0–6 (Market-Neutral 1-vs-1 Pairs, XS Factors, 5m Avellaneda–Lee PCA):** honest **`NO-GO`** (taker fees and adverse selection kill fast mean-reversion).
- **Phase 7A (Post-Only Maker Stat-Arb with strict queue clearance):** honest **`NO-GO`** (`-1.9..-3.0 bps/fill` adverse selection even at `0 bps` VIP4).
- **Phases 7B–10 (Directional Multi-Asset Slow CTA):** discovered and validated **`CTA_V2_CORE` (`L1: All3_Slow4 + DB 2.0%`)**, audited independently ([10-carbon-audit-report.md](specs/10-carbon-audit-report.md)), with bit-identical causality (`future_scramble == 0.0`) and `batch == online 5m event-driven replay` parity (`1e-9`).

---

## Final Strategy Summary (`CTA_V2_CORE / L1`)

- **Single Source of Truth:** [`src/statarb/cta_v2.py`](src/statarb/cta_v2.py) + [`src/statarb/cta_engine.py`](src/statarb/cta_engine.py)
- **Universe:** Causal **Top-10 Tier A** (`rolling 30d daily quote vol >= $25M`, active Binance spot required, delisted coins preserved with `50 bps` forced-exit penalty).
- **Signal (`All3_Slow4`):** Equal `1/3 + 1/3 + 1/3` blend of `EWMAC_Slow4 (32/128..192/768)`, Carver `ContBreakout (168/336/672h)`, and `TSMOM_Slow4 (168/336/504/720h)` using `binance.futures_klines` + `binance.spot_klines` ONLY (**zero `funding_rate` and zero `futures_metrics` in live signals**).
- **Execution:** `4h` cadence at next 5m bar open, `2.0%` same-sign no-trade deadband, `15%` causal 14d covariance vol-targeting (`max_coin = 35%`, `max_gross = 1.50x`), `12 bps` RT taker fees + exact historical `binance.funding_rate` (with exact Binance basis-proxy fallback outside the funding table window).

### Performance Across All 39 Months (`1,189` Days Including Day 0, `12 bps` RT Taker + Funding)

| Period / Mode | Net% | Ann% / CAGR | dPF | SR (NW) | Max DD | Calmar | M+ | Corr BTC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HIST_12m`** (`2022-05..2023-05`, OOS #1, Comp) | +20.7% | +20.8% | 1.22 | **+1.32** | -8.69% (5m) | 2.39 | 8/12 | -0.188 |
| **`DEV_22m`** (`2024-09..2026-07`, Dev, Comp) | +51.0% | +25.3% | 1.25 | **+1.65** | -9.65% (5m) | 2.62 | 16/22 | -0.283 |
| **`FWD_5m`** (`2026-07..2026-12`, OOS #2, Comp) | +12.8% | +32.8% | 1.36 | **+1.70** | -7.57% (5m) | 4.33 | 5/6 | +0.139 |
| **Continuous `DEV+FWD` (27.1m, Comp)** | **+70.3%** | **+26.6%** | **1.27** | **+1.65** | **-9.65% (5m)** | **2.76** | **21/28** | -0.207 |
| **Pooled 39m (`L1` Add `12 bps`)** | **+76.3%** | +23.4% | **1.251** | **+1.53** | -11.61% (d) | — | 30/40 | -0.209 |
| **Pooled 39m (`L1` Comp `12 bps`)** | **+105.6%** | **+24.8%** | **1.252** | **+1.53** | -10.91% (d) | — | 29/40 | -0.200 |
| **Pooled 39m Stress (`20 bps + 5m`, Comp)** | +94.9% | +22.7% | 1.232 | **+1.41** | -11.81% (d) | — | — | -0.198 |
| **Pooled OOS `HIST+FWD` (17.1m, `521` d, Add)** | **+33.6%** | +23.5% | **1.247** | **+1.39** | -15.05% (d) | — | 14/18 | -0.131 |

### Key Verification Checks
- **Unit & Parity Tests:** `30/30 PASSED` (`future_scramble == 0.0` for `lag=0` and `lag=1`, independent 5m event-driven ledger parity, `batch == online 5m replay` at `1e-9` for additive & compounded, exact Binance funding formula, strictly causal delisting).
- **4-Phase Rebalance Robustness (39m):** `SR_NW = +1.53 / +1.52 / +1.47 / +1.52` across all 4 hourly phase offsets (`0h/1h/2h/3h`).
- **100-Seed Clean In-Era Circular-Shift Placebo:** `obs SR = +1.53` vs `med = -0.48`, `max = +0.61` → **`p = 0.0099`**.
- **Realistic Live Haircut:** After accounting for `~750` total project runs across 10 phases and market-efficiency drift, expected live Sharpe is **`0.80–1.10`** (`~0.95` point estimate); `target_vol = 11%–12%` is recommended for a strict `<= 15%` live drawdown budget.

---

## Repository Structure

```text
src/statarb/
  cta_v2.py              # Frozen CTA_V2_CORE (L1) & CTA_V2_PLUS implementation
  cta_engine.py          # 5m MTM CTA simulator (additive & compounded, exact funding, rebalance logger)
  path_ab_strategies.py  # Frozen v1 (PATHB_S1) & Sleeve 2 (DualMom) baselines
  maker_engine.py        # Post-Only 5m limit-order simulator (Path A NO-GO)
  data_loader.py         # Causal 1h/5m panel loaders + lockbox seal enforcement
  microstructure.py      # Causal 1h returns, volatility, basis, OI features
  validation.py          # Newey-West Sharpe, DSR, Profit Factor, walk-forward metrics
  replay.py              # Online 5m -> 1h event-driven parity builder
scripts/
  phase0_download.py .. phase10_cta_v2_full_oos_exam.py  # Full chronological research log
  export_audit_bundle.py # Exports daily CSV, 4h positions parquet, monthly CSV & 100-seed placebo
tests/                   # 29 pytest regression, causality & replay-parity tests
specs/                   # Spec-Driven Development hub (see specs/README.md)
  README.md              # Master spec index, statuses & SDD workflow
  00..10-*.md            # Full chronological research & Carbon High audit log
  11-cta-v2-canonical-spec.md  # FROZEN canonical spec for CTA_V2_CORE (L1)
  12-live-execution-spec.md    # DRAFT spec for Paper / Live Execution Service
```

---

## Reproduction

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Configure ClickHouse credentials in local .env (never committed)
#    CH_HOST=... CH_PORT=... CH_USER=... CH_PASSWORD=...

# 2. Download local parquet panels into data/ (gitignored)
PYTHONPATH=src .venv/bin/python scripts/phase0_download.py
PYTHONPATH=src .venv/bin/python scripts/phase5e_download_hist_2022_2024.py

# 3. Run full test suite (29 tests: causality, replay parity, accounting)
.venv/bin/pytest -v

# 4. Run full 39-month OOS exam & export audit bundle to audit_bundle/
PYTHONPATH=src:scripts .venv/bin/python scripts/export_audit_bundle.py
```
