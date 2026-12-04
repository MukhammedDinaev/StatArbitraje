# Spec 00 — Charter, ClickHouse Data Contract & Phase 0 Audit

## 1. Objective & Scope
Build and honestly validate a **statistical arbitrage pairs trading strategy** for Binance USDT-M perpetual futures:
- **Primary architecture:** classic 1-vs-1 pairs (`A vs B`).
- **Control/Challenger architecture (Phase 2):** Synthetic Peer-Twin (`A vs K=2..3 nearest causal peers`).
- **Liquidity tiers (strictly causal 30d trailing turnover prior to `t`, active Binance spot required, TradFi/stablecoins excluded, delisted coins preserved):**
  - **Tier A:** `>= $25M/day`
  - **Tier B:** `>= $10M/day`
- **Cost & execution model:** 5-minute execution (`open(T + 5m)` after signal bar close), 5-minute mark-to-market equity & drawdown tracking, base taker friction **`24 bps` round-trip** (`6 bps/side × 4` legs for `beta=1`; scaled proportionally by `(1 + beta)` plus extra per-peer slippage `1.5 bps/side` for Peer-Twin), stress **`36–40 bps`**, `+5m` entry delay, historical funding audit (`2024-07..2026-09`) + Binance basis-proxy funding audit (`2026-10..2026-12`).

## 2. Data Split & LOCKBOX Seal (UTC)
- `WARMUP`: `2024-07-01 00:00` → `2024-09-01 00:00` (2 months)
- `DEV (Walk-Forward OOS)`: `2024-09-01 00:00` → `2026-07-01 00:00` (22 months; `H1: 2024-09..2025-07`, `H2: 2025-08..2026-06`)
- `LOCKBOX (Blind Final Exam)`: `2026-07-01 00:00` → `2026-12-03 16:00` (5 months — physically sealed in `load_panel_1h/5m` until Phase 4 freeze; opened exactly ONCE).

## 3. Core Data Tables & Alignment Contracts
- `binance.futures_klines`: deduplicated via `argMax(..., updated_at)` per `(symbol, open_time_ms)`.
- `binance.spot_klines`: mapped to perp symbol (`1000X -> X` with price `× 1000`), deduplicated via `argMax(..., quote_volume)`.
- `binance.futures_metrics`: canonical `metrics_slot.py` alignment:
  - `oi_slot_ms = create_time_ms + (0 if 2025-04-20 <= ts < 2026-06-24 else 300_000)` — verified empirically against `oi_value / oi_contracts ≈ perp_open(S)` with `< 1.0 bps` median error across all 3 eras (2024, 2025, 2026).
  - `taker_slot_ms = oi_slot_ms - 300_000`.
  - Patched corrupted `2026-10-15 11:00..15:25 UTC` OI using verified REST snapshot `~/ml_short_data/binance_corrected_20261015/oi_5m_20261015.parquet`.
- `binance.funding_rate`: `2024-07-01 .. 2026-09-30`, used strictly for funding PnL audit & basis-proxy calibration.

## 4. Go / No-Go Acceptance Criteria
- **DEV (22m, 24 bps):** `PF >= 1.50` (`wo2 >= 1.30`, `H1 >= 1.30`, `H2 >= 1.30`), `>= 75%` months+ (`>= 17/22`), `N >= 300` (`>= 0.5–1.0/d`), `5m MTM Max DD <= 15%` (target `-8%..-12%`), `|corr(daily PnL, BTC)| < 0.15`, `36–40 bps PF >= 1.25`, `+5m lag PF >= 1.35`, placebo `p < 0.01`, `future_scramble == 0`, `batch == 5m replay`.
- **LOCKBOX (5m, 1 shot):** `PF >= 1.35`, `>= 4/5` months+, `N >= 60`, `Max DD <= 15%` (target `<= 8%`), `|corr BTC| < 0.20`, `36–40 bps PF >= 1.15`.

## 5. Phase 0 Audit Results (Verified `2026-12-04`)
- **Superset:** `441` pure crypto USDT-perps with Binance spot pair (`6` `1000X -> X` mapped: `1000PEPE`, `1000SHIB`, `1000BONK`, `1000FLOKI`, `1000LUNC`, `1000XEC`; `0` TradFi/stablecoins; **`83` delisted coins preserved** against survivorship bias).
- **Grid:** `255,072` 5-minute bars (`2024-07-01 00:00` → `2026-12-03 16:00` UTC), `21,256` 1-hour bars (`DEV`: hours `[1488, 17520)` = `22` months; `LOCKBOX`: `[17520, 21256)` = `5` months).
- **Causal Active Universe Counts:**
  - `Tier A (>= $25M/d)` on DEV: median **`111`** (`min 64, max 200`); on LOCKBOX: median **`59`** (`min 50, max 92`).
  - `Tier B (>= $10M/d)` on DEV: median **`181`** (`min 107, max 270`); on LOCKBOX: median **`109`** (`min 86, max 142`).
- **Metrics Coverage on Active DEV Tier B:** `oi_contracts = 99.89%`, `ls_top_pos = 99.89%`, `ls_global_cnt = 99.89%`, `ls_taker = 99.89%`.
- **OI Alignment & Patch Verification:**
  - `oi_value / oi_contracts` vs `perp_open(S)` median error `< 1.0 bps` across all 3 eras (2024, 2025, 2026).
  - `2026-10-15` OI patch parity check outside corrupt window (`02:00..09:55 UTC`, `n = 480`): **median `rel_err = 0.000000`**; corrupt window `11:00..15:25 UTC` patched.
- **Historical Funding Downloaded:** `1,387,539` settlement rows (`2024-07-01 .. 2026-09-30`) in `data/raw_monthly/funding_rate.parquet`.
