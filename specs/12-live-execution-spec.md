# Spec 12 — Paper & Live Execution Service для 2-рукавного портфеля `PM2` (`CTA_V2_CORE + CARRY_MAJORS_V1`)

- **Status:** `DRAFT` (следующий этап после внешнего квант-аудита `audit_bundle/`)
- **Depends On:** [11-cta-v2-canonical-spec.md](11-cta-v2-canonical-spec.md) (`FROZEN`), [13-orthogonal-sleeves-research-spec.md](13-orthogonal-sleeves-research-spec.md) (`FROZEN`)
- **Target Exchange:** Binance Unified / Portfolio Margin (Spot + USDT-M Perpetual Futures, `One-Way Mode`, **ZERO USDT borrowing**)
- **Planned Code Location:** `src/statarb/live/` + `tests/test_live_execution.py`

---

## 1. Цель и Scope

Построить минималистичный, детерминированный, отказоустойчивый сервис исполнения 2-рукавного портфеля **`PM2`** (`1.0x CTA_V2_CORE` + `1.0x CARRY_MAJORS_V1`), который:
1. Использует **ровно те же чистые функции** `compute_all3_slow4_signal` (`src/statarb/cta_v2.py`) и `compute_causal_implied_carry_ann` (`src/statarb/carry_engine.py`) — ноль дублирования математики.
2. Работает по двум независимым расписаниям на общем счёте Portfolio Margin:
   - **Sleeve 1 (`CTA_V2_CORE / L1`):** каждые `4h` (`01/05/09/13/17/21 UTC`), `target_vol_ann = 0.12`, `max_coin_weight = 0.30`, `max_gross_leverage = 1.25`.
   - **Sleeve 2 (`CARRY_MAJORS_V1`):** раз в неделю (`168h`), `1.0x` unlevered (`max_gross = 1.00`, `max_coin_weight = 0.20`, `spot_qv >= $100M` вход / `< $50M` выход, `|basis| <= 1.5%`, только входы/выходы без дрифт-ребаланса).
3. Сначала работает в режиме **`PAPER`** (30 дней) с записью виртуальных ордеров по реальному стакану/открытию свечи и ежедневной сверкой с offline replay.
4. После прохождения критериев приёмки переключается в **`LIVE`** с жёсткими аппаратными риск-лимитами и kill-switch.

**НЕ входит в v1 сервиса:** HFT/maker execution, сложный TWAP/VWAP роутинг (средний дневной оборот стратегии всего `0.11–0.18x` от капитала, размер тикета в `Top-10 Tier A` легко переваривается лимит-IOC / market ордером).

---

## 2. Рекомендуемые параметры запуска (Live Risk Profile)

| Параметр | Значение (Research) | Значение (Live v1) | Причина |
| :--- | :---: | :---: | :--- |
| `target_vol_ann` | `0.15` | **`0.12`** | Гарантирует буфер под `Max DD <= 15%` с учётом live-haircut |
| `min_trade_delta` | `0.020` | **`0.020`** | Канонический `L1` |
| `top_n` / `tier` | `10` / `Tier A (>= $25M/d)` | **`10` / `Tier A`** | Максимальная ликвидность, минимальный slippage |
| `rebalance_h` / `phase` | `4h` / `0` | **`4h` (`01/05/09/13/17/21 UTC`)** | Идентично бэктесту |
| `max_coin_weight` | `0.35` | **`0.30`** | Дополнительный запас на хвостовые скачки одной монеты |
| `max_gross_leverage` | `1.50` | **`1.25`** | Жёсткий потолок плеча на бирже (в тесте реальный avg gross `~0.35x`) |
| `compounded` | `True` | **`True`** | Сайзинг от реального `account_equity_usdt` |

---

## 3. Архитектура и State Machine одного цикла (каждые `4h`)

Запуск по UTC-таймеру на `00:59:55`, `04:59:55`, `08:59:55`, `12:59:55`, `16:59:55`, `20:59:55` (ожидание закрытия часовой свечи `h` в `XX:00:02 UTC`):

```mermaid
flowchart LR
    A["1. Fetch 1h Klines (last 900h, Perp + Spot)"] --> B["2. Data Integrity Check"]
    B --> C["3. Causal Top-10 Tier A + All3_Slow4"]
    C --> D["4. Target Weights (14d Cov Vol-Target)"]
    D --> E["5. Reconcile vs Exchange Positions + DB 2%"]
    E --> F["6. Risk Guard & Kill-Switch Check"]
    F --> G["7. Execute Orders (IOC / Market) + Log"]
```

### Контракт каждого шага:
1. **Fetch & Integrity Check:**
   - Загружаем закрытые часовые свечи (`limit=900` — с запасом для `EMA_768` и `30d` оборота) по всем активным USDT-M перпам и спот-парам (`1000X -> X`).
   - Проверяем отсутствие дыр в последних `24h` и совпадение `close_time` последнего закрытого бара. При сбое API — ретрай до 3 раз (экспоненциальный backoff `2s/4s/8s`), иначе безопасный пропуск цикла с алертом.
2. **Signal & Weights:**
   - Вызов строго тех же функций `compute_micro_features` → `compute_all3_slow4_signal` → расчёт `target_w`.
3. **Order Diff & Deadband (`2.0%`):**
   - Читаем текущие позиции и `equity_usdt` с биржи (или из локального `paper_state.json`).
   - Применяем `DB 2.0%` для ордеров того же знака, округляем количество по `stepSize` / `minNotional` из `exchangeInfo`.
   - Исполняем сначала **снижение риска** (закрытия / тримы), затем **наращивание позиций**.
4. **Audit Log (SQLite / Parquet):**
   - Каждый цикл сохраняет снапшот: `ts_utc, equity_usdt, universe, signals, target_weights, actual_weights, orders, fills, slippage_bps, funding_realized`.

---

## 4. Жёсткие Risk Guards и Kill-Switch

Сервис **автоматически переходит в `HALTED` и закрывает/замораживает торговлю** при любом из условий:
1. **Equity Drawdown Kill-Switch:** просадка от High-Water Mark `>= 15.0%` → принудительный `flatten all` + блокировка новых входов до ручного подтверждения.
2. **Single-Cycle Loss Guard:** дневной убыток `>= 5.0%` → пауза на 24h + алерт.
3. **Delisting / Stale Price Guard:** если монета из открытой позиции получила статус `SETTLING / BREAK` или не обновляется > 10 мин → немедленный выход market-ордером.
4. **Gross / Coin Exposure Sanity Check:** перед отправкой ордеров проверяется `sum(|target_w|) <= 1.25` и `max(|target_w|) <= 0.30`; при нарушении — отмена батча и алерт.
5. **Reconciliation Drift Check:** расхождение между ожидаемым `target_w` и фактическими позициями на бирже после исполнения `> 2.5%` → повторная сверка + алерт.

---

## 5. Безопасность (Secrets & Credentials)

- API-ключи Binance хранятся **только** в локальном `.env` (или системном секрет-хранилище), никогда не логируются и не попадают в Git.
- Обязательные ограничения на API-ключе Binance:
  - `Enable Futures` = ON
  - `Enable Withdrawals` = **OFF**
  - `IP Whitelist` = **ON** (только IP сервера)

---

## 6. Критерии приёмки (Acceptance Criteria)

### 6.1. Unit & Simulation Tests (до запуска `PAPER`)
- `test_live_signal_matches_offline_cta_v2`: на историческом окне live-адаптер даёт побитово те же `target_w`, что и `run_frozen_cta_v2_core` (`atol=1e-9`).
- `test_order_diff_and_step_size_rounding`: корректное соблюдение `DB 2.0%`, `minNotional`, `stepSize` и порядок «сначала reduce-only / trim, затем add».
- `test_kill_switch_flattens_at_15pct_dd`: симуляция падения equity на `-15.1%` гарантированно переводит сервис в `HALTED` и выставляет закрывающие ордера.

### 6.2. Переход `PAPER (30 дней) -> LIVE (малый капитал)`
1. `0` необработанных исключений / пропусков ребалансировок за 30 дней (`180` циклов).
2. Среднее расхождение между paper-результатом и offline 5m replay `< 3 bps` на цикл.
3. Фактический slippage vs `open[trade_t5]` укладывается в модельные `6–10 bps` на сторону.
4. Положительное заключение внешнего квант-аудита (`audit_bundle/`).
