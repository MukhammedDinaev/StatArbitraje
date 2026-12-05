# Spec 11 — Каноническая спецификация `CTA_V2_CORE` (`L1: All3_Slow4 + DB 2.0%`)

- **Status:** `FROZEN` (зафиксирована `2026-12-05`, коммит `c566f36`)
- **Supersedes:** [08-cta-v2-upgrade.md](08-cta-v2-upgrade.md) (pre-audit `DB 3.5%`)
- **Audit Basis:** [10-carbon-audit-report.md](10-carbon-audit-report.md)
- **Single Source of Truth (Code):** [`src/statarb/cta_v2.py`](../src/statarb/cta_v2.py), [`src/statarb/cta_engine.py`](../src/statarb/cta_engine.py)
- **Verification Suite:** [`tests/test_cta_v2.py`](../tests/test_cta_v2.py), [`scripts/export_audit_bundle.py`](../scripts/export_audit_bundle.py)

---

## 1. Назначение и Scope

**Входит в спеку:**
- Полная математическая спецификация стратегии `CTA_V2_CORE` (`L1`) и её защитного микса `CTA_V2_PLUS` (`75% L1 + 25% S2`).
- Каузальные правила построения вселенной `Top-10 Tier A`.
- Точный контракт 5m MTM симулятора (режимы `compounded=False` и `compounded=True`), комиссий, делистинга и фандинга.
- Зафиксированные эталонные метрики, инварианты и приёмочные тесты.

**НЕ входит в спеку:**
- Подключение к живому API Binance, управление ордерами и хранение состояния бота — описано отдельно в [12-live-execution-spec.md](12-live-execution-spec.md).

---

## 2. Источники данных и вселенная (строго каузально на час `h`, UTC)

### 2.1. Входные данные
| Таблица / Источник | Использование в живом сигнале | Использование в бэктест-аудите |
| :--- | :---: | :---: |
| `binance.futures_klines` (5m → 1h OHLCV) | **ДА** (единственный ценовой источник) | ДА (5m MTM + open исполнения) |
| `binance.spot_klines` (5m → 1h) | **ТОЛЬКО фильтр наличия активного спота** (`1000X -> X`) | ДА (basis fallback вне окна funding) |
| `binance.funding_rate` (`2023-01..2026-09`) | **НЕТ (запрещено)** | ДА (точные начисления фандинга) |
| `binance.futures_metrics` | **НЕТ (запрещено)** | НЕТ |

### 2.2. Правила отбора вселенной (`Top-10 Tier A`)
На закрытии каждого часа `h` (UTC):
1. Исключены TradFi-контракты, стейблкоины и квартальные фьючерсы.
2. Монета имеет активную спот-пару на Binance (с учётом маппинга `1000X -> X`).
3. Каузальный скользящий 30-дневный дневной оборот `rolling_30d_daily_qv[h, j] >= $25,000,000` (`Tier A`).
4. Определены конечные `signal_1h[h, j]` и `vol_1h[h, j]`.
5. Из допущенных монет берутся **Top-10 по `rolling_30d_daily_qv[h]`** (`BTCUSDT` включён).
6. **Анти-survivorship:** делистнутые монеты сохраняются в панелях до `last_valid_5m[j]`; при достижении этого бара позиция принудительно закрывается с пенальти **`50 bps` + taker fee**.

---

## 3. Математическая спецификация сигнала `All3_Slow4`

Пусть $C_{h,i}, H_{h,i}, L_{h,i}$ — часовые `close, high, low` перпа монеты $i$, а $r_{1h,i}$ — часовые доходности.
Каузальная 14-дневная (`336h`, `min_periods=72`) волатильность:
$$\sigma_{14d}(h, i) = \max\!\left(\text{std}_{336h}(r_{1h,i}),\, 10^{-4}\right)$$

Сигнал представляет собой строго равновесный (`1/3 + 1/3 + 1/3`, 0 подгоняемых весов) ансамбль трёх классических медленных CTA-стилей:

1. **`EWMAC_Slow4`** (4 горизонта экспоненциальных средних по $\log C$):
   $$\text{EW}_{f,s}(h,i) = \text{clip}\!\left(\tanh\!\left(0.8 \cdot \frac{\text{EMA}_f(\log C) - \text{EMA}_s(\log C)}{\sigma_{14d}\sqrt{0.25\,s}}\right), -1, 1\right)$$
   $$(f,s) \in \{(32,128), (64,256), (128,512), (192,768)\}, \quad \text{Style}_1 = \frac{1}{4}\sum \text{EW}_{f,s}$$

2. **`ContBreakout`** (Carver continuous channel breakout, `N ∈ {168, 336, 672}` часов, `min_periods = N/2`):
   $$b_N(h,i) = \text{clip}\!\left(\frac{C_{h,i} - 0.5(H_N + L_N)}{\max(0.5(H_N - L_N), 10^{-6})}, -1, 1\right), \quad \text{Style}_2 = \frac{1}{3}\sum_{N} \text{EMA}_{\max(12, N/16)}(b_N)$$

3. **`TSMOM_Slow4`** (Moskowitz–Ooi–Pedersen, `L ∈ {168, 336, 504, 720}` часов):
   $$\text{TS}_L(h,i) = \text{clip}\!\left(\tanh\!\left(0.75 \cdot \frac{\log C_{h,i} - \log C_{h-L,i}}{\sigma_{14d}\sqrt{L}}\right), -1, 1\right), \quad \text{Style}_3 = \frac{1}{4}\sum_{L} \text{TS}_L$$

4. **Итоговый прогноз:**
   $$S(h,i) = \frac{\text{Style}_1(h,i) + \text{Style}_2(h,i) + \text{Style}_3(h,i)}{3} \in [-1, +1]$$

---

## 4. Конструирование портфеля, риск-сайзинг и исполнение

### 4.1. Веса и каузальный ковариационный vol-targeting
На каждом часе ребалансировки (`(h - start_h - rebal_phase_h) % 4 == 0`):
1. **Сырые inverse-vol веса:**
   $$w^{\text{raw}}_i = \frac{S(h, i)}{|\text{univ}| \cdot \max(\sigma_{\text{ann}}(h, i), 0.10)}$$
2. **Портфельная реализованная волатильность** за последние `336` часов (строго до `h` включительно):
   $$\hat{\sigma}_p(h) = \text{std}\!\left(R_{[h-335..h], \text{univ}} \cdot w^{\text{raw}}\right)\sqrt{8760}$$
3. **Защитный пол волатильности на слабых сигналах (`u_full`):**
   Чтобы околонулевые сигналы (`mean(|S|) < 0.15`) не раздувались до полной целевой волатильности, вычисляется единичный вектор знаков:
   $$u^{\text{full}}_i = \frac{\text{sign}_{\neq 0}(S(h,i))}{|\text{univ}| \cdot \max(\sigma_{\text{ann}}(h, i), 0.10)}, \quad \hat{\sigma}_{\text{full}}(h) = \text{std}\!\left(R_{[h-335..h], \text{univ}} \cdot u^{\text{full}}\right)\sqrt{8760}$$
   $$\sigma_{\text{denom}}(h) = \max\!\left(\hat{\sigma}_p(h),\; \hat{\sigma}_{\text{full}}(h) \cdot \max\!\left(\overline{|S(h)|},\, 0.15\right),\; 0.08\right)$$
4. **Масштабирование к целевой волатильности:**
   $$w^{\text{scaled}}_i = w^{\text{raw}}_i \cdot \frac{\sigma_{\text{target}}}{\sigma_{\text{denom}}(h)}$$
   - Базовый параметр исследования: `target_vol_ann = 0.15` (`15%`).
   - Рекомендованный параметр для live под жёсткий лимит `DD <= 15%`: `target_vol_ann = 0.12` (`12%`).
5. **Жёсткие капы риска (безусловно для любого мультиактивного портфеля `top_n > 1`):**
   - Максимум на одну монету: `|w_i| <= 0.35` (`max_coin_weight = 0.35`; применяется безусловно при `cfg.top_n > 1`, независимо от текущего `len(univ)`).
   - Максимум суммарного плеча: `sum(|w_i|) <= 1.50` (`max_gross_leverage = 1.50`).

### 4.2. Исполнение, deadband, комиссии, делистинг и фандинг
- **Момент исполнения (строго каузально, без lookahead при `entry_lag_5m > 0`):** решение о `target_w` принимается на закрытии часа `h`, а фактическое исполнение происходит **строго внутри 5m цикла на баре `t5 == (h + 1) * 12 + entry_lag_5m`** по `open[trade_t5]` (при `phase=0, lag=0`: `01/05/09/13/17/21 UTC`). Все промежуточные 5m бары до `trade_t5` маркируются по старой позиции.
- **База капитала (`base_eq`):** `1.0` при `compounded=False`; `max(equity, 0.1)` при `compounded=True`.
- **No-Trade Deadband (`min_trade_delta = 0.020`):** если целевой и текущий знаки позиции совпадают (`tw_notl * cv > 0`) и `|tw_notl - cv| < 0.020 * base_eq`, сделка пропускается. Развороты и закрытия в `0.0` исполняются всегда.
- **Строго каузальный делистинг / halt-guard:** без чтения `last_valid_5m` из будущего; если по открытой позиции 12 подряд 5m баров (`1h`) отсутствуют валидные цены (`missing_streak >= 12`), позиция принудительно закрывается по `last_mark` с пенальти `50 bps` + taker fee.
- **Комиссии:** база `6.0 bps` на сторону (`12 bps` RT taker); стресс `10.0 bps` (`20 bps` RT + 5m lag) и `12.0 bps` (`24 bps` RT + 5m lag).
- **Фандинг:** на открытии каждого часа `t5 = (h + 1) * 12` по открытым позициям:
  - Внутри окна `2023-01-01 .. 2026-10-01 UTC` — точные значения из `binance.funding_rate`.
  - Вне окна — точная формула Binance: `fr_1h = (b + clip(0.0001 - b, -0.0005, +0.0005)) / 8.0`, где `b = clip(basis_mean[h], -0.02, +0.02)`.

---

## 5. Зафиксированные ADR-решения (после аудитов Carbon High и Astra)

| ADR | Решение | Обоснование |
| :---: | :--- | :--- |
| **ADR-1** | Зафиксировать `min_trade_delta = 2.0%` (`L1`), отказаться от `3.5%` (`L2`) | Средний вес монеты `~3.0%`; `DB 3.5%` блокировал `97.3%` same-sign тримов. *(Ограничение: выбор после просмотра `HIST/FWD`, поэтому требуется проспективный 30d PAPER-экзамен по `Spec 12`.)* |
| **ADR-2** | Исправить fallback-фандинг на точную формулу Binance | Прежняя формула инвертировала `clip` и занижала хвостовой фандинг вне окна таблицы `funding_rate`. |
| **ADR-3** | Обязательно репортить `compounded=True` и честный `dd_add_pct` | Относительный DD в additive-режиме искусственно сжимался растущим знаменателем `rm`. |
| **ADR-4** | Зафиксировать in-era плацебо с буфером `min(1500, n_eval // 3)` | Прежний глобальный `np.roll` создавал wraparound в будущее (oracle-сиды). |
| **ADR-5** | Синхронизировать `denom_vol` (`u_full` floor) и безусловный `max_coin_weight` (`top_n > 1`) | Аудит Astra (`reports/2026-12-05-project-audit.md`) выявил расхождение `Spec 11` с `cta_engine.py:337` и пропуск капа при `len(univ) <= 2`. |
| **ADR-6** | Перенести исполнение ордеров в 5m цикл (`t5 == trade_t5`) + каузальный делистинг (`missing_streak >= 12`) + исправить 1-й день в CSV-экспорте | Аудит Astra выявил lookahead в стрессе `+5m` (`entry_lag_5m > 0`), использование `last_valid_5m` и потерю 1-го дня эры в `export_audit_bundle.py`. |

---

## 6. Верифицированные эталонные метрики (`audit_bundle/robustness_summary.json`)

- **Pooled 39m (`1,189` дн., включая Day 0 всех 3 эр, `12 bps` RT):**
  - Additive: **`+76.32%` (`+23.43%/yr`), `SR_NW = +1.53`, `dPF = 1.251`, `daily DD = -11.61%`, `30/40` M+ (`75%`)**.
  - Compounded: **`+105.57%` (`+24.76%` CAGR), `SR_NW = +1.53`, `dPF = 1.252`, `daily DD = -10.91%`**.
  - Стресс `20 bps + 5m` (Comp, с исправленным `entry_lag_5m=1`): **`+94.92%` (`+22.74%` CAGR), `SR_NW = +1.41`**.
  - Консервативный `vol=12%` (Comp): **`+74.06%` (`+18.55%` CAGR), `SR_NW = +1.45`, `daily DD = -10.90%`**.
- **Непрерывный 27.1m `DEV+FWD` (Comp):** **`+70.31%` (`+26.64%` CAGR), `SR_NW = +1.65`, `5m Max DD = -9.65%`, `Calmar = 2.76`, `21/28` M+**.
- **Pooled OOS `HIST+FWD` (`17.1m`, `521` дн., Add):** **`+33.57%` (`+23.52%/yr`), `SR_NW = +1.39`, `dPF = 1.247`** (vs `v1`: `+31.00%, SR +1.31`).
- **4-фазная робастность (`0/1/2/3h`):** `SR_NW = +1.53 / +1.52 / +1.47 / +1.52`.
- **100-seed чистое in-era плацебо:** `obs SR = +1.53` vs `med = -0.48`, `max = +0.61` → **`p = 0.0099`**.

---

## 7. Приёмочные критерии (Acceptance Tests)

Любое изменение `src/statarb/cta_v2.py` или `src/statarb/cta_engine.py` считается невалидным, если не проходит `.venv/bin/pytest -v`:
1. `test_cta_v2_accounting_and_future_scramble_bit_identical` — PnL conservation + `future_scramble == 0.0` (additive).
2. `test_cta_v2_batch_equals_online_5m_replay` — `batch == online 5m replay` (`rtol=1e-9, atol=1e-9`) для `compounded=False` и `compounded=True`.
3. `test_cta_v2_compounded_future_scramble_and_binance_funding_proxy` — `future_scramble == 0.0` (compounded) + точная формула Binance funding proxy.
4. `test_cta_v2_entry_lag_5m_future_scramble_and_independent_ledger` — `future_scramble == 0.0` для `entry_lag_5m=1` + независимый 5m событийный ledger-сверщик без вызова `run_cta_5m_sim`.
5. Полный набор `tests/` — **30/30 PASSED**.
