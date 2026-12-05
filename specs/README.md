# Spec-Driven Index — `StatArbitraje`

Этот репозиторий ведётся строго по методологии **Spec-Driven Development (SDD)**.
Любое изменение алгоритма, риск-параметров, движка исполнения или инфраструктурного сервиса **начинается со спецификации в `specs/`**, и только после её фиксации переходит в тесты и код.

### Воспроизведение релиза PM2 · ACTIVE

Релиз `pm2-repro-v1` воспроизводит базовый исследовательский профиль фаз 11–12 на всех 668 днях DEV. Входы — панели 1h и 5m и ставки фандинга за полуоткрытый интервал [2024-07-01, 2026-07-01) UTC. Первые два месяца служат для прогрева. Снимок хранится в GitHub Release, манифест SHA-256 — в Git. Каталог по умолчанию для данных исследовательских скриптов — `data/`; переменная `STATARB_DATA_DIR` выбирает отдельный корень со снимком.

Проверка из чистого клона вызывает замороженные движки Spec 11 и Spec 13, сверяет оба рукава и PM2 с сохранённым отчётом фазы 12 и запускает проектные тесты. Для HIST и FWD распространяются результаты состоявшегося экзамена. Инструкция и запрос для субагента приведены в [REPRODUCE.md](../REPRODUCE.md).

В версии загрузчика `pm2-repro-v1.0.1` сетевой обрыв в пределах запуска восстанавливается HTTP Range-запросом от последнего записанного байта. Исполняемый код сверяет диапазон ответа и SHA-256 исходных архивов релиза данных `pm2-repro-v1`.

---

## 1. Правила Spec-Driven Workflow

1. **Spec First:** ни одна новая фича, правка формулы или изменение параметров не пишется в `src/` до появления или обновления соответствующей спецификации в `specs/`.
2. **Единственный источник правды (Single Source of Truth):**
   - Актуальная замороженная спецификация стратегии — **[11-cta-v2-canonical-spec.md](11-cta-v2-canonical-spec.md)** (`STATUS: FROZEN`).
   - Актуальная спецификация следующего этапа (Paper / Live Execution) — **[12-live-execution-spec.md](12-live-execution-spec.md)** (`STATUS: DRAFT`).
3. **Жизненный цикл спецификации:**
   - `DRAFT` — проектирование, согласование контрактов и критериев приёмки.
   - `ACTIVE` — идёт реализация кода и тестов строго по контракту спеки.
   - `FROZEN` — код реализован, `pytest -v` 100% зелёный, метрики верифицированы; любые изменения требуют новой версии спеки или явного ADR.
   - `SUPERSEDED` — исторический документ, заменённый более новой канонической спекой (сохраняется для аудита и multiple-testing прозрачности).
   - `NO-GO` — честно закрытая исследовательская ветка с зафиксированными причинами и цифрами.
4. **Обязательные секции каждой новой спеки:**
   - `Status` и `Scope` (что входит и что явно НЕ входит)
   - Точные математические формулы / интерфейсные контракты / структуры данных
   - Инварианты безопасности и каузальности (no lookahead, no secrets, UTC `ts_ms`)
   - Acceptance Criteria (проверяемые тесты `pytest` и численные гейты)
   - Change Log / ADR (почему принято решение)

---

## 2. Реестр всех спецификаций проекта

| # | Файл | Статус | Этап / Краткое содержание |
| :---: | :--- | :---: | :--- |
| `00` | [00-charter-and-data.md](00-charter-and-data.md) | `FROZEN` | Устав исследования, таблицы ClickHouse, UTC-сетка, lockbox-печать, анти-survivorship правила |
| `01` | [01-eda-spread-physics.md](01-eda-spread-physics.md) | `NO-GO` | Фаза 1: физика парных спредов 5m/1h (OU half-life, издержки `24 bps` vs дисперсия) |
| `02` | [02-baseline-engines.md](02-baseline-engines.md) | `NO-GO` | Фаза 2: базовые 1-vs-1 и Synthetic Peer-Twin движки, TLS/Kalman, `batch == 5m replay` |
| `03` | [03-microstructure-exits.md](03-microstructure-exits.md) | `NO-GO` | Фаза 3: микроструктурные фильтры (OI, дельта, basis), blowoff и relative reversal |
| `04` | [04-validation-lockbox.md](04-validation-lockbox.md) | `NO-GO` | Фаза 4: слепой экзамен lockbox для 1-vs-1 парного статарба → честный `NO-GO` |
| `05` | [05-xs-multifactor-design.md](05-xs-multifactor-design.md) | `NO-GO` | Фаза 5: кросс-секционные мультифакторы (XS) и выгрузка `HIST` (`2022–2023`) |
| `06` | [06-xs-and-pca-exhaustion.md](06-xs-and-pca-exhaustion.md) | `NO-GO` | Фаза 6: исчерпание XS и 5m Avellaneda–Lee PCA `K=5` → честный `NO-GO` |
| `07` | [07-path-a-maker-and-path-b-cta.md](07-path-a-maker-and-path-b-cta.md) | `SUPERSEDED` | Фазы 7–8: Путь A (Post-Only Maker → `NO-GO`) и Путь B (`CTA v1 / PATHB_S1` → `GO`) |
| `08` | [08-cta-v2-upgrade.md](08-cta-v2-upgrade.md) | `SUPERSEDED` | Фазы 9–10 (pre-audit): `CTA-v2` (`All3_Slow4 + DB 3.5%`); заменена спекой `11` после аудита |
| `09` | [09-carbon-audit-prompt.md](09-carbon-audit-prompt.md) | `FROZEN` | ТЗ и протокол независимого adversarial-аудита для Gemini 4 Carbon High |
| `10` | [10-carbon-audit-report.md](10-carbon-audit-report.md) | `FROZEN` | Полный отчёт независимого аудита Carbon High (найденные баги + доказательство преимущества `L1`) |
| `11` | **[11-cta-v2-canonical-spec.md](11-cta-v2-canonical-spec.md)** | **`FROZEN`** | **Каноническая спецификация финальной стратегии `CTA_V2_CORE` (`L1: All3_Slow4 + DB 2.0%`)** |
| `12` | **[12-live-execution-spec.md](12-live-execution-spec.md)** | **`DRAFT`** | **Спецификация следующего этапа: Paper & Live Execution Service на Binance USDT-M Futures** |
| `13` | **[13-orthogonal-sleeves-research-spec.md](13-orthogonal-sleeves-research-spec.md)** | **`FROZEN`** | **Sleeve 2 (`CARRY_MAJORS_V1`, 1.0x Spot-Perp Portfolio Margin) + портфель с `CTA_V2_CORE` (`GO` на слепом OOS)** |
| `14` | **[14-sleeve3-orthogonal-alpha-spec.md](14-sleeve3-orthogonal-alpha-spec.md)** | **`NO-GO`** | **Поиск Sleeve 3 (Extreme MR, Slow XS-MR, SpotLead Flow, VolSqueeze/Skew) → провал на слепом OOS** |

---

## 3. Карта соответствия «Спека → Код → Тесты»

| Компонент | Каноническая спека | Реализация в `src/` | Верификация в `tests/` |
| :--- | :--- | :--- | :--- |
| Данные, вселенная, lockbox | `specs/00`, `specs/11` | `src/statarb/data_loader.py`, `metrics_slot.py` | `tests/test_data_integrity.py` |
| Каузальные фичи 1h | `specs/00`, `specs/11` | `src/statarb/microstructure.py` | `tests/test_causal_no_leakage.py` |
| Сигнал `All3_Slow4` & `CTA_V2_CORE` | `specs/11` | `src/statarb/cta_v2.py` | `tests/test_cta_v2.py` |
| 5m MTM симулятор CTA (add + comp) | `specs/11` | `src/statarb/cta_engine.py` | `tests/test_cta_v2.py`, `test_path_ab_engines.py` |
| Sleeve 2 `CARRY_MAJORS_V1` (1.0x PM) | `specs/13` | `src/statarb/carry_engine.py` | `tests/test_carry_engine.py` |
| Online 5m → 1h replay parity | `specs/02`, `specs/11` | `src/statarb/replay.py` | `tests/test_cta_v2.py`, `test_replay_parity.py` |
| Экспорт аудит-пакета & OOS `PM2` | `specs/11`, `specs/13` | `scripts/export_audit_bundle.py`, `phase12_portfolio_oos_exam.py` | `audit_bundle/robustness_summary.json` |
| Paper / Live Execution Bot (`PM2`) | `specs/12` (`DRAFT`) | *(не реализовано до утверждения `specs/12`)* | *(будет в `tests/test_live_execution.py`)* |
