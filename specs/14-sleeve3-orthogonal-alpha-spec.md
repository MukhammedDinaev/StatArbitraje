# Spec 14 — Поиск Sleeve 3 (ортогональный рукав к `CTA_V2_CORE + CARRY_MAJORS_V1`)

- **Status:** `NO-GO` (закрыта `2026-12-05` после Phase 13 DEV + Phase 14 слепого OOS)
- **Depends On:** [11-cta-v2-canonical-spec.md](11-cta-v2-canonical-spec.md) (`FROZEN`), [13-orthogonal-sleeves-research-spec.md](13-orthogonal-sleeves-research-spec.md) (`FROZEN`)
- **Scripts & Results:** [`scripts/phase13_sleeve3_scan_dev.py`](../scripts/phase13_sleeve3_scan_dev.py), [`scripts/phase14_sleeve3_oos_exam.py`](../scripts/phase14_sleeve3_oos_exam.py)
- **Вердикт:** **ЧЕСТНЫЙ `NO-GO`** по всем 4 семействам. Финальный рабочий портфель на данных Binance 5m/1h OHLCV остаётся двухрукавным: **`PM2 (1.0x CTA_V2_CORE + 1.0x CARRY_MAJORS_V1)`**.

---

## 1. Анти-overfitting протокол

1. **ZERO peeking на `HIST` и `FWD`** до заморозки кандидата на `DEV`.
2. **Строгий бюджет:** ровно **12 заранее заданных конфигураций** из 4 принципиально разных семейств (0 перебора параметров).
3. Все симуляции идут на очищенном 5m MTM движке `src/statarb/cta_engine.py` (`compounded=True`, `12 bps` RT taker + точный фандинг, `max_coin_weight` безусловно, Day 0 включён).
4. **Гейты на `DEV` (`2024-09..2026-07`):**
   - Standalone: `SR_NW >= 1.00`, **`sH1 >= 0.50` и `sH2 >= 0.50`** (стабильность в обеих половинах), `5m Max DD <= 15%`.
   - Ортогональность: `corr(daily_ret, CTA_V2_CORE) <= +0.20` (желательно `< 0`).
   - Портфельный вклад: добавление Sleeve 3 к `PM (CTA + Carry)` поднимает `DEV SR_NW` с `2.00` до **`>= 2.25`**.
   - При отсутствии кандидата — честный `NO-GO`.

---

## 2. 4 семейства (12 заранее зарегистрированных гипотез)

- **Family C — Short-Horizon Extreme Mean-Reversion (24h–72h Overextension Fade):**
  - `C1_MR_24h_Top15A`, `C2_MR_48h_Top15A`, `C3_MR_72h_Top20B`: контртрендовый вход только при экстремальном отклонении `|z| > 1.5`, низкий оборот, ожидаема отрицательная корреляция с медленным `CTA`.
- **Family D — Slow Cross-Sectional Short-Term Reversal (24h–72h, Market-Neutral):**
  - `D1_XSMR_24h_Top20A`, `D2_XSMR_48h_Top20A`, `D3_XSMR_72h_Top30B`: шорт локальных лидеров, лонг аутсайдеров (только 8h–24h ребаланс для снижения комиссий).
- **Family E — Spot-Led Institutional Flow (`spot_tb_qv/spot_qv - perp_tb_qv/perp_qv`):**
  - `E1_SpotLead_72h_Top15A`, `E2_SpotLead_168h_Top20A`, `E3_XSSpotLead_72h_Top20A`: лонг монет со спотовым накоплением против перегретых перп-лонгов.
- **Family F — Volatility-Regime & Higher-Moment Signals:**
  - `F1_VolSqueeze_Brk_Top15A` (пробой после сжатия `vol_24h / vol_336h < 0.85`),
  - `F2_XSSkew_168h_Top20A` (кросс-секционная асимметрия доходностей за 7d),
  - `F3_VolTerm_Mom_Top15A` (волатильностно-взвешенный импульс с фильтром `vol_24h < vol_336h`).

---

## 3. Результаты и причины закрытия (`NO-GO`)

1. **Family C (Extreme MR), Family D (Slow XS-MR), Family F (VolSqueeze/Skew/LowVolMom):** все 9 конфигураций отрицательны уже на `DEV` (`SR -1.32 .. -0.19`) → закрыты сразу.
2. **Family E (`SPOTLEAD_FLOW_V1`, `ema=96h, rebal=24h, Top-15 Tier A`):**
   - На `DEV`: `Net +32.6%, SR +1.08`, `AvgN = +0.01`, в `PM3` поднял `DEV SR` с `2.00` до `2.14`.
   - **На однократном слепом OOS провалился с отрицательным Gross на ОБЕИХ эрах:**
     - `HIST_12m`: `Gross -5.5%`, `Net -13.0%`, `SR -0.79`, `DD -21.34%`.
     - `FWD_5m`: `Gross -6.1%`, `Net -10.3%`, `SR -1.43`, `DD -13.15%`.
     - Pooled OOS (`17.1m`): **`Net -22.0%, SR -0.99`** (ухудшил `PM2` с `SR +1.46` до `+0.94`).
3. **Вывод:** 5m/1h OHLCV-данные одной биржи Binance исчерпаны без data-snooping. Единственные два экономически устойчивых рукава во всех 3 эрах — **`CTA_V2_CORE (L1)`** и **`CARRY_MAJORS_V1`**. Дальнейший рост Sharpe требует новых источников данных (L2-стакан с VIP maker-рибейтами, кросс-биржевой carry Binance/Bybit/OKX/Hyperliquid или опционы Deribit).
