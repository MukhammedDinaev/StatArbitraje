# Spec 01 — Phase 1 Raw Spread Physics & Microstructure EDA (DEV 2024-09..2026-06)

All measurements strictly on **DEV (`2024-09-01` .. `2026-07-01` UTC)** — LOCKBOX physically sealed.
Reproduce: `.venv/bin/python scripts/phase1_eda.py` → `data/results/phase1_eda.json`.

## 1. Binance Funding Proxy Calibration (Basis → Funding)
Using the exact Binance formula `F_proxy = clip(P_bar_8h + clamp(0.0001 - P_bar_8h, -0.0005, +0.0005), -0.02, +0.02)` computed from 5m-averaged `perp-spot basis`:
- `BTCUSDT` (`n=2,003`): **`R² = 0.894`**, `MAE = 0.13 bps` (`mean_act = +0.45`, `mean_prx = +0.46 bps`).
- `ETHUSDT` (`n=2,003`): **`R² = 0.872`**, `MAE = 0.16 bps`.
- `SOLUSDT` (`n=2,003`): **`R² = 0.923`**, `MAE = 0.40 bps`.
- `DOGEUSDT` (`n=2,003`): **`R² = 0.815`**, `MAE = 0.37 bps`.
- `1000PEPEUSDT` (`n=2,003`): **`R² = 0.716`**, `MAE = 0.85 bps`.
- **Edge-case catch:** 9 delisting-squeeze coins (`ALPACAUSDT`, `AMBUSDT`, `KDAUSDT`, `LINAUSDT`, `TROYUSDT`, etc.) had transient spot-perp dislocations up to `+358%`; clamping `F_proxy` to Binance's `±2%` funding cap prevents extreme skew.

## 2. OOS Pair Persistence & Forward Spread Reversion (`21d` formation → `7d` OOS, ~45 snapshots)

| Method / Tier | Pairs/snap | OOS ADF 5% | OOS HL med | 2σ med (bps) | `z>=2.0` 12h / 24h / 48h (bps) | `z>=2.5` 24h (bps, n) |
|---|---:|---:|---:|---:|---|---:|
| `TierA_distance` (β=1) | 60.0 | 12.6% | 17.7h | 382 | `+8.6 / +12.9 / +14.1` | `+10.5` (`7,513`) |
| `TierA_all_coint_raw` | 60.0 | 13.8% | 17.3h | 348 | `+11.5 / +17.2 / +16.5` | `+28.2` (`8,506`) |
| `TierA_cluster_raw` | 59.2 | 13.8% | 16.9h | 355 | `+13.3 / +17.5 / +18.5` | `+22.7` (`7,985`) |
| **`TierA_cluster_btcresid`** | 55.9 | **14.4%** | **16.3h** | 355 | **`+13.1 / +19.9 / +21.3`** | **`+26.1`** (`7,573`) |
| **`TierA_knn_btcresid`** | 57.9 | 13.9% | 16.4h | 342 | **`+14.2 / +20.8 / +24.1`** | `+23.2` (`7,406`) |
| `TierA_peertwin_k3` | 22.7 | 13.2% | 16.8h | 342 | `+7.1 / +10.0 / +14.3` | `+13.7` (`2,718`) |
| `TierB_distance` (β=1) | 60.0 | 15.7% | 16.3h | 322 | `+4.2 / +0.9 / -7.3` | `+0.2` (`8,623`) |
| `TierB_cluster_raw` | 60.0 | 15.9% | 16.0h | 321 | `+7.0 / +1.8 / -8.2` | `+0.5` (`9,459`) |
| `TierB_cluster_btcresid` | 59.7 | **18.1%** | 15.3h | 314 | `+9.9 / +6.2 / +0.1` | `+6.2` (`9,122`) |
| `TierB_knn_btcresid` | 60.0 | 17.2% | 15.5h | 307 | `+11.4 / +10.3 / +4.1` | `+11.1` (`8,645`) |
| `TierB_peertwin_k3` | 41.3 | 13.0% | 16.7h | 330 | `+10.7 / +11.6 / +11.8` | **`+15.7`** (`5,140`) |

### Key Structural Findings from Phase 1.2
1. **Distance (`β=1`) fails badly** on both tiers (`+12.9 bps` Tier A, `+0.9 / -7.3 bps` Tier B).
2. **BTC-residualization unambiguously helps** on both Tier A (`+17.5 → +19.9..+24.1 bps`) and Tier B (`+1.8 → +6.2..+10.3 bps`).
3. **2σ spread amplitude (~310–355 bps)** is ~13–15× our 24 bps taker cost floor, AND median OOS half-life is **15–17h**, confirming the `1h` grid & `6h–48h` hold horizon.
4. **Tier B (`$10M–$25M`) has a severe left tail of non-reverting mid-cap blowups:** median 24h reversion is `+21.7 bps`, yet mean collapses to `+6.2 bps` (and `0.1 bps` at 48h). Peer-Twin (`K=3`) partially tames Tier B's blowup tail (`+6.2 → +11.6..+15.7 bps`).
5. **The `24 bps` Taker Wall:** Unconditional `z >= 2.0` reversion on Tier A (`+20..24 bps`) sits RIGHT at the `24 bps` taker fee wall! Selective entry (`|z| >= 2.5+`, wide spread `σ >= 120 bps`, proper stop/exit geometry, and microstructure conditioning) is mandatory to clear `24–40 bps` with `PF >= 1.50`.

## 3. Raw Microstructure Conditioning (`|z| >= 2.0` → 24h Reversion, DEV)
Empirical reality revealed a **critical inversion vs textbook intuition**:
- **`oi_expansion (oiz_max > 2.0)`** (sudden leveraged crowd pile-in on stretched leg):
  - Tier A (`n=1,095`): mean **`+29.7 bps`**, **median `+48.5 bps`** (`>24 bps = 53.4%`) vs base `+19.9 / +23.0 bps`.
  - Tier B (`n=1,435`): mean **`+56.7 bps`**, **median `+53.7 bps`** (`>24 bps = 54.6%`) vs base `+6.2 / +21.7 bps`!
- **`oi_deleveraging (oi < 0)`** (positions already unwound):
  - Tier A: `+14.1 bps` (WORSE than base); Tier B: `-0.2 bps` (MUCH WORSE!).
- **`basis_stretch (> 1.0σ)`** (perp stretched vs spot in direction of spread):
  - Tier A (`n=2,698`): mean **`+32.7 bps`**, median **`+28.8 bps`** (**`+12.8 bps` lift!**).
  - Tier B (`n=3,117`): mean **`+14.8 bps`** (**`+8.6 bps` lift!**).
- **`spot_breakout_hi` (`spot_confirm > 0.15 & oi > 0`) on Tier A**: degrades reversion (`+12.8` vs `+20.5 bps` without spot breakout).
- **`csd_panic (> P95)`**: actually shows STRONGER mean-reversion (`+36.8 bps` Tier A, `+38.3 bps` Tier B) — worth testing carefully whether high CSD helps or hurts after 5m MTM stops/slippage.
- **`sigma_wide (>= 120 bps)`** on Tier A: **`+25.4 bps`** mean / **`+30.2 bps`** median vs `+14.6 bps` on tight spreads (`< 80 bps`).

**Takeaway for Phases 2–3:** In crypto perps, **crowded leverage expansion (`ΔOI > +2σ`, `basis_stretch > 1σ`, without clean spot breakout)** is fragile FOMO fuel that snaps back strongly (`+30..+57 bps`, well above `24 bps`), whereas post-deleveraging moves (`ΔOI < 0`) have already flushed out their reversion energy!
