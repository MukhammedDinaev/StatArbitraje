# Spec 02 — Phase 2 Baseline Engines Comparison (DEV 2024-09..2026-06)

All backtests strictly on **DEV (`2024-09-01` .. `2026-07-01` UTC)**, **24 bps** base taker fees (`6 bps/side × 4` legs for `beta=1`; Peer-Twin includes `+1.5 bps/side` per extra leg), exact 5m execution (`open(h+1)*12`) and 5m MTM DD, anti-hub-coin Maximum Weight Graph Matching (`deg(v) <= 1`).
Scripts: `scripts/phase2_baselines.py`, `scripts/phase2c_coint_selective.py`, `scripts/phase2b_rel_reversal.py`.

## 1. Track 1 — Classic 21-Day Price-Level Cointegration (`36` variants)

| Experiment | N | tr/d | WR% | PF | wo2 | H1 | H2 | Net% | DD5m% | M+ | BTCr | Gr/C/Nt (bps) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `B_01_distance_unit` | 4,737 | 7.09 | 45.0 | 0.89 | 0.86 | 0.96 | 0.82 | -163.8 | -158.4 | 6/22 | +0.089 | +8 / 24 / -16 |
| `B_02_all_coint_tls_raw` | 6,842 | 10.24 | 45.8 | 0.85 | 0.83 | 0.90 | 0.80 | -295.2 | -261.9 | 3/22 | +0.158 | +3 / 25 / -22 |
| `B_04_cluster_tls_btcresid` | 6,096 | 9.13 | 45.4 | 0.85 | 0.83 | 0.92 | 0.78 | -271.3 | -254.2 | 4/22 | +0.139 | +2 / 24 / -22 |
| `B_06_knn_tls_btcresid` | 5,406 | 8.09 | 45.9 | 0.90 | 0.87 | 0.96 | 0.83 | -174.6 | -153.7 | 5/22 | +0.134 | +13 / 24 / -12 |
| `B_09_cluster_kalman_q1e5` | 6,042 | 9.04 | 46.7 | 0.89 | 0.88 | 0.94 | 0.83 | -196.1 | -192.0 | 5/22 | +0.169 | +8 / 25 / -16 |
| `B_10_cluster_std_no_mad` | 5,891 | 8.82 | 48.6 | 0.92 | 0.89 | 1.01 | 0.82 | -146.0 | -133.1 | 7/22 | +0.152 | +14 / 24 / -10 |
| `B_12_peertwin_k3` | 2,762 | 4.13 | 43.3 | 0.81 | 0.78 | 0.91 | 0.68 | -163.7 | -163.4 | 3/22 | +0.103 | +9 / 36 / -27 |
| `A_04_knn_tls_btcresid` | 4,589 | 6.87 | 46.4 | 0.95 | 0.92 | 1.02 | 0.85 | -75.8 | -84.1 | 10/22 | +0.175 | +16 / 24 / -9 |
| `A_07_peertwin_k3` | 1,766 | 2.64 | 43.6 | 0.80 | 0.77 | 0.82 | 0.76 | -105.7 | -109.2 | 4/22 | +0.162 | +2 / 36 / -33 |
| `C2_A_knn_z32_std` | 3,032 | 4.54 | 49.2 | 1.00 | 0.96 | 1.06 | 0.90 | -3.5 | -37.8 | 11/22 | +0.137 | +22 / 24 / -2 |
| **`C7_A_clus_z32_std`** | 3,217 | 4.82 | 50.0 | **1.01** | 0.97 | 1.10 | 0.88 | +7.3 | -44.9 | 10/22 | +0.097 | **+28 / 24 / +4** |
| `C9_B_knn_z35_std` | 3,273 | 4.90 | 51.3 | 0.99 | 0.94 | 1.07 | 0.89 | -16.2 | -45.2 | 11/22 | +0.114 | +27 / 24 / +3 |

**Conclusion (Track 1):** Classic 21d log-price cointegration only reaches `+22..+28 bps` gross per trade at best (`PF <= 1.01`), barely breaking even against `24 bps` taker costs because ~85% of pairs lose level-stationarity OOS. Peer-Twin (`K=2, 3`) is crushed by `30–36 bps` multi-leg costs (`PF = 0.77–0.81`).

## 2. Track 2 — Causal Peer-Matched Short-Horizon Relative Dislocation Pairs (`25` variants)

| Experiment | N | tr/d | WR% | PF | wo2 | H1 | H2 | Net% | DD5m% | M+ | BTCr | Gr/C/Nt (bps) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `R_A_both_L24_z35_s8` | 624 | 0.93 | 57.4 | 1.01 | 0.92 | 1.08 | 0.93 | +1.7 | -20.5 | 11/22 | +0.074 | +65 / 23 / +42 |
| `R_B_both_L24_z35_s8` | 1,157 | 1.73 | 60.7 | **1.11** | 1.04 | 1.20 | 1.01 | +32.6 | -28.9 | 12/22 | +0.073 | +100 / 23 / +76 |
| `R_A_pump_L24_z28_s6` | 1,034 | 1.55 | 59.8 | 1.03 | 0.98 | 1.10 | 0.94 | +8.4 | -23.0 | 13/22 | +0.064 | +75 / 24 / +52 |
| `R_A_dump_L24_z28_s6` | 311 | 0.47 | 47.3 | 0.89 | 0.73 | 0.83 | 0.97 | -7.8 | -12.3 | 10/22 | -0.009 | -22 / 24 / -45 |
| `R_B_pump_L24_z28_s6` | 1,869 | 2.80 | 61.3 | 1.08 | 1.04 | 1.21 | 0.95 | +43.3 | -43.8 | 15/22 | +0.102 | +76 / 23 / +53 |
| **`R_B_pump_L24_z32_s8`** | 1,289 | 1.93 | 61.8 | **1.11** | **1.06** | **1.19** | **1.02** | **+38.5** | -31.8 | 14/22 | **+0.077** | **+109 / 23 / +86** |
| `R_B_dump_L24_z28_s6` | 610 | 0.91 | 46.6 | 0.94 | 0.84 | 0.85 | 1.05 | -9.3 | -24.5 | 10/22 | -0.001 | -1 / 23 / -24 |
| `R_B_pump_L24_invvol` | 1,769 | 2.65 | 60.6 | 1.04 | 0.99 | 1.17 | 0.91 | +20.7 | -38.5 | 14/22 | +0.189 | +73 / 26 / +47 |
| **`R_B_pump_L24_twinK3`** | 1,190 | 1.78 | **63.0** | **1.11** | 1.03 | **1.21** | **1.01** | +36.9 | -32.9 | **15/22** | **+0.054** | **+120 / 34 / +86** |

**Conclusions (Phase 2 → Phase 3):**
1. **Track 2 (`Peer-Matched Short-Horizon Relative Dislocation`) decisively outperforms Track 1** (`+100..+120 bps` gross / `+76..+86 bps` net vs `+22..+28 bps` gross / `+4 bps` net) AND achieves clean BTC neutrality (`|BTCr| = 0.05–0.08`) using 2-leg exact BTC-beta hedge ratio `β = β_BTC(A) / β_BTC(B)` (which strictly beats `inv_vol`).
2. **Strong structural asymmetry:** `dump_fade` (`Long crashing coin A / Short peer B`) is negative even gross (`-1..-22 bps`, `PF = 0.89–0.94`). The genuine positive edge lives in **`pump_fade` (`Short overextended coin A / Long BTC-beta-matched correlated peer B`)** — still a 100% market-neutral 1-vs-1 pair (`BTCr = +0.06..+0.08`).
3. **1-vs-1 vs Peer-Twin (`K=3`):** Both achieve identical `PF = 1.11` and `+86 bps` net on Tier B; 1-vs-1 pays `23 bps` vs Peer-Twin's `34 bps`, making 1-vs-1 cleaner and more resilient under `36–40 bps` fee stress. We advance **1-vs-1** as primary and keep **Peer-Twin** as secondary verification in Phase 3.
