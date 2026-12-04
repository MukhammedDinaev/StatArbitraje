"""Phase 0: Download, clean, audit, and panelize 5m + 1h data from ClickHouse.

Stores everything locally under /Users/dinaev.m/StatArbitraje/data/ (never /tmp).
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from statarb.ch import DATA_DIR, ROOT, get_client
from statarb.metrics_slot import (
    MIN5_MS,
    OI_CORRUPT_END_MS,
    OI_CORRUPT_START_MS,
    SQL_OI_SLOT_EXPR,
)

START_UTC = "2024-07-01 00:00:00"
END_UTC = "2026-12-03 16:00:00"
START_MS = int(datetime(2024, 7, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
END_MS = int(datetime(2026, 12, 3, 16, 0, tzinfo=timezone.utc).timestamp() * 1000)

EXCLUDE_SYMBOLS = {
    "USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "BUSDUSDT", "USDPUSDT", "USDEUSDT",
    "EURUSDT", "AEURUSDT", "PAXGUSDT", "XAUTUSDT", "XAUUSDT", "XAGUSDT",
    "USD1USDT", "BFUSDUSDT", "RLUSDUSDT", "DAIUSDT", "USTCUSDT", "EURIUSDT",
    "XUSDUSDT", "TRYUSDT", "BRLUSDT", "AUDUSDT", "GBPUSDT", "USDSUSDT",
    "WBTCUSDT", "BETHUSDT", "WBETHUSDT", "STETHUSDT", "WETHUSDT",
}

CORRECTED_OI_PATH = Path("~/ml_short_data/binance_corrected_20261015/oi_5m_20261015.parquet").expanduser()

MONTHS = []
y, m = 2024, 7
while (y, m) <= (2026, 12):
    MONTHS.append(f"{y:04d}-{m:02d}")
    m += 1
    if m > 12:
        m = 1
        y += 1


def month_bounds(ym: str) -> tuple[str, str]:
    y, m = map(int, ym.split("-"))
    start = f"{y:04d}-{m:02d}-01 00:00:00"
    if ym == "2026-12":
        end = END_UTC
    else:
        ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
        end = f"{ny:04d}-{nm:02d}-01 00:00:00"
    return start, end


def build_universe_candidates(client) -> pd.DataFrame:
    meta_dir = DATA_DIR / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    out_pq = meta_dir / "universe_candidates.parquet"

    print("[Phase 0] Discovering candidate crypto perp+spot universe (2024-07..2026-12)...", flush=True)
    spot_df = client.query_df(f"""
        SELECT symbol, min(open_time_utc) AS spot_min, max(open_time_utc) AS spot_max
        FROM binance.spot_klines
        WHERE open_time_utc >= '{START_UTC}' AND open_time_utc < '{END_UTC}'
          AND endsWith(symbol, 'USDT')
        GROUP BY symbol
    """)
    spot_set = set(spot_df["symbol"].tolist())

    fut_m = client.query_df(f"""
        SELECT
            symbol,
            toYYYYMM(open_time_utc) AS ym,
            sum(quote_volume) / greatest(uniq(toDate(open_time_utc)), 1) AS avg_daily_qv,
            count() AS rows,
            min(open_time_utc) AS mn,
            max(open_time_utc) AS mx
        FROM binance.futures_klines
        WHERE open_time_utc >= '{START_UTC}' AND open_time_utc < '{END_UTC}'
          AND endsWith(symbol, 'USDT') AND position(symbol, '_') = 0
        GROUP BY symbol, ym
    """)

    def match_spot(sym: str):
        if sym in spot_set:
            return sym, 1.0
        for pref, mult in [("1000000", 1e6), ("1000", 1e3)]:
            if sym.startswith(pref):
                base = sym[len(pref):]
                if base in spot_set:
                    return base, mult
        return None, None

    per_sym = fut_m.groupby("symbol").agg(
        max_monthly_daily_qv=("avg_daily_qv", "max"),
        total_rows=("rows", "sum"),
        first_utc=("mn", "min"),
        last_utc=("mx", "max"),
    ).reset_index()

    matches = per_sym["symbol"].apply(match_spot)
    per_sym["spot_symbol"] = [x[0] for x in matches]
    per_sym["spot_mult"] = [x[1] for x in matches]

    cand = per_sym[
        per_sym["spot_symbol"].notna()
        & (~per_sym["symbol"].isin(EXCLUDE_SYMBOLS))
        & (per_sym["max_monthly_daily_qv"] >= 5e6)
    ].sort_values("symbol").reset_index(drop=True)

    cand["is_delisted"] = pd.to_datetime(cand["last_utc"], utc=True) < pd.Timestamp("2026-12-01", tz="UTC")
    cand.to_parquet(out_pq, index=False)

    suspicious = [s for s in cand["symbol"] if "USD" in s[:-4] or "EUR" in s or "XAU" in s]
    print(
        f"  Candidates: {len(cand)} symbols | delisted: {int(cand['is_delisted'].sum())} "
        f"| 1000X: {int((cand['spot_mult'] > 1).sum())} | suspicious names: {suspicious}",
        flush=True,
    )
    return cand


def _sql_in(syms: list[str]) -> str:
    return ",".join(f"'{s}'" for s in syms)


def download_monthly_raw(client, cand: pd.DataFrame) -> None:
    raw_dir = DATA_DIR / "raw_monthly"
    raw_dir.mkdir(parents=True, exist_ok=True)

    fut_syms = sorted(cand["symbol"].tolist())
    spot_syms = sorted(cand["spot_symbol"].unique().tolist())
    spot_to_perp = dict(zip(cand["spot_symbol"], cand["symbol"]))
    spot_to_mult = dict(zip(cand["spot_symbol"], cand["spot_mult"]))

    fut_in = _sql_in(fut_syms)
    spot_in = _sql_in(spot_syms)

    # 1. Futures 5m klines
    print("[Phase 0] Downloading futures_klines (29 months)...", flush=True)
    for ym in MONTHS:
        out = raw_dir / f"futures_5m_{ym}.parquet"
        if out.exists() and out.stat().st_size > 1000:
            continue
        t0 = time.time()
        s_utc, e_utc = month_bounds(ym)
        sql = f"""
        SELECT
            symbol,
            toInt64(toUnixTimestamp64Milli(open_time_utc)) AS ts_ms,
            argMax(open, updated_at) AS open,
            argMax(high, updated_at) AS high,
            argMax(low, updated_at) AS low,
            argMax(close, updated_at) AS close,
            argMax(quote_volume, updated_at) AS quote_volume,
            argMax(taker_buy_quote_vol, updated_at) AS taker_buy_quote_vol,
            argMax(trades_count, updated_at) AS trades_count
        FROM binance.futures_klines
        WHERE open_time_utc >= '{s_utc}' AND open_time_utc < '{e_utc}'
          AND symbol IN ({fut_in})
        GROUP BY symbol, ts_ms
        ORDER BY symbol, ts_ms
        """
        tbl = client.query_arrow(sql, settings={"max_execution_time": 180})
        df = pl.from_arrow(tbl)
        df.write_parquet(out, compression="zstd")
        print(f"  futures {ym}: {len(df):,} rows ({time.time()-t0:.1f}s)", flush=True)

    # 2. Spot 5m klines (mapped to perp symbol + spot_mult)
    print("[Phase 0] Downloading spot_klines (29 months)...", flush=True)
    map_df = pl.DataFrame({
        "spot_symbol": list(spot_to_perp.keys()),
        "symbol": list(spot_to_perp.values()),
        "spot_mult": [float(spot_to_mult[k]) for k in spot_to_perp.keys()],
    })
    for ym in MONTHS:
        out = raw_dir / f"spot_5m_{ym}.parquet"
        if out.exists() and out.stat().st_size > 1000:
            continue
        t0 = time.time()
        s_utc, e_utc = month_bounds(ym)
        sql = f"""
        SELECT
            symbol AS spot_symbol,
            toInt64(toUnixTimestamp64Milli(open_time_utc)) AS ts_ms,
            argMax(open, quote_volume) AS spot_open,
            argMax(close, quote_volume) AS spot_close,
            max(quote_volume) AS spot_qv,
            argMax(taker_buy_quote_vol, quote_volume) AS spot_tb_qv
        FROM binance.spot_klines
        WHERE open_time_utc >= '{s_utc}' AND open_time_utc < '{e_utc}'
          AND symbol IN ({spot_in})
        GROUP BY spot_symbol, ts_ms
        ORDER BY spot_symbol, ts_ms
        """
        tbl = client.query_arrow(sql, settings={"max_execution_time": 180})
        df = (
            pl.from_arrow(tbl)
            .with_columns(pl.col("spot_symbol").cast(pl.String))
            .join(map_df, on="spot_symbol", how="inner")
            .with_columns([
                (pl.col("spot_open") * pl.col("spot_mult")).alias("spot_open"),
                (pl.col("spot_close") * pl.col("spot_mult")).alias("spot_close"),
            ])
            .select(["symbol", "ts_ms", "spot_open", "spot_close", "spot_qv", "spot_tb_qv"])
            .sort(["symbol", "ts_ms"])
        )
        df.write_parquet(out, compression="zstd")
        print(f"  spot    {ym}: {len(df):,} rows ({time.time()-t0:.1f}s)", flush=True)

    # 3. Futures 5m metrics (with canonical oi_slot_ms & taker_slot_ms)
    print("[Phase 0] Downloading futures_metrics (29 months, canonical slot alignment)...", flush=True)
    for ym in MONTHS:
        out = raw_dir / f"metrics_5m_{ym}.parquet"
        if out.exists() and out.stat().st_size > 1000:
            continue
        t0 = time.time()
        s_utc, e_utc = month_bounds(ym)
        # Pad query window by ±5m so boundary slots after shifting aren't clipped
        sql = f"""
        WITH base AS (
            SELECT
                symbol,
                toInt64({SQL_OI_SLOT_EXPR}) AS oi_ts_ms,
                argMaxIf(sum_open_interest, updated_at, sum_open_interest > 0) AS oi_contracts,
                argMaxIf(sum_open_interest_value, updated_at, sum_open_interest_value > 0) AS oi_value,
                argMaxIf(sum_toptrader_long_short_ratio, updated_at, sum_toptrader_long_short_ratio > 0) AS ls_top_pos,
                argMaxIf(count_long_short_ratio, updated_at, count_long_short_ratio > 0) AS ls_global_cnt,
                argMaxIf(sum_taker_long_short_vol_ratio, updated_at, sum_taker_long_short_vol_ratio > 0) AS ls_taker_raw
            FROM binance.futures_metrics
            WHERE create_time_utc >= toDateTime('{s_utc}') - INTERVAL 10 MINUTE
              AND create_time_utc <  toDateTime('{e_utc}') + INTERVAL 10 MINUTE
              AND symbol IN ({fut_in})
            GROUP BY symbol, oi_ts_ms
        )
        SELECT symbol, oi_ts_ms, oi_contracts, oi_value, ls_top_pos, ls_global_cnt, ls_taker_raw
        FROM base
        ORDER BY symbol, oi_ts_ms
        """
        tbl = client.query_arrow(sql, settings={"max_execution_time": 180})
        raw_m = pl.from_arrow(tbl).with_columns(pl.col("symbol").cast(pl.String))

        s_ms = int(pd.Timestamp(s_utc, tz="UTC").value // 10**6)
        e_ms = int(pd.Timestamp(e_utc, tz="UTC").value // 10**6)

        oi_part = (
            raw_m.select(["symbol", pl.col("oi_ts_ms").alias("ts_ms"),
                          "oi_contracts", "oi_value", "ls_top_pos", "ls_global_cnt"])
            .filter((pl.col("ts_ms") >= s_ms) & (pl.col("ts_ms") < e_ms))
        )
        taker_part = (
            raw_m.select(["symbol", (pl.col("oi_ts_ms") - MIN5_MS).alias("ts_ms"),
                          pl.col("ls_taker_raw").alias("ls_taker")])
            .filter((pl.col("ts_ms") >= s_ms) & (pl.col("ts_ms") < e_ms))
        )
        df = (
            oi_part.join(taker_part, on=["symbol", "ts_ms"], how="full", coalesce=True)
            .sort(["symbol", "ts_ms"])
        )

        # Patch 2026-10-15 11:00..15:25 UTC corrupted OI using verified REST snapshot
        if ym == "2026-10" and CORRECTED_OI_PATH.exists():
            patch = pl.read_parquet(CORRECTED_OI_PATH).rename({
                "timestamp_ms": "ts_ms",
                "sum_open_interest": "oi_contracts_fix",
                "sum_open_interest_value": "oi_value_fix",
            }).with_columns(pl.col("symbol").cast(pl.String))
            # Verify parity on 5 major coins outside corrupt window (02:00..09:55 UTC)
            chk_start = int(pd.Timestamp("2026-10-15 02:00:00", tz="UTC").value // 10**6)
            chk_end = int(pd.Timestamp("2026-10-15 10:00:00", tz="UTC").value // 10**6)
            chk = (
                df.filter(
                    pl.col("symbol").is_in(["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"])
                    & (pl.col("ts_ms") >= chk_start) & (pl.col("ts_ms") < chk_end)
                )
                .join(patch, on=["symbol", "ts_ms"], how="inner")
                .with_columns(((pl.col("oi_contracts") - pl.col("oi_contracts_fix")).abs() / pl.col("oi_contracts_fix")).alias("rel_err"))
            )
            med_err = float(chk["rel_err"].median()) if len(chk) else 1.0
            print(f"  [2026-10-15 OI patch parity check] n={len(chk)}, median rel_err={med_err:.6f}", flush=True)
            assert med_err < 0.005, f"OI patch slot mismatch! med_err={med_err}"

            patch_win = patch.filter((pl.col("ts_ms") >= OI_CORRUPT_START_MS) & (pl.col("ts_ms") <= OI_CORRUPT_END_MS))
            df = (
                df.join(patch_win, on=["symbol", "ts_ms"], how="left")
                .with_columns([
                    pl.when(pl.col("oi_contracts_fix").is_not_null())
                      .then(pl.col("oi_contracts_fix")).otherwise(pl.col("oi_contracts")).alias("oi_contracts"),
                    pl.when(pl.col("oi_value_fix").is_not_null())
                      .then(pl.col("oi_value_fix")).otherwise(pl.col("oi_value")).alias("oi_value"),
                ])
                .drop(["oi_contracts_fix", "oi_value_fix"])
            )
            print(f"  [2026-10-15 OI patch applied] rows patched in window 11:00..15:25 UTC", flush=True)

        df.write_parquet(out, compression="zstd")
        print(f"  metrics {ym}: {len(df):,} rows ({time.time()-t0:.1f}s)", flush=True)

    # 4. Funding rate (audit & proxy calibration only, 2024-07..2026-10)
    f_out = raw_dir / "funding_rate.parquet"
    if not (f_out.exists() and f_out.stat().st_size > 1000):
        t0 = time.time()
        print("[Phase 0] Downloading funding_rate (for audit & basis-proxy calibration)...", flush=True)
        sql = f"""
        SELECT
            symbol,
            toInt64(toUnixTimestamp(calc_time)) * 1000 AS calc_ts_ms,
            anyLast(funding_interval_hours) AS funding_interval_hours,
            anyLast(funding_rate) AS funding_rate
        FROM binance.funding_rate
        WHERE calc_time >= '{START_UTC}' AND calc_time < '2026-10-01 00:00:00'
          AND symbol IN ({fut_in})
        GROUP BY symbol, calc_ts_ms
        ORDER BY symbol, calc_ts_ms
        """
        tbl = client.query_arrow(sql, settings={"max_execution_time": 180})
        df = pl.from_arrow(tbl)
        df.write_parquet(f_out, compression="zstd")
        print(f"  funding_rate: {len(df):,} rows ({time.time()-t0:.1f}s)", flush=True)


def build_panels(cand: pd.DataFrame) -> dict:
    raw_dir = DATA_DIR / "raw_monthly"
    p5_dir = DATA_DIR / "panels" / "5m"
    p1_dir = DATA_DIR / "panels" / "1h"
    p5_dir.mkdir(parents=True, exist_ok=True)
    p1_dir.mkdir(parents=True, exist_ok=True)

    symbols = sorted(cand["symbol"].tolist())
    sym_to_idx = {s: i for i, s in enumerate(symbols)}
    n_sym = len(symbols)

    ts_5m = np.arange(START_MS, END_MS, MIN5_MS, dtype=np.int64)
    n_5m = len(ts_5m)
    assert n_5m % 12 == 0, f"n_5m={n_5m} not divisible by 12"
    n_1h = n_5m // 12
    ts_1h = ts_5m[::12].copy()

    print(f"[Phase 0] Building aligned dense panels: 5m=({n_5m}, {n_sym}), 1h=({n_1h}, {n_sym})...", flush=True)
    t0 = time.time()

    # Allocate 5m OHLC + qv arrays (float32, ~450 MB each -> ~2.25 GB peak, comfortably fits 16 GB RAM)
    f5_open = np.full((n_5m, n_sym), np.nan, dtype=np.float32)
    f5_high = np.full((n_5m, n_sym), np.nan, dtype=np.float32)
    f5_low = np.full((n_5m, n_sym), np.nan, dtype=np.float32)
    f5_close = np.full((n_5m, n_sym), np.nan, dtype=np.float32)
    f5_qv = np.full((n_5m, n_sym), np.nan, dtype=np.float32)

    # Allocate 1h full microstructure arrays (float32, ~37 MB each)
    h1_cnt = np.zeros((n_1h, n_sym), dtype=np.uint8)
    h1_open = np.full((n_1h, n_sym), np.nan, dtype=np.float32)
    h1_high = np.full((n_1h, n_sym), np.nan, dtype=np.float32)
    h1_low = np.full((n_1h, n_sym), np.nan, dtype=np.float32)
    h1_close = np.full((n_1h, n_sym), np.nan, dtype=np.float32)
    h1_qv = np.full((n_1h, n_sym), np.nan, dtype=np.float32)
    h1_tb_qv = np.full((n_1h, n_sym), np.nan, dtype=np.float32)
    h1_trades = np.full((n_1h, n_sym), np.nan, dtype=np.float32)

    h1_spot_close = np.full((n_1h, n_sym), np.nan, dtype=np.float32)
    h1_spot_qv = np.full((n_1h, n_sym), np.nan, dtype=np.float32)
    h1_spot_tb_qv = np.full((n_1h, n_sym), np.nan, dtype=np.float32)
    h1_basis_mean = np.full((n_1h, n_sym), np.nan, dtype=np.float32)

    h1_oi_c = np.full((n_1h, n_sym), np.nan, dtype=np.float32)
    h1_oi_val = np.full((n_1h, n_sym), np.nan, dtype=np.float32)
    h1_ls_top = np.full((n_1h, n_sym), np.nan, dtype=np.float32)
    h1_ls_glob = np.full((n_1h, n_sym), np.nan, dtype=np.float32)
    h1_ls_taker = np.full((n_1h, n_sym), np.nan, dtype=np.float32)

    sym_map_df = pl.DataFrame({"symbol": symbols, "sidx": np.arange(n_sym, dtype=np.int32)})

    for ym in MONTHS:
        # Futures 5m -> 5m arrays + 1h aggregation
        df_f = (
            pl.read_parquet(raw_dir / f"futures_5m_{ym}.parquet")
            .with_columns(pl.col("symbol").cast(pl.String))
            .join(sym_map_df, on="symbol", how="inner")
            .filter((pl.col("ts_ms") >= START_MS) & (pl.col("ts_ms") < END_MS) & ((pl.col("ts_ms") - START_MS) % MIN5_MS == 0))
            .with_columns(((pl.col("ts_ms") - START_MS) // MIN5_MS).cast(pl.Int32).alias("tidx"))
        )
        tidx = df_f["tidx"].to_numpy()
        sidx = df_f["sidx"].to_numpy()
        f5_open[tidx, sidx] = df_f["open"].to_numpy().astype(np.float32)
        f5_high[tidx, sidx] = df_f["high"].to_numpy().astype(np.float32)
        f5_low[tidx, sidx] = df_f["low"].to_numpy().astype(np.float32)
        f5_close[tidx, sidx] = df_f["close"].to_numpy().astype(np.float32)
        f5_qv[tidx, sidx] = df_f["quote_volume"].to_numpy().astype(np.float32)

        # Exact 1h aggregation from sorted 5m bars
        df_f1h = (
            df_f.with_columns((pl.col("tidx") // 12).alias("hidx"))
            .sort(["sidx", "tidx"])
            .group_by(["hidx", "sidx"])
            .agg([
                pl.len().cast(pl.UInt8).alias("cnt"),
                pl.col("open").first().alias("open"),
                pl.col("high").max().alias("high"),
                pl.col("low").min().alias("low"),
                pl.col("close").last().alias("close"),
                pl.col("quote_volume").sum().alias("qv"),
                pl.col("taker_buy_quote_vol").sum().alias("tb_qv"),
                pl.col("trades_count").sum().alias("trades"),
            ])
        )
        hi = df_f1h["hidx"].to_numpy()
        si = df_f1h["sidx"].to_numpy()
        h1_cnt[hi, si] = df_f1h["cnt"].to_numpy()
        h1_open[hi, si] = df_f1h["open"].to_numpy().astype(np.float32)
        h1_high[hi, si] = df_f1h["high"].to_numpy().astype(np.float32)
        h1_low[hi, si] = df_f1h["low"].to_numpy().astype(np.float32)
        h1_close[hi, si] = df_f1h["close"].to_numpy().astype(np.float32)
        h1_qv[hi, si] = df_f1h["qv"].to_numpy().astype(np.float32)
        h1_tb_qv[hi, si] = df_f1h["tb_qv"].to_numpy().astype(np.float32)
        h1_trades[hi, si] = df_f1h["trades"].to_numpy().astype(np.float32)

        # Spot 5m -> 1h aggregation + exact 5m-averaged basis
        df_s = (
            pl.read_parquet(raw_dir / f"spot_5m_{ym}.parquet")
            .with_columns(pl.col("symbol").cast(pl.String))
            .join(sym_map_df, on="symbol", how="inner")
            .filter((pl.col("ts_ms") >= START_MS) & (pl.col("ts_ms") < END_MS) & ((pl.col("ts_ms") - START_MS) % MIN5_MS == 0))
            .with_columns(((pl.col("ts_ms") - START_MS) // MIN5_MS).cast(pl.Int32).alias("tidx"))
        )
        # Compute 5m basis using already-loaded f5_close
        stidx = df_s["tidx"].to_numpy()
        ssidx = df_s["sidx"].to_numpy()
        pclose_at_s = f5_close[stidx, ssidx].astype(np.float64)
        sclose_np = df_s["spot_close"].to_numpy().astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            b5 = np.where((sclose_np > 0) & np.isfinite(pclose_at_s), (pclose_at_s - sclose_np) / sclose_np, np.nan)
        df_s = df_s.with_columns(pl.Series("basis_5m", b5))

        df_s1h = (
            df_s.with_columns((pl.col("tidx") // 12).alias("hidx"))
            .sort(["sidx", "tidx"])
            .group_by(["hidx", "sidx"])
            .agg([
                pl.col("spot_close").last().alias("spot_close"),
                pl.col("spot_qv").sum().alias("spot_qv"),
                pl.col("spot_tb_qv").sum().alias("spot_tb_qv"),
                pl.col("basis_5m").drop_nans().mean().alias("basis_mean"),
            ])
        )
        hi = df_s1h["hidx"].to_numpy()
        si = df_s1h["sidx"].to_numpy()
        h1_spot_close[hi, si] = df_s1h["spot_close"].to_numpy().astype(np.float32)
        h1_spot_qv[hi, si] = df_s1h["spot_qv"].to_numpy().astype(np.float32)
        h1_spot_tb_qv[hi, si] = df_s1h["spot_tb_qv"].to_numpy().astype(np.float32)
        h1_basis_mean[hi, si] = df_s1h["basis_mean"].to_numpy().astype(np.float32)

        # Metrics 5m -> 1h last valid non-zero snapshot inside [H, H+55m] (strictly causal!)
        df_m = (
            pl.read_parquet(raw_dir / f"metrics_5m_{ym}.parquet")
            .with_columns(pl.col("symbol").cast(pl.String))
            .join(sym_map_df, on="symbol", how="inner")
            .filter((pl.col("ts_ms") >= START_MS) & (pl.col("ts_ms") < END_MS) & ((pl.col("ts_ms") - START_MS) % MIN5_MS == 0))
            .with_columns([
                ((pl.col("ts_ms") - START_MS) // MIN5_MS).cast(pl.Int32).alias("tidx"),
                pl.when(pl.col("oi_contracts") > 0).then(pl.col("oi_contracts")).otherwise(None).alias("oi_contracts"),
                pl.when(pl.col("oi_value") > 0).then(pl.col("oi_value")).otherwise(None).alias("oi_value"),
                pl.when(pl.col("ls_top_pos") > 0).then(pl.col("ls_top_pos")).otherwise(None).alias("ls_top_pos"),
                pl.when(pl.col("ls_global_cnt") > 0).then(pl.col("ls_global_cnt")).otherwise(None).alias("ls_global_cnt"),
                pl.when(pl.col("ls_taker") > 0).then(pl.col("ls_taker")).otherwise(None).alias("ls_taker"),
            ])
        )
        df_m1h = (
            df_m.with_columns((pl.col("tidx") // 12).alias("hidx"))
            .sort(["sidx", "tidx"])
            .group_by(["hidx", "sidx"])
            .agg([
                pl.col("oi_contracts").drop_nulls().last().alias("oi_contracts"),
                pl.col("oi_value").drop_nulls().last().alias("oi_value"),
                pl.col("ls_top_pos").drop_nulls().last().alias("ls_top_pos"),
                pl.col("ls_global_cnt").drop_nulls().last().alias("ls_global_cnt"),
                pl.col("ls_taker").drop_nulls().last().alias("ls_taker"),
            ])
        )
        hi = df_m1h["hidx"].to_numpy()
        si = df_m1h["sidx"].to_numpy()
        h1_oi_c[hi, si] = df_m1h["oi_contracts"].to_numpy().astype(np.float32)
        h1_oi_val[hi, si] = df_m1h["oi_value"].to_numpy().astype(np.float32)
        h1_ls_top[hi, si] = df_m1h["ls_top_pos"].to_numpy().astype(np.float32)
        h1_ls_glob[hi, si] = df_m1h["ls_global_cnt"].to_numpy().astype(np.float32)
        h1_ls_taker[hi, si] = df_m1h["ls_taker"].to_numpy().astype(np.float32)

    print(f"  Loaded & aggregated all 29 months in {time.time()-t0:.1f}s. Computing causal liquidity tiers...", flush=True)

    # Save 5m panels
    np.save(p5_dir / "ts_ms.npy", ts_5m)
    (p5_dir / "symbols.json").write_text(json.dumps(symbols, indent=2))
    np.save(p5_dir / "open.npy", f5_open)
    np.save(p5_dir / "high.npy", f5_high)
    np.save(p5_dir / "low.npy", f5_low)
    np.save(p5_dir / "close.npy", f5_close)
    np.save(p5_dir / "qv.npy", f5_qv)

    # Compute exact first/last valid 5m bar per symbol (for delisting handling!)
    valid_5m = np.isfinite(f5_close) & (f5_close > 0)
    first_valid_5m = np.full(n_sym, -1, dtype=np.int32)
    last_valid_5m = np.full(n_sym, -1, dtype=np.int32)
    for j in range(n_sym):
        nz = np.flatnonzero(valid_5m[:, j])
        if len(nz):
            first_valid_5m[j] = int(nz[0])
            last_valid_5m[j] = int(nz[-1])
    np.save(p5_dir / "first_valid_5m.npy", first_valid_5m)
    np.save(p5_dir / "last_valid_5m.npy", last_valid_5m)

    # Compute strictly causal 30-day (720h) rolling average daily turnover & history count on 1h grid
    valid_1h = (h1_cnt == 12) & np.isfinite(h1_close) & (h1_close > 0)
    spot_ok_1h = np.isfinite(h1_spot_close) & (h1_spot_close > 0)

    qv_clean = np.where(np.isfinite(h1_qv), h1_qv.astype(np.float64), 0.0)
    cs_qv = np.vstack([np.zeros((1, n_sym)), np.cumsum(qv_clean, axis=0)])
    cs_ok = np.vstack([np.zeros((1, n_sym)), np.cumsum(valid_1h.astype(np.int32), axis=0)])
    cs_sp = np.vstack([np.zeros((1, n_sym)), np.cumsum(spot_ok_1h.astype(np.int32), axis=0)])

    W = 720  # 30 days
    idx = np.arange(n_1h)
    lo = np.maximum(0, idx - W + 1)
    win_qv = cs_qv[idx + 1] - cs_qv[lo]
    win_ok = cs_ok[idx + 1] - cs_ok[lo]
    win_sp = cs_sp[idx + 1] - cs_sp[lo]

    # Daily average turnover over valid hours in trailing 30d window: (sum_qv / ok_hours) * 24
    with np.errstate(divide="ignore", invalid="ignore"):
        rolling_30d_daily_qv = np.where(win_ok >= 336, (win_qv / win_ok) * 24.0, 0.0).astype(np.float32)

    # Causal eligibility at hour H:
    # - at least 336 complete hours (14d) in trailing 30d window
    # - >= 90% spot coverage over trailing 30d AND valid perp + spot on current hour H
    has_hist = (win_ok >= 336) & (win_sp >= 0.90 * win_ok) & valid_1h & spot_ok_1h
    in_tier_a = has_hist & (rolling_30d_daily_qv >= 25e6)
    in_tier_b = has_hist & (rolling_30d_daily_qv >= 10e6)

    with np.errstate(divide="ignore", invalid="ignore"):
        h1_basis_last = np.where(
            spot_ok_1h & valid_1h,
            (h1_close.astype(np.float64) - h1_spot_close.astype(np.float64)) / h1_spot_close.astype(np.float64),
            np.nan,
        ).astype(np.float32)

    # Save 1h panels
    np.save(p1_dir / "ts_ms.npy", ts_1h)
    (p1_dir / "symbols.json").write_text(json.dumps(symbols, indent=2))
    for name, arr in [
        ("bar_count", h1_cnt),
        ("open", h1_open),
        ("high", h1_high),
        ("low", h1_low),
        ("close", h1_close),
        ("qv", h1_qv),
        ("tb_qv", h1_tb_qv),
        ("trades", h1_trades),
        ("spot_close", h1_spot_close),
        ("spot_qv", h1_spot_qv),
        ("spot_tb_qv", h1_spot_tb_qv),
        ("basis_last", h1_basis_last),
        ("basis_mean", h1_basis_mean),
        ("oi_contracts", h1_oi_c),
        ("oi_value", h1_oi_val),
        ("ls_top_pos", h1_ls_top),
        ("ls_global_cnt", h1_ls_glob),
        ("ls_taker", h1_ls_taker),
        ("rolling_30d_daily_qv", rolling_30d_daily_qv),
        ("in_tier_a", in_tier_a),
        ("in_tier_b", in_tier_b),
    ]:
        np.save(p1_dir / f"{name}.npy", arr)

    # Audit summary (strictly descriptive metadata — no strategy metrics on Lockbox!)
    dev_start_h = int(np.searchsorted(ts_1h, int(datetime(2024, 9, 1, tzinfo=timezone.utc).timestamp() * 1000)))
    dev_end_h = int(np.searchsorted(ts_1h, int(datetime(2026, 7, 1, tzinfo=timezone.utc).timestamp() * 1000)))

    tier_a_dev = in_tier_a[dev_start_h:dev_end_h].sum(axis=1)
    tier_b_dev = in_tier_b[dev_start_h:dev_end_h].sum(axis=1)
    tier_a_lb = in_tier_a[dev_end_h:].sum(axis=1)
    tier_b_lb = in_tier_b[dev_end_h:].sum(axis=1)

    # Verify OI coverage on DEV Tier B active cells
    active_b_dev = in_tier_b[dev_start_h:dev_end_h]
    oi_cov_dev = float(np.isfinite(h1_oi_c[dev_start_h:dev_end_h][active_b_dev]).mean())
    ls_top_cov_dev = float(np.isfinite(h1_ls_top[dev_start_h:dev_end_h][active_b_dev]).mean())
    ls_glob_cov_dev = float(np.isfinite(h1_ls_glob[dev_start_h:dev_end_h][active_b_dev]).mean())
    ls_taker_cov_dev = float(np.isfinite(h1_ls_taker[dev_start_h:dev_end_h][active_b_dev]).mean())

    # Delisted coins that were active in Tier B during DEV or Lockbox
    delisted_syms = [
        symbols[j] for j in range(n_sym)
        if last_valid_5m[j] >= 0 and last_valid_5m[j] < n_5m - 288 and in_tier_b[:, j].any()
    ]

    audit = {
        "n_symbols_superset": n_sym,
        "n_5m_bars": n_5m,
        "n_1h_bars": n_1h,
        "start_utc": START_UTC,
        "end_utc": END_UTC,
        "dev_h_range": [dev_start_h, dev_end_h],
        "tier_a_dev_count": {"min": int(tier_a_dev.min()), "median": float(np.median(tier_a_dev)), "max": int(tier_a_dev.max())},
        "tier_b_dev_count": {"min": int(tier_b_dev.min()), "median": float(np.median(tier_b_dev)), "max": int(tier_b_dev.max())},
        "tier_a_lb_count": {"min": int(tier_a_lb.min()), "median": float(np.median(tier_a_lb)), "max": int(tier_a_lb.max())},
        "tier_b_lb_count": {"min": int(tier_b_lb.min()), "median": float(np.median(tier_b_lb)), "max": int(tier_b_lb.max())},
        "dev_tier_b_coverage": {
            "oi_contracts": round(oi_cov_dev, 5),
            "ls_top_pos": round(ls_top_cov_dev, 5),
            "ls_global_cnt": round(ls_glob_cov_dev, 5),
            "ls_taker": round(ls_taker_cov_dev, 5),
        },
        "delisted_in_tier_b_count": len(delisted_syms),
        "delisted_in_tier_b_sample": delisted_syms[:25],
    }
    (DATA_DIR / "meta" / "phase0_audit.json").write_text(json.dumps(audit, indent=2))
    print("\n=== PHASE 0 AUDIT SUMMARY ===")
    print(json.dumps(audit, indent=2))
    return audit


def main():
    c = get_client()
    cand = build_universe_candidates(c)
    download_monthly_raw(c, cand)
    build_panels(cand)
    print("[Phase 0] COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
