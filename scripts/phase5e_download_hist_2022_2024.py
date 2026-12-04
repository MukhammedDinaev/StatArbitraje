"""Phase 5E: Download & Panelize Virgin Historical Blind Exam Data (2022-03-01 .. 2024-07-01 UTC).

Strictly identical methodology to Phase 0 (`scripts/phase0_download.py`):
  - Only pure crypto USDT perpetuals with active Binance spot (incl. 1000X -> X * 1000).
  - Excludes stablecoins/TradFi/quarterly contracts; PRESERVES ALL delisted coins (LUNA, FTT, SRM, etc.)
    with exact `last_valid_5m` for 50 bps delisting forced-close — ZERO survivorship bias!
  - Exact 5m OHLCV + 1h microstructure panels saved to `data/panels_hist/` (never /tmp, never touches
    existing `data/panels/`).
  - Downloads exact `binance.funding_rate` for `2023-01-01 .. 2024-07-01` (exact historical audit for
    18 of 26 months; May-Dec 2022 uses our calibrated causal basis proxy!).

Warmup: `2022-03-01 .. 2022-05-01` (2 months for causal 30d turnover, 21d beta, 30d momentum).
Blind Historical Exam (`HIST-LOCKBOX`): `2022-05-01 00:00 .. 2024-07-01 00:00 UTC` (26 months).
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import polars as pl

from statarb.ch import DATA_DIR, get_client
from statarb.metrics_slot import MIN5_MS

START_UTC = "2022-03-01 00:00:00"
END_UTC = "2024-07-01 00:00:00"
START_MS = int(datetime(2022, 3, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
END_MS = int(datetime(2024, 7, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)

EXCLUDE_SYMBOLS = {
    "USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "BUSDUSDT", "USDPUSDT", "USDEUSDT",
    "EURUSDT", "AEURUSDT", "PAXGUSDT", "XAUTUSDT", "XAUUSDT", "XAGUSDT",
    "USD1USDT", "BFUSDUSDT", "RLUSDUSDT", "DAIUSDT", "USTCUSDT", "EURIUSDT",
    "XUSDUSDT", "TRYUSDT", "BRLUSDT", "AUDUSDT", "GBPUSDT", "USDSUSDT",
    "WBTCUSDT", "BETHUSDT", "WBETHUSDT", "STETHUSDT", "WETHUSDT",
}

MONTHS = []
y, m = 2022, 3
while (y, m) <= (2024, 6):
    MONTHS.append(f"{y:04d}-{m:02d}")
    m += 1
    if m > 12:
        m = 1
        y += 1


def month_bounds(ym: str) -> tuple[str, str]:
    y, m = map(int, ym.split("-"))
    start = f"{y:04d}-{m:02d}-01 00:00:00"
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    end = f"{ny:04d}-{nm:02d}-01 00:00:00"
    return start, end


def _sql_in(syms: list[str]) -> str:
    return ",".join(f"'{s}'" for s in syms)


def main():
    client = get_client()
    raw_dir = DATA_DIR / "raw_hist_2022_2024"
    meta_dir = DATA_DIR / "meta"
    p5_dir = DATA_DIR / "panels_hist" / "5m"
    p1_dir = DATA_DIR / "panels_hist" / "1h"
    for d in (raw_dir, meta_dir, p5_dir, p1_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("[Phase 5E] Discovering causal crypto perp+spot superset (2022-03..2024-06)...", flush=True)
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
    cand["is_delisted"] = pd.to_datetime(cand["last_utc"], utc=True) < pd.Timestamp("2024-06-28", tz="UTC")
    cand.to_parquet(meta_dir / "universe_hist_2022_2024.parquet", index=False)

    suspicious = [s for s in cand["symbol"] if "USD" in s[:-4] or "EUR" in s or "XAU" in s]
    print(
        f"  Hist Candidates: {len(cand)} symbols | delisted before 2024-07: {int(cand['is_delisted'].sum())} "
        f"| 1000X: {int((cand['spot_mult'] > 1).sum())} | suspicious: {suspicious}",
        flush=True,
    )

    fut_syms = sorted(cand["symbol"].tolist())
    spot_syms = sorted(cand["spot_symbol"].unique().tolist())
    spot_to_perp = dict(zip(cand["spot_symbol"], cand["symbol"]))
    spot_to_mult = dict(zip(cand["spot_symbol"], cand["spot_mult"]))
    fut_in = _sql_in(fut_syms)
    spot_in = _sql_in(spot_syms)

    # 1. Futures 5m klines
    print(f"[Phase 5E] Downloading futures_klines ({len(MONTHS)} months)...", flush=True)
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
        df = pl.from_arrow(client.query_arrow(sql, settings={"max_execution_time": 180}))
        df.write_parquet(out, compression="zstd")
        print(f"  futures {ym}: {len(df):,} rows ({time.time()-t0:.1f}s)", flush=True)

    # 2. Spot 5m klines (for exact active-spot universe mask & basis-proxied funding for 2022)
    print(f"[Phase 5E] Downloading spot_klines ({len(MONTHS)} months)...", flush=True)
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
        df = (
            pl.from_arrow(client.query_arrow(sql, settings={"max_execution_time": 180}))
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

    # 3. Exact Historical Funding Rate (2023-01-01 .. 2024-07-01, strictly for funding audit)
    f_out = raw_dir / "funding_rate_2023_2024.parquet"
    if not (f_out.exists() and f_out.stat().st_size > 1000):
        t0 = time.time()
        print("[Phase 5E] Downloading funding_rate (2023-01..2024-07)...", flush=True)
        sql = f"""
        SELECT
            symbol,
            toInt64(toUnixTimestamp(calc_time)) * 1000 AS calc_ts_ms,
            anyLast(funding_interval_hours) AS funding_interval_hours,
            anyLast(funding_rate) AS funding_rate
        FROM binance.funding_rate
        WHERE calc_time >= '2023-01-01 00:00:00' AND calc_time < '{END_UTC}'
          AND symbol IN ({fut_in})
        GROUP BY symbol, calc_ts_ms
        ORDER BY symbol, calc_ts_ms
        """
        df = pl.from_arrow(client.query_arrow(sql, settings={"max_execution_time": 180}))
        df.write_parquet(f_out, compression="zstd")
        print(f"  funding_rate 2023-24: {len(df):,} rows ({time.time()-t0:.1f}s)", flush=True)

    # 4. Build aligned dense 5m & 1h panels in `data/panels_hist/`
    symbols = fut_syms
    n_sym = len(symbols)
    ts_5m = np.arange(START_MS, END_MS, MIN5_MS, dtype=np.int64)
    n_5m = len(ts_5m)
    assert n_5m % 12 == 0
    n_1h = n_5m // 12
    ts_1h = ts_5m[::12].copy()
    print(f"[Phase 5E] Building hist panels: 5m=({n_5m}, {n_sym}), 1h=({n_1h}, {n_sym})...", flush=True)

    f5_open = np.full((n_5m, n_sym), np.nan, dtype=np.float32)
    f5_high = np.full((n_5m, n_sym), np.nan, dtype=np.float32)
    f5_low = np.full((n_5m, n_sym), np.nan, dtype=np.float32)
    f5_close = np.full((n_5m, n_sym), np.nan, dtype=np.float32)
    f5_qv = np.full((n_5m, n_sym), np.nan, dtype=np.float32)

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

    sym_map_df = pl.DataFrame({"symbol": symbols, "sidx": np.arange(n_sym, dtype=np.int32)})
    for ym in MONTHS:
        df_f = (
            pl.read_parquet(raw_dir / f"futures_5m_{ym}.parquet")
            .with_columns(pl.col("symbol").cast(pl.String))
            .join(sym_map_df, on="symbol", how="inner")
            .filter((pl.col("ts_ms") >= START_MS) & (pl.col("ts_ms") < END_MS) & ((pl.col("ts_ms") - START_MS) % MIN5_MS == 0))
            .with_columns(((pl.col("ts_ms") - START_MS) // MIN5_MS).cast(pl.Int32).alias("tidx"))
        )
        tidx = df_f["tidx"].to_numpy(); sidx = df_f["sidx"].to_numpy()
        f5_open[tidx, sidx] = df_f["open"].to_numpy().astype(np.float32)
        f5_high[tidx, sidx] = df_f["high"].to_numpy().astype(np.float32)
        f5_low[tidx, sidx] = df_f["low"].to_numpy().astype(np.float32)
        f5_close[tidx, sidx] = df_f["close"].to_numpy().astype(np.float32)
        f5_qv[tidx, sidx] = df_f["quote_volume"].to_numpy().astype(np.float32)

        df_f1h = (
            df_f.with_columns((pl.col("tidx") // 12).alias("hidx"))
            .sort(["sidx", "tidx"]).group_by(["hidx", "sidx"])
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
        hi = df_f1h["hidx"].to_numpy(); si = df_f1h["sidx"].to_numpy()
        h1_cnt[hi, si] = df_f1h["cnt"].to_numpy()
        h1_open[hi, si] = df_f1h["open"].to_numpy().astype(np.float32)
        h1_high[hi, si] = df_f1h["high"].to_numpy().astype(np.float32)
        h1_low[hi, si] = df_f1h["low"].to_numpy().astype(np.float32)
        h1_close[hi, si] = df_f1h["close"].to_numpy().astype(np.float32)
        h1_qv[hi, si] = df_f1h["qv"].to_numpy().astype(np.float32)
        h1_tb_qv[hi, si] = df_f1h["tb_qv"].to_numpy().astype(np.float32)
        h1_trades[hi, si] = df_f1h["trades"].to_numpy().astype(np.float32)

        df_s = (
            pl.read_parquet(raw_dir / f"spot_5m_{ym}.parquet")
            .with_columns(pl.col("symbol").cast(pl.String))
            .join(sym_map_df, on="symbol", how="inner")
            .filter((pl.col("ts_ms") >= START_MS) & (pl.col("ts_ms") < END_MS) & ((pl.col("ts_ms") - START_MS) % MIN5_MS == 0))
            .with_columns(((pl.col("ts_ms") - START_MS) // MIN5_MS).cast(pl.Int32).alias("tidx"))
        )
        stidx = df_s["tidx"].to_numpy(); ssidx = df_s["sidx"].to_numpy()
        pclose_at_s = f5_close[stidx, ssidx].astype(np.float64)
        sclose_np = df_s["spot_close"].to_numpy().astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            b5 = np.where((sclose_np > 0) & np.isfinite(pclose_at_s), (pclose_at_s - sclose_np) / sclose_np, np.nan)
        df_s1h = (
            df_s.with_columns([pl.Series("basis_5m", b5), (pl.col("tidx") // 12).alias("hidx")])
            .sort(["sidx", "tidx"]).group_by(["hidx", "sidx"])
            .agg([
                pl.col("spot_close").last().alias("spot_close"),
                pl.col("spot_qv").sum().alias("spot_qv"),
                pl.col("spot_tb_qv").sum().alias("spot_tb_qv"),
                pl.col("basis_5m").drop_nans().mean().alias("basis_mean"),
            ])
        )
        hi = df_s1h["hidx"].to_numpy(); si = df_s1h["sidx"].to_numpy()
        h1_spot_close[hi, si] = df_s1h["spot_close"].to_numpy().astype(np.float32)
        h1_spot_qv[hi, si] = df_s1h["spot_qv"].to_numpy().astype(np.float32)
        h1_spot_tb_qv[hi, si] = df_s1h["spot_tb_qv"].to_numpy().astype(np.float32)
        h1_basis_mean[hi, si] = df_s1h["basis_mean"].to_numpy().astype(np.float32)

    # Exact first/last valid 5m bar per symbol
    valid_5m = np.isfinite(f5_close) & (f5_close > 0)
    first_valid_5m = np.full(n_sym, -1, dtype=np.int32)
    last_valid_5m = np.full(n_sym, -1, dtype=np.int32)
    for j in range(n_sym):
        nz = np.flatnonzero(valid_5m[:, j])
        if len(nz):
            first_valid_5m[j] = int(nz[0])
            last_valid_5m[j] = int(nz[-1])

    # Identical Phase 0 causal Tier A / Tier B calculation
    valid_1h = (h1_cnt == 12) & np.isfinite(h1_close) & (h1_close > 0)
    spot_ok_1h = np.isfinite(h1_spot_close) & (h1_spot_close > 0)
    qv_clean = np.where(np.isfinite(h1_qv), h1_qv.astype(np.float64), 0.0)
    cs_qv = np.vstack([np.zeros((1, n_sym)), np.cumsum(qv_clean, axis=0)])
    cs_ok = np.vstack([np.zeros((1, n_sym)), np.cumsum(valid_1h.astype(np.int32), axis=0)])
    cs_sp = np.vstack([np.zeros((1, n_sym)), np.cumsum(spot_ok_1h.astype(np.int32), axis=0)])
    idx = np.arange(n_1h); lo = np.maximum(0, idx - 719)
    win_qv = cs_qv[idx + 1] - cs_qv[lo]
    win_ok = cs_ok[idx + 1] - cs_ok[lo]
    win_sp = cs_sp[idx + 1] - cs_sp[lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        rolling_30d_daily_qv = np.where(win_ok >= 336, (win_qv / win_ok) * 24.0, 0.0).astype(np.float32)
    has_hist = (win_ok >= 336) & (win_sp >= 0.90 * win_ok) & valid_1h & spot_ok_1h
    in_tier_a = has_hist & (rolling_30d_daily_qv >= 25e6)
    in_tier_b = has_hist & (rolling_30d_daily_qv >= 10e6)
    with np.errstate(divide="ignore", invalid="ignore"):
        h1_basis_last = np.where(spot_ok_1h & valid_1h, (h1_close.astype(np.float64) - h1_spot_close.astype(np.float64)) / h1_spot_close.astype(np.float64), np.nan).astype(np.float32)

    # Save 5m panels
    np.save(p5_dir / "ts_ms.npy", ts_5m)
    (p5_dir / "symbols.json").write_text(json.dumps(symbols, indent=2))
    for nm, arr in [("open", f5_open), ("high", f5_high), ("low", f5_low), ("close", f5_close), ("qv", f5_qv),
                    ("first_valid_5m", first_valid_5m), ("last_valid_5m", last_valid_5m)]:
        np.save(p5_dir / f"{nm}.npy", arr)

    # Save 1h panels (metrics arrays filled NaN as XS-3P-MS does not use futures_metrics)
    nan_1h = np.full((n_1h, n_sym), np.nan, dtype=np.float32)
    np.save(p1_dir / "ts_ms.npy", ts_1h)
    (p1_dir / "symbols.json").write_text(json.dumps(symbols, indent=2))
    for nm, arr in [
        ("bar_count", h1_cnt), ("open", h1_open), ("high", h1_high), ("low", h1_low), ("close", h1_close),
        ("qv", h1_qv), ("tb_qv", h1_tb_qv), ("trades", h1_trades),
        ("spot_close", h1_spot_close), ("spot_qv", h1_spot_qv), ("spot_tb_qv", h1_spot_tb_qv),
        ("basis_last", h1_basis_last), ("basis_mean", h1_basis_mean),
        ("oi_contracts", nan_1h), ("oi_value", nan_1h), ("ls_top_pos", nan_1h), ("ls_global_cnt", nan_1h), ("ls_taker", nan_1h),
        ("rolling_30d_daily_qv", rolling_30d_daily_qv), ("in_tier_a", in_tier_a), ("in_tier_b", in_tier_b),
    ]:
        np.save(p1_dir / f"{nm}.npy", arr)

    exam_h = int(np.searchsorted(ts_1h, int(datetime(2022, 5, 1, tzinfo=timezone.utc).timestamp() * 1000)))
    tb = in_tier_b[exam_h:].sum(axis=1)
    ta = in_tier_a[exam_h:].sum(axis=1)
    delisted = [symbols[j] for j in range(n_sym) if 0 <= last_valid_5m[j] < n_5m - 288 and in_tier_b[:, j].any()]
    audit = {
        "n_symbols": n_sym, "n_5m": n_5m, "n_1h": n_1h, "start_utc": START_UTC, "end_utc": END_UTC,
        "tier_a_hist_22_24": {"min": int(ta.min()), "med": float(np.median(ta)), "max": int(ta.max())},
        "tier_b_hist_22_24": {"min": int(tb.min()), "med": float(np.median(tb)), "max": int(tb.max())},
        "delisted_in_tier_b_count": len(delisted), "delisted_sample": delisted[:25],
    }
    (meta_dir / "phase5e_hist_audit.json").write_text(json.dumps(audit, indent=2))
    print("\n=== PHASE 5E VIRGIN HIST-LOCKBOX (2022-03..2024-06) AUDIT ===")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
