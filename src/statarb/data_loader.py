"""Panel data loader with strict LOCKBOX seal enforcement."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from statarb.ch import DATA_DIR

WARMUP_START_MS = int(datetime(2024, 7, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
DEV_START_MS = int(datetime(2024, 9, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
DEV_H2_START_MS = int(datetime(2025, 8, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
DEV_END_MS = int(datetime(2026, 7, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
LOCKBOX_START_MS = DEV_END_MS
LOCKBOX_END_MS = int(datetime(2026, 12, 3, 16, 0, tzinfo=timezone.utc).timestamp() * 1000)


@dataclass
class Panel1H:
    ts_ms: np.ndarray
    symbols: list[str]
    sym_to_idx: dict[str, int]
    bar_count: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    qv: np.ndarray
    tb_qv: np.ndarray
    trades: np.ndarray
    spot_close: np.ndarray
    spot_qv: np.ndarray
    spot_tb_qv: np.ndarray
    basis_last: np.ndarray
    basis_mean: np.ndarray
    oi_contracts: np.ndarray
    oi_value: np.ndarray
    ls_top_pos: np.ndarray
    ls_global_cnt: np.ndarray
    ls_taker: np.ndarray
    rolling_30d_daily_qv: np.ndarray
    in_tier_a: np.ndarray
    in_tier_b: np.ndarray
    dev_start_idx: int
    h2_start_idx: int
    split: str


@dataclass
class Panel5M:
    ts_ms: np.ndarray
    symbols: list[str]
    sym_to_idx: dict[str, int]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    qv: np.ndarray
    first_valid_5m: np.ndarray
    last_valid_5m: np.ndarray
    split: str


def load_panel_1h(
    split: Literal["dev", "full_lockbox"] = "dev",
    *,
    allow_lockbox: bool = False,
) -> Panel1H:
    """Load aligned 1h panel.

    By default (`split='dev'`), STRICTLY truncates all arrays at DEV_END_MS (2026-07-01 UTC)
    so Lockbox rows are physically inaccessible during research Phases 1-3.
    """
    if split == "full_lockbox" and not allow_lockbox:
        raise PermissionError("LOCKBOX is sealed! Pass allow_lockbox=True only in Phase 4 final evaluation.")

    p1 = DATA_DIR / "panels" / "1h"
    ts_ms = np.load(p1 / "ts_ms.npy")
    symbols = json.loads((p1 / "symbols.json").read_text())
    sym_to_idx = {s: i for i, s in enumerate(symbols)}

    end_i = int(np.searchsorted(ts_ms, DEV_END_MS)) if split == "dev" else len(ts_ms)
    ts_slice = ts_ms[:end_i]

    def _ld(name: str) -> np.ndarray:
        return np.load(p1 / f"{name}.npy")[:end_i]

    return Panel1H(
        ts_ms=ts_slice,
        symbols=symbols,
        sym_to_idx=sym_to_idx,
        bar_count=_ld("bar_count"),
        open=_ld("open"),
        high=_ld("high"),
        low=_ld("low"),
        close=_ld("close"),
        qv=_ld("qv"),
        tb_qv=_ld("tb_qv"),
        trades=_ld("trades"),
        spot_close=_ld("spot_close"),
        spot_qv=_ld("spot_qv"),
        spot_tb_qv=_ld("spot_tb_qv"),
        basis_last=_ld("basis_last"),
        basis_mean=_ld("basis_mean"),
        oi_contracts=_ld("oi_contracts"),
        oi_value=_ld("oi_value"),
        ls_top_pos=_ld("ls_top_pos"),
        ls_global_cnt=_ld("ls_global_cnt"),
        ls_taker=_ld("ls_taker"),
        rolling_30d_daily_qv=_ld("rolling_30d_daily_qv"),
        in_tier_a=_ld("in_tier_a"),
        in_tier_b=_ld("in_tier_b"),
        dev_start_idx=int(np.searchsorted(ts_slice, DEV_START_MS)),
        h2_start_idx=int(np.searchsorted(ts_slice, DEV_H2_START_MS)),
        split=split,
    )


def load_panel_5m(
    split: Literal["dev", "full_lockbox"] = "dev",
    *,
    allow_lockbox: bool = False,
    mmap: bool = True,
) -> Panel5M:
    """Load aligned 5m OHLC panel (memory-mapped by default for low RAM)."""
    if split == "full_lockbox" and not allow_lockbox:
        raise PermissionError("LOCKBOX is sealed! Pass allow_lockbox=True only in Phase 4 final evaluation.")

    p5 = DATA_DIR / "panels" / "5m"
    ts_ms = np.load(p5 / "ts_ms.npy")
    symbols = json.loads((p5 / "symbols.json").read_text())
    sym_to_idx = {s: i for i, s in enumerate(symbols)}

    end_i = int(np.searchsorted(ts_ms, DEV_END_MS)) if split == "dev" else len(ts_ms)
    mode = "r" if mmap else None

    def _ld(name: str) -> np.ndarray:
        return np.load(p5 / f"{name}.npy", mmap_mode=mode)[:end_i]

    last_v = np.load(p5 / "last_valid_5m.npy").copy()
    if split == "dev":
        last_v = np.minimum(last_v, end_i - 1)

    return Panel5M(
        ts_ms=ts_ms[:end_i],
        symbols=symbols,
        sym_to_idx=sym_to_idx,
        open=_ld("open"),
        high=_ld("high"),
        low=_ld("low"),
        close=_ld("close"),
        qv=_ld("qv"),
        first_valid_5m=np.load(p5 / "first_valid_5m.npy"),
        last_valid_5m=last_v,
        split=split,
    )


def load_funding_rates() -> pl.DataFrame:
    """Load historical Binance funding rates (2024-07..2026-09) for cost audit / proxy calibration."""
    return pl.read_parquet(DATA_DIR / "raw_monthly" / "funding_rate.parquet")
