"""Canonical timestamp alignment for binance.futures_metrics (verified against ml-short).

See /Users/dinaev.m/ml-short/src/ml_short/bars/metrics_slot.py:
- Outside [2025-04-20 00:00 UTC, 2026-06-24 00:00 UTC): table stores Binance Vision stamp
  (API stamp - 5m for OI / top L/S / global L/S).
- Inside [2025-04-20 00:00 UTC, 2026-06-24 00:00 UTC): table stores API stamp directly.
- Thus collector slot S for OI / top L/S / global L/S:
    oi_slot_ms = create_time_ms + (0 if CONV_API_FROM_MS <= create_time_ms < CONV_API_UNTIL_MS else 300_000)
- Taker L/S is always 1 bar earlier than OI slot:
    taker_slot_ms = oi_slot_ms - 300_000

Additionally, on 2026-10-15 11:00..15:25 UTC (1792062000000..1792077900000),
Binance Vision / ClickHouse OI had corrupted/zero readings; corrected REST snapshot is
stored in ~/ml_short_data/binance_corrected_20261015/oi_5m_20261015.parquet.
"""
from __future__ import annotations

import numpy as np

MIN5_MS = 300_000
CONV_API_FROM_MS = 1_745_107_200_000   # 2025-04-20 00:00:00 UTC
CONV_API_UNTIL_MS = 1_782_259_200_000  # 2026-06-24 00:00:00 UTC

OI_CORRUPT_START_MS = 1_792_062_000_000  # 2026-10-15 11:00:00 UTC
OI_CORRUPT_END_MS = 1_792_077_900_000    # 2026-10-15 15:25:00 UTC

SQL_OI_SLOT_EXPR = (
    "toUnixTimestamp64Milli(create_time_utc)"
    " + if(create_time_utc >= toDateTime('2025-04-20 00:00:00')"
    " AND create_time_utc < toDateTime('2026-06-24 00:00:00'), 0, 300000)"
)


def oi_slot_ms_vec(create_time_ms: np.ndarray) -> np.ndarray:
    """Vectorized mapping from create_time_utc (ms) to canonical 5m bar slot (ms)."""
    in_api = (create_time_ms >= CONV_API_FROM_MS) & (create_time_ms < CONV_API_UNTIL_MS)
    return create_time_ms + np.where(in_api, 0, MIN5_MS)


def taker_slot_ms_vec(create_time_ms: np.ndarray) -> np.ndarray:
    """Vectorized mapping from create_time_utc (ms) to canonical taker L/S slot (ms)."""
    return oi_slot_ms_vec(create_time_ms) - MIN5_MS
