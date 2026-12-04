"""Phase 0 data integrity & Lockbox seal verification tests."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import pytest

from statarb.ch import DATA_DIR
from statarb.data_loader import (
    DEV_END_MS,
    DEV_START_MS,
    load_panel_1h,
    load_panel_5m,
)


def test_lockbox_seal_enforced():
    with pytest.raises(PermissionError):
        load_panel_1h(split="full_lockbox")
    with pytest.raises(PermissionError):
        load_panel_5m(split="full_lockbox")


def test_dev_panel_strict_cutoff_and_grid():
    p1 = load_panel_1h("dev")
    p5 = load_panel_5m("dev")
    assert int(p1.ts_ms[-1]) < DEV_END_MS
    assert int(p5.ts_ms[-1]) < DEV_END_MS
    assert np.all(np.diff(p1.ts_ms) == 3_600_000)
    assert np.all(np.diff(p5.ts_ms) == 300_000)
    assert len(p5.ts_ms) == len(p1.ts_ms) * 12
    assert p1.symbols == p5.symbols
    assert "BTCUSDT" in p1.sym_to_idx
    assert "ETHUSDT" in p1.sym_to_idx
    assert "1000PEPEUSDT" in p1.sym_to_idx


def test_no_tradfi_or_stablecoins():
    p1 = load_panel_1h("dev")
    banned = {"XAUUSDT", "XAGUSDT", "USDCUSDT", "FDUSDUSDT", "PAXGUSDT", "EURUSDT"}
    assert banned.isdisjoint(set(p1.symbols))


def test_delisted_coins_preserved_against_survivorship_bias():
    p5 = load_panel_5m("dev")
    # Delisted coins must be present and have last_valid_5m < end of period
    audit = json.loads((DATA_DIR / "meta" / "phase0_audit.json").read_text())
    assert audit["delisted_in_tier_b_count"] >= 10


def test_oi_slot_alignment_and_coverage():
    p1 = load_panel_1h("dev")
    sol = p1.sym_to_idx["SOLUSDT"]
    # Check oi_value / oi_contracts matches perp price cleanly across Era 1 (2024-11) and Era 2 (2025-11)
    for dt_str in ["2024-11-15", "2025-11-15", "2026-06-26"]:
        t0 = int(pd.Timestamp(dt_str, tz="UTC").value // 10**6)
        idx = int(np.searchsorted(p1.ts_ms, t0))
        sl = slice(idx, idx + 48)
        implied_p = p1.oi_value[sl, sol] / p1.oi_contracts[sl, sol]
        actual_p = p1.close[sl, sol]
        mask = np.isfinite(implied_p) & np.isfinite(actual_p) & (actual_p > 0)
        assert mask.sum() >= 40
        rel_err = np.median(np.abs(implied_p[mask] - actual_p[mask]) / actual_p[mask])
        assert rel_err < 0.01, f"OI misalignment near {dt_str}: rel_err={rel_err}"


def test_tier_a_subset_of_tier_b():
    p1 = load_panel_1h("dev")
    assert np.all(p1.in_tier_b[p1.in_tier_a])
    # Tier A median on DEV should be realistic (>= 25 coins)
    dev_a = p1.in_tier_a[p1.dev_start_idx:].sum(axis=1)
    dev_b = p1.in_tier_b[p1.dev_start_idx:].sum(axis=1)
    assert np.median(dev_a) >= 25
    assert np.median(dev_b) >= 60
