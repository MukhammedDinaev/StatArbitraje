"""Recompute the frozen 1x CTA + 1x Carry research portfolio on DEV."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("STATARB_DATA_DIR", str(ROOT / "data" / "pm2-dev-v1"))

from phase12_portfolio_oos_exam import _daily_comp, _stats_from_daily
from statarb.carry_engine import frozen_carry_majors_config, run_spot_perp_carry_1h_sim
from statarb.ch import DATA_DIR
from statarb.cta_v2 import run_frozen_cta_v2_core
from statarb.data_loader import DEV_END_MS, WARMUP_START_MS, load_funding_rates, load_panel_1h, load_panel_5m
from statarb.microstructure import compute_micro_features
from statarb.simulator import _build_funding_lookup


def main():
    for freq, step in [("1h", 3_600_000), ("5m", 300_000)]:
        path = DATA_DIR / "panels" / freq / "ts_ms.npy"
        if not path.is_file():
            raise SystemExit("DEV inputs missing. Run python scripts/fetch_pm2_dev.py first.")
        ts = np.load(path, mmap_mode="r")
        if not np.array_equal(ts, np.arange(WARMUP_START_MS, DEV_END_MS, step, dtype=np.int64)):
            raise SystemExit(f"Expected the WARMUP + DEV snapshot in {path}")
    p1, p5 = load_panel_1h("dev"), load_panel_5m("dev")
    funding = load_funding_rates()
    if not funding.height or funding["calc_ts_ms"].min() < WARMUP_START_MS or funding["calc_ts_ms"].max() >= DEV_END_MS:
        raise SystemExit("Unexpected funding period")
    rates = _build_funding_lookup(funding, p1.symbols, p1.ts_ms)
    cta = run_frozen_cta_v2_core(p1, p5, compute_micro_features(p1), rates, compounded=True)
    carry = run_spot_perp_carry_1h_sim(p1, rates, frozen_carry_majors_config())
    cta_daily = _daily_comp(cta["eq_5m"], cta["ts_5m"])
    carry_daily = carry["daily_ret"]
    if not cta_daily.index.equals(carry_daily.index) or len(cta_daily) != 668:
        raise SystemExit("Expected the same 668 UTC dates for both sleeves")
    start = p1.dev_start_idx * 12
    j = p1.sym_to_idx["BTCUSDT"]
    btc = pd.Series(p5.close[start:, j].astype(np.float64), index=pd.to_datetime(cta["ts_5m"], unit="ms", utc=True))
    btc = btc.resample("1D").last()
    btc = btc / btc.shift().fillna(float(p5.open[start, j])) - 1
    pm2 = cta_daily + carry_daily
    series = {"CTA_L1_12b": cta_daily, "CARRY_32b": carry_daily, "PM_CTA1_CARRY1_32b": pm2}
    expected = json.loads((ROOT / "reference" / "phase12_portfolio_oos_exam.json").read_text())["eras"]["DEV_22m"]
    for name, daily in series.items():
        stats = _stats_from_daily(daily, btc)
        print(name, json.dumps(stats))
        if stats != expected[name]:
            raise SystemExit(f"Published rounded metrics differ for {name}: expected {expected[name]}")
    monthly = ((1 + pm2).groupby(pm2.index.strftime("%Y-%m")).prod() - 1) * 100
    ref = pd.read_csv(ROOT / "reference" / "pm2-dev-monthly.csv", index_col="month_utc").drop(index="DEV")
    if not monthly.index.equals(ref.index) or not np.allclose(monthly, ref["net_pct"], atol=1e-6, rtol=0):
        raise SystemExit("Monthly PM2 net returns differ from the reference")
    print("PASS: verified the three DEV summaries and all 22 monthly PM2 returns.")


if __name__ == "__main__":
    main()
