"""Monthly features, each computed as it could have been on that month-end.

For decision day D (last business day of a month):

- DSGE readings: the Kalman smoother on the point-in-time data of D, with the
  parameter vintage estimated before D. Features are the model's estimates for
  the current quarter (``dsge.<indicator>``) and the output gap split by the
  shock driving it (``gapc.<group>``).
- Raw macro: the same point-in-time inputs without the model (``raw.<name>``),
  as a control for whether the model's structure adds anything.

    uv run python -m macro_dsge.backtest.features [--workers 10]
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar, DateOffset, GoodFriday, Holiday, USLaborDay, USMemorialDay, USPresidentsDay,
    USThanksgivingDay, nearest_workday, sunday_to_monday,
)
from dateutil.relativedelta import MO

from macro_dsge.paths import DATA_DIR

FEATURE_FILE = DATA_DIR / "backtest" / "features.csv"
META_FILE = DATA_DIR / "backtest" / "features_meta.json"

_PIT = None


class NYSECalendar(AbstractHolidayCalendar):
    """NYSE full-day closures (regular holidays; the one-off closures are in SPECIAL_CLOSURES)."""
    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),  # Saturday: no Friday closure
        Holiday("Martin Luther King Jr. Day", month=1, day=1, start_date="1998-01-01", offset=DateOffset(weekday=MO(3))),
        USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


SPECIAL_CLOSURES = pd.to_datetime(["2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14", "2004-06-11",
                                   "2007-01-02", "2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09"])


def decision_days(first: str, last: str) -> list[pd.Timestamp]:
    """Last NYSE trading day of every month from ``first`` through ``last``.

    The label is the following calendar month's return, which starts at this day's close,
    so the decision must be on a trading day: when the last weekday is a market holiday
    (Good Friday, Memorial Day), data released that day comes after the return window opens.
    """
    ends = pd.date_range(first, last, freq="ME")
    hol = NYSECalendar().holidays(ends[0] - pd.Timedelta(days=40), ends[-1]).union(SPECIAL_CLOSURES)
    day = pd.offsets.CustomBusinessDay(holidays=hol)
    return [day.rollback(d) for d in ends]


def _init_worker() -> None:
    global _PIT
    warnings.filterwarnings("ignore")
    from macro_dsge.backtest.pit import PointInTime
    from macro_dsge.data.sources import load_all, load_series_specs

    specs = load_series_specs()
    _PIT = PointInTime(specs, load_all(specs))


@lru_cache(maxsize=4)
def _bundle(path: str):
    from macro_dsge.bundle import load_bundle

    return load_bundle(path)


def _pct_change(s: pd.Series, k: int, annualize: float = 1.0) -> float:
    s = s.dropna()
    if len(s) <= k:
        return np.nan
    return float(((s.iloc[-1] / s.iloc[-1 - k]) ** annualize - 1) * 100)


def raw_features(raw: dict[str, pd.Series]) -> dict[str, float]:
    gdp = (raw["GDP"] / raw["GDPDEF"]).dropna()
    hours = (raw["AWHNONAG"] * raw["CE16OV"]).dropna()
    ffr = float(raw["DFF"].dropna().iloc[-21:].mean())
    y10 = float(raw["SVENY10"].dropna().iloc[-1])
    baa = raw["DBAA"].dropna()
    t10 = raw["DGS10"].dropna()
    return {
        "gdp_growth_q": _pct_change(gdp, 1, 4),
        "core_pce_yoy": _pct_change(raw["PCEPILFE"], 12),
        "core_pce_3m": _pct_change(raw["PCEPILFE"], 3, 4),
        "real_pce_yoy": _pct_change(raw["PCEC96"], 12),
        "hours_yoy": _pct_change(hours, 12),
        "deflator_q": _pct_change(raw["GDPDEF"], 1, 4),
        "ffr": ffr,
        "y10": y10,
        "term_spread": y10 - ffr,
        "baa_spread": float(baa.iloc[-1] - t10.iloc[-1]),
        "spf_infl10": float(raw["CPI10"].dropna().iloc[-1]),
        "wage_growth_yoy": _pct_change(raw["COMPNFB"], 4),
    }


def month_features(day: pd.Timestamp, bundle_file: str) -> tuple[dict, dict]:
    from macro_dsge.agents import INDICATORS, SHOCK_GROUPS, evaluate, shock_contributions
    from macro_dsge.pipeline import run_smoother

    b = _PIT.bundle_for(_bundle(bundle_file), day)
    raw = _PIT.raw(day)
    data = _PIT.model_data(b, day)
    res = run_smoother(b, data)
    contrib = shock_contributions(b, res.smoothed_shocks, res.smoothed)
    s_T, V_T = res.smoothed[-1], res.smoothed_cov[-1]
    row: dict[str, float] = {}
    for ind in INDICATORS:
        v = evaluate(ind, b, s_T, V_T, contrib if ind.id == "agg_output_gap" else None)
        row[f"dsge.{ind.id}"] = v.value
        if ind.id == "agg_output_gap":
            for gid, _, _ in SHOCK_GROUPS:
                row[f"gapc.{gid}"] = v.contributions[gid]
    for k, v in raw_features(raw).items():
        row[f"raw.{k}"] = v
    last = {sid: str(s.dropna().index.max().date()) for sid, s in raw.items() if len(s.dropna())}
    meta = {"bundle": bundle_file.rsplit("/", 1)[-1], "quarter": str(data.dates[-1].date()),
            "loglik": float(res.loglik), "last_obs": last}
    return row, meta


def _one(args):
    day, bundle_file = args
    row, meta = month_features(day, bundle_file)
    return day, row, meta


def build(first: str, last: str, workers: int = 10, bundle_override: str | None = None) -> pd.DataFrame:
    from macro_dsge.backtest.params import bundle_path, vintage_dates, vintage_for

    days = decision_days(first, last)
    vintages = [v for v in vintage_dates() if bundle_path(v).exists()]
    jobs = []
    for d in days:
        bf = bundle_override or str(bundle_path(vintage_for(d, vintages)))
        jobs.append((d, bf))
    rows, metas = {}, {}
    with ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
        for day, row, meta in pool.map(_one, jobs, chunksize=4):
            rows[day] = row
            metas[str(day.date())] = meta
    frame = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    frame.index.name = "decision_day"
    return frame, metas


def main(argv: list[str] | None = None) -> int:
    from macro_dsge.backtest.config import load_config

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--last", default=None, help="last month-end (default: last full month)")
    args = ap.parse_args(argv)
    cfg = load_config()
    last = args.last or (pd.Timestamp.today().normalize() - pd.offsets.MonthEnd(1)).strftime("%Y-%m-%d")
    frame, metas = build(cfg["sample"]["first_decision"], last, args.workers)
    FEATURE_FILE.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(FEATURE_FILE)
    META_FILE.write_text(json.dumps(metas, indent=1))
    print(f"{len(frame)} months, {frame.shape[1]} features → {FEATURE_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
