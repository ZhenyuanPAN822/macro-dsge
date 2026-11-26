"""Parameter vintages: Model 1002 re-estimated with the data public at each date.

The model's built-in parameters are a posterior mode the NY Fed estimated on
data well past 2000, so using them for a 2001 reading would leak later
information. Instead, every December (last business day) the posterior mode is
re-estimated with ``model/estimate_mode.jl`` on the point-in-time data of that
day, and the solved model is exported as a bundle. A month-end reading uses the
latest vintage dated strictly before it.

Starting points, also free of later information: the first vintage is estimated
from the prior means and from ``FIRST_DRAWS`` random draws from the prior, and the
start with the highest posterior is kept (guards against a poor local mode).
Every later vintage starts from that first mode, so they can run in parallel.

    uv run python -m macro_dsge.backtest.params [--workers 9]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from macro_dsge.paths import DATA_DIR, PROJECT_ROOT

PARAM_DIR = DATA_DIR / "backtest" / "params"
BUNDLE_OUT = DATA_DIR / "backtest" / "bundles"
FIRST_YEAR, LAST_YEAR = 2000, 2025
FIRST_ITERATIONS, LATER_ITERATIONS = 500, 250
FIRST_DRAWS = 3
JULIA = ["julia", "+lts", "--project=model"]
# Pandemic lockdown quarters are treated as missing when estimating (their swings would
# dominate the shock variances); the filter that produces the readings still sees them.
ESTIMATION_EXCLUDE = pd.date_range("2020-04-01", "2021-01-01", freq="QS")


def vintage_dates(first: int = FIRST_YEAR, last: int = LAST_YEAR) -> list[pd.Timestamp]:
    """Last business day of each December."""
    return [pd.offsets.BDay().rollback(pd.Timestamp(f"{y}-12-31")) for y in range(first, last + 1)]


def vintage_for(day: pd.Timestamp, available: list[pd.Timestamp]) -> pd.Timestamp:
    """The latest parameter vintage dated strictly before ``day``."""
    earlier = [v for v in available if v < day]
    if not earlier:
        raise ValueError(f"no parameter vintage before {day.date()}")
    return max(earlier)


def bundle_path(v: pd.Timestamp) -> Path:
    return BUNDLE_OUT / f"m1002_{v.date()}.json"


def _env() -> dict:
    env = dict(os.environ)
    env.update({"JULIA_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    return env


def write_data(dates: list[pd.Timestamp]) -> None:
    from macro_dsge.backtest.pit import PointInTime
    from macro_dsge.bundle import load_bundle
    from macro_dsge.data.sources import load_all, load_series_specs

    warnings.filterwarnings("ignore")
    b = load_bundle()
    specs = load_series_specs()
    pit = PointInTime(specs, load_all(specs))
    PARAM_DIR.mkdir(parents=True, exist_ok=True)
    for v in dates:
        path = PARAM_DIR / f"data_{v.date()}.csv"
        frame = pit.estimation_data(b, v)
        assert frame.index[0] == b.presample_start
        frame.loc[frame.index.isin(ESTIMATION_EXCLUDE)] = float("nan")
        out = frame.copy()
        out.index = out.index.strftime("%Y-%m-%d")
        out.index.name = "date"
        out.to_csv(path, na_rep="")


def estimate(v: pd.Timestamp, start: Path | str | None, iterations: int, tag: str = "mode") -> dict:
    out = PARAM_DIR / f"{tag}_{v.date()}.json"
    if out.exists():
        return json.loads(out.read_text())
    log = PARAM_DIR / f"log_{tag}_{v.date()}.txt" if tag != "mode" else PARAM_DIR / f"log_{v.date()}.txt"
    cmd = JULIA + ["model/estimate_mode.jl", str(PARAM_DIR / f"data_{v.date()}.csv"), str(out),
                   str(start) if start else "-", str(iterations)]
    t = time.time()
    with open(log, "w") as fh:
        proc = subprocess.run(cmd, cwd=PROJECT_ROOT, stdout=fh, stderr=subprocess.STDOUT, env=_env())
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(f"estimation {v.date()} failed, see {log}")
    res = json.loads(out.read_text())
    print(f"{v.date()}: log posterior {res['log_posterior']:.1f} "
          f"(start {res['start_log_posterior']:.1f}), {(time.time() - t) / 60:.0f} min", flush=True)
    return res


def choose_first(first: pd.Timestamp, workers: int) -> dict:
    """Estimate the first vintage from several prior-based starts and keep the best."""
    mode = PARAM_DIR / f"mode_{first.date()}.json"
    choice = PARAM_DIR / "first_vintage_starts.json"
    if mode.exists() and choice.exists():
        return json.loads(mode.read_text())
    if mode.exists():          # a prior-means run from before the multi-start logic
        mode.rename(PARAM_DIR / f"mean_{first.date()}.json")
    jobs = [(None, "mean")] + [(f"prior-draw:{k}", f"draw{k}") for k in range(1, FIRST_DRAWS + 1)]
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda j: estimate(first, j[0], FIRST_ITERATIONS, j[1]), jobs))
    best = max(range(len(jobs)), key=lambda i: results[i]["log_posterior"])
    choice.write_text(json.dumps({"chosen": jobs[best][1], "log_posterior": {
        jobs[i][1]: results[i]["log_posterior"] for i in range(len(jobs))}}, indent=1))
    mode.write_text(json.dumps(results[best], indent=1))
    return results[best]


def export(v: pd.Timestamp) -> None:
    if bundle_path(v).exists():
        return
    cmd = JULIA + ["model/export_bundle.jl", "ss10", str(PARAM_DIR / f"mode_{v.date()}.json"), str(bundle_path(v))]
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, env=_env())
    if proc.returncode != 0:
        raise RuntimeError(f"export {v.date()} failed: {proc.stderr[-2000:]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=9)
    args = ap.parse_args(argv)
    dates = vintage_dates()
    if not all((PARAM_DIR / f"data_{v.date()}.csv").exists() for v in dates):
        write_data(dates)
        print(f"data written for {len(dates)} vintages", flush=True)
    first = dates[0]
    choose_first(first, args.workers)
    start = PARAM_DIR / f"mode_{first.date()}.json"
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda v: estimate(v, start, LATER_ITERATIONS), dates[1:]))
    BUNDLE_OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(export, dates))
    print(f"bundles written to {BUNDLE_OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
