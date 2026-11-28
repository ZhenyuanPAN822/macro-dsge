"""Point-in-time model data for the backtest: what could be known at a month-end.

Stricter than the daily backfill (``macro_dsge.data.vintages``), because the
backtest goes back to 2000 and must not let any later information in:

- FRED series with revisions come only from their full real-time history
  (ALFRED, every vintage since the series' first). A date before a series'
  first vintage is refused rather than approximated.
- Series that are never revised (daily rates and yields) may use today's file,
  but only observations dated before the decision day (published next morning).
- GSW yields: only observations at least ``GSW_LAG_BDAYS`` business days old,
  also for the expected policy path.
- SPF: only surveys released by the decision day.
- Left out entirely, for every date, so the information set is the same over
  the whole sample: GDI (real-time records start 2012), GDPNow (2016) and the
  Fernald TFP series (only its latest, revised version exists).
"""

from __future__ import annotations

import copy
import dataclasses
import json
from datetime import date, datetime

import numpy as np
import pandas as pd

from macro_dsge.bundle import Bundle
from macro_dsge.data.proxies import load_proxy_config
from macro_dsge.data.sources import SeriesSpec
from macro_dsge.data.vintages import GSW_LAG_BDAYS, _observations, fred_as_of, spf_release
from macro_dsge.paths import RAW_DIR
from macro_dsge.pipeline import ModelData, assemble_data, official_data

FULL_VINTAGE_DIR = RAW_DIR / "alfred_full"
EXCLUDED_SERIES = {"GDI", "GDPNOW", "TFP_DTFP", "TFP_ALPHA"}
EXCLUDED_OBSERVABLES = ["obs_gdi", "obs_tfp"]
EXCLUDED_PROXIES = ["obs_gdp"]            # the GDPNow nowcast
UNREVISED = {"DFF", "DBAA", "DGS10", "DGS3MO", "DGS6MO", "DGS1", "DGS2"}  # daily market rates, published the next business day
# Live-only proxy options (config/proxies.toml). The backtest was registered with the
# plain quarter-to-date average and the lagged GSW curve, so they are removed here.
LIVE_ONLY_PROXY_OPTIONS = ("rest", "bridge")
# ALFRED occasionally stores a vintage whose history is mostly blank (the 2003-12-23 PCE
# vintages after the comprehensive revision hold only 2003). A vintage that keeps less
# than this share of the previous vintage's observations is treated as incomplete.
TRUNCATED_SHARE = 0.5
# The Fed reached the zero lower bound on 2008-12-16. The model's ZLB regime starts in
# 2008Q4 (dated with hindsight), so the expected policy path is withheld before that day.
ZLB_KNOWN = pd.Timestamp("2008-12-16")


def backtest_proxy_config(cfg: dict | None = None) -> dict:
    """config/proxies.toml as the backtest was registered: no GDPNow, no live-only options,
    and the GSW publication lag on the policy path."""
    cfg = copy.deepcopy(cfg) if cfg is not None else load_proxy_config()
    for name in EXCLUDED_PROXIES:
        cfg["proxy"].pop(name, None)
    for spec in cfg["proxy"].values():
        for opt in LIVE_ONLY_PROXY_OPTIONS:
            spec.pop(opt, None)
    cfg["proxy"]["policy_path"]["lag_bdays"] = GSW_LAG_BDAYS
    return cfg


def ensure_full_vintages(specs: dict[str, SeriesSpec], key: str, *, refresh: bool = False) -> list[str]:
    """Download every real-time vintage of each FRED series (once)."""
    FULL_VINTAGE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = FULL_VINTAGE_DIR / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    done = []
    for sid, spec in specs.items():
        if spec.provider != "fred" or sid in EXCLUDED_SERIES or sid in UNREVISED:
            continue
        path = FULL_VINTAGE_DIR / f"{sid}.csv"
        if path.exists() and not refresh:
            continue
        rows = _observations(sid, "1776-07-04", key, timeout=180)
        frame = pd.DataFrame(rows, columns=["date", "value", "realtime_start", "realtime_end"])
        frame.to_csv(path.with_suffix(".csv.part"), index=False)
        path.with_suffix(".csv.part").replace(path)
        meta[sid] = {"fetched_on": date.today().isoformat(),
                     "fetched_at": datetime.now().isoformat(timespec="seconds"),
                     "first_vintage": str(frame["realtime_start"].min()), "rows": len(frame)}
        meta_path.write_text(json.dumps(meta, indent=1))
        done.append(sid)
    return done


class PointInTime:
    """Raw series and model data as known at the end of a given day."""

    def __init__(self, specs: dict[str, SeriesSpec], current: dict[str, pd.Series]):
        self.specs = specs
        self.current = current
        meta_path = FULL_VINTAGE_DIR / "meta.json"
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.tables: dict[str, pd.DataFrame] = {}
        for sid, spec in specs.items():
            if spec.provider == "fred" and sid not in EXCLUDED_SERIES | UNREVISED:
                t = pd.read_csv(FULL_VINTAGE_DIR / f"{sid}.csv", dtype=str)
                t["value"] = pd.to_numeric(t["value"], errors="coerce")
                self.tables[sid] = t
        self.proxy_config = backtest_proxy_config()

    def first_day(self) -> pd.Timestamp:
        """First day on which every revised FRED series has a real-time record."""
        return max(pd.Timestamp(t["realtime_start"].min()) for t in self.tables.values())

    def check_fresh(self, day: pd.Timestamp) -> None:
        """A vintage table answers "as of ``day``" only if it was fetched after ``day``."""
        for sid in self.tables:
            fetched = self.meta.get(sid, {}).get("fetched_on")
            if fetched is None or day.strftime("%Y-%m-%d") >= fetched:
                raise ValueError(f"{sid}: vintage table fetched {fetched}, cannot answer {day.date()}")

    def raw(self, day: pd.Timestamp) -> dict[str, pd.Series]:
        day = pd.Timestamp(day)
        self.check_fresh(day)
        out: dict[str, pd.Series] = {}
        for sid, spec in self.specs.items():
            cur = self.current[sid]
            if sid in EXCLUDED_SERIES:
                out[sid] = cur.iloc[:0]
            elif sid in UNREVISED:
                out[sid] = cur[cur.index < day]
            elif spec.provider == "fred":
                t = self.tables[sid]
                first = t["realtime_start"].min()
                if day.strftime("%Y-%m-%d") < first:
                    raise ValueError(f"{sid}: no real-time record before {first}")
                out[sid] = complete_as_of(t, day)
            elif spec.provider == "gsw":
                out[sid] = cur[cur.index <= day - pd.offsets.BDay(GSW_LAG_BDAYS)]
            elif spec.provider == "spf":
                out[sid] = cur[spf_release(cur.index) <= day]
            else:
                raise ValueError(f"unexpected provider {spec.provider} for {sid}")
        return out

    def bundle_for(self, bundle: Bundle, day: pd.Timestamp) -> Bundle:
        """The model as it could be specified on ``day``: before the Fed reached the zero
        lower bound, the ZLB regime (anticipated policy shocks) has not started yet."""
        day = pd.Timestamp(day)
        if day >= ZLB_KNOWN:
            return bundle
        later = (day.to_period("Q") + 1).start_time
        regimes = [(n, max(start, later) if n == "zlb_and_after" else start, qq) for n, start, qq in bundle.regimes]
        return dataclasses.replace(bundle, regimes=regimes)

    def model_data(self, bundle: Bundle, day: pd.Timestamp) -> ModelData:
        """Data for the filter on ``day``: official data plus the current-quarter proxies."""
        day = pd.Timestamp(day)
        data, _ = assemble_data(bundle, self.raw(day), self.specs, day, copy.deepcopy(self.proxy_config))
        _blank(data, EXCLUDED_OBSERVABLES)
        if day < ZLB_KNOWN:
            _blank(data, [c for c in data.frame.columns if c.startswith("obs_nominalrate") and c != "obs_nominalrate"])
        return data

    def estimation_data(self, bundle: Bundle, day: pd.Timestamp) -> pd.DataFrame:
        """Data for re-estimating the parameters on ``day``: complete quarters only.

        Official data through the last quarter that has any, plus the expected
        policy path (quarterly averages of GSW forwards) for completed quarters.
        """
        day = pd.Timestamp(day)
        raw = self.raw(day)
        data = official_data(bundle, raw, self.specs)
        last_q = day.to_period("Q").start_time - pd.offsets.QuarterBegin(1, startingMonth=1)
        frame = data.frame.loc[:last_q].copy()
        full, _ = assemble_data(bundle, raw, self.specs, day, copy.deepcopy(self.proxy_config))
        path_cols = [c for c in frame.columns if c.startswith("obs_nominalrate") and c != "obs_nominalrate"]
        for c in path_cols:
            frame[c] = full.frame[c].reindex(frame.index)
        frame[EXCLUDED_OBSERVABLES] = np.nan
        return frame.dropna(how="all").reindex(pd.date_range(frame.index[0], frame.dropna(how="all").index.max(), freq="QS"))


def complete_as_of(table: pd.DataFrame, day: pd.Timestamp) -> pd.Series:
    """``fred_as_of``, but skipping vintages that blank most of the history.

    The latest earlier complete vintage was public on ``day``; the blanked history had
    not been republished yet, so using it adds no information from after ``day``.
    """
    d = pd.Timestamp(day)
    s = fred_as_of(table, d)
    first = table["realtime_start"].min()
    while True:
        start = table.loc[table["realtime_start"] <= d.strftime("%Y-%m-%d"), "realtime_start"].max()
        before = pd.Timestamp(start) - pd.Timedelta(days=1)
        if before.strftime("%Y-%m-%d") < first:
            return s
        prev = fred_as_of(table, before)
        if len(s) >= TRUNCATED_SHARE * len(prev):
            return s
        d, s = before, prev


def _blank(data: ModelData, cols: list[str]) -> None:
    data.frame[cols] = np.nan
    data.noise[cols] = 0.0
    data.sources[cols] = ""
