"""Download and parse the free public data sources listed in config/series.toml.

Every download is cached under ``data/raw``; parsed series are plain
``pandas.Series`` with a DatetimeIndex. Nothing here needs an API key.
"""

from __future__ import annotations

import io
import json
import socket
import time
import tomllib
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from macro_dsge.paths import CONFIG_DIR, RAW_DIR

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={id}"
GSW_URL = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"
SPF_URL = (
    "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
    "survey-of-professional-forecasters/historical-data/meanLevel.xlsx"
)
FERNALD_URL = "https://www.frbsf.org/wp-content/uploads/quarterly_tfp.xlsx"
# federalreserve.gov rejects Python's default client string, while FRED
# rejects browser-like ones, so the header is chosen per site.
BROWSER_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"


@dataclass(frozen=True)
class SeriesSpec:
    id: str
    provider: str
    freq: str
    desc: str
    column: str | None = None
    sheet: str | None = None
    nyfed: str | None = None


def load_series_specs(path: Path | None = None) -> dict[str, SeriesSpec]:
    path = path or CONFIG_DIR / "series.toml"
    raw = tomllib.loads(path.read_text(encoding="utf-8"))["series"]
    return {
        sid: SeriesSpec(
            id=sid,
            provider=v["provider"],
            freq=v["freq"],
            desc=v.get("desc", ""),
            column=v.get("column"),
            sheet=v.get("sheet"),
            nyfed=v.get("nyfed"),
        )
        for sid, v in raw.items()
    }


# --------------------------------------------------------------------------
# Download with a small cache


def _download(url: str, dest: Path, *, retries: int = 3, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            headers = {} if "stlouisfed.org" in url else {"User-Agent": BROWSER_UA}
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(body)
            tmp.replace(dest)
            return dest
        except Exception as err:  # network errors are retried, then re-raised
            last_err = err
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}: {last_err}")


def _fresh(path: Path, max_age_hours: float) -> bool:
    return path.exists() and (time.time() - path.stat().st_mtime) < max_age_hours * 3600


def _source_file(spec: SeriesSpec) -> tuple[str, Path]:
    if spec.provider == "fred":
        return FRED_URL.format(id=spec.id), RAW_DIR / "fred" / f"{spec.id}.csv"
    if spec.provider == "gsw":
        return GSW_URL, RAW_DIR / "gsw" / "feds200628.csv"
    if spec.provider == "spf":
        return SPF_URL, RAW_DIR / "spf" / "meanLevel.xlsx"
    if spec.provider == "fernald":
        return FERNALD_URL, RAW_DIR / "fernald" / "quarterly_tfp.xlsx"
    raise ValueError(f"unknown provider {spec.provider}")


# How old a cached file may be before it is downloaded again. FRED series
# change several times a day; the other files change weekly or quarterly.
MAX_AGE_HOURS = {"fred": 1.0, "gsw": 12.0, "spf": 24.0, "fernald": 24.0}


def wait_for_network(host: str = "fred.stlouisfed.org", *, timeout: float = 180.0,
                     interval: float = 10.0) -> bool:
    """Wait until ``host`` accepts a TCP connection (the Mac may have just woken)."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            with socket.create_connection((host, 443), timeout=5):
                return True
        except OSError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(interval)


def fetch_all(specs: dict[str, SeriesSpec], *, max_age_hours: float | None = None) -> dict:
    """Download every distinct source file that is missing or stale.

    A failed download keeps the cached copy and is recorded with an ``error``
    entry instead of stopping the run. After two failed files in a row from
    the same site, the rest of that site's files are not attempted.
    """
    log: dict[str, dict] = {}
    done: set[Path] = set()
    failed_in_a_row: dict[str, int] = {}
    for spec in specs.values():
        url, dest = _source_file(spec)
        if dest in done:
            continue
        done.add(dest)
        key = str(dest.relative_to(RAW_DIR))
        age = MAX_AGE_HOURS.get(spec.provider, 6.0) if max_age_hours is None else max_age_hours
        host = urllib.parse.urlsplit(url).hostname or url
        error = None
        if not _fresh(dest, age):
            if failed_in_a_row.get(host, 0) >= 2:
                error = f"skipped: {host} failed repeatedly in this run"
            else:
                try:
                    _download(url, dest)
                    failed_in_a_row[host] = 0
                except Exception as err:  # keep going with the cached copy
                    error = str(err)
                    failed_in_a_row[host] = failed_in_a_row.get(host, 0) + 1
        entry: dict = {"url": url}
        if dest.exists():
            entry["fetched_at"] = datetime.fromtimestamp(dest.stat().st_mtime, timezone.utc).isoformat()
            entry["bytes"] = dest.stat().st_size
        if error:
            entry["error"] = error
            entry["using_cache"] = dest.exists()
        log[key] = entry
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "fetch_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    return log


def fetch_failures(log: dict) -> list[dict]:
    """The files that could not be refreshed in a ``fetch_all`` log."""
    return [{"file": k, "error": v["error"], "using_cache": v["using_cache"],
             "cached_at": v.get("fetched_at")} for k, v in log.items() if "error" in v]


# --------------------------------------------------------------------------
# Parsers


def _parse_fred(path: Path, sid: str) -> pd.Series:
    df = pd.read_csv(path, na_values=["."])
    date_col = df.columns[0]
    s = pd.Series(df[sid].astype(float).values, index=pd.to_datetime(df[date_col]), name=sid)
    return s.dropna()


def read_gsw_table(path: Path | None = None) -> pd.DataFrame:
    path = path or RAW_DIR / "gsw" / "feds200628.csv"
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("Date,"))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), na_values=["NA"])
    df["Date"] = pd.to_datetime(df["Date"])
    return df.set_index("Date").sort_index()


def _parse_spf(path: Path, sheet: str) -> pd.Series:
    df = pd.read_excel(path, sheet_name=sheet, na_values=["#N/A"])
    df = df.dropna(subset=["YEAR", "QUARTER"])
    idx = pd.PeriodIndex.from_fields(
        year=df["YEAR"].astype(int), quarter=df["QUARTER"].astype(int), freq="Q"
    ).to_timestamp(how="start")
    return pd.Series(pd.to_numeric(df[sheet], errors="coerce").values, index=idx, name=sheet).dropna()


def _parse_fernald(path: Path, column: str) -> pd.Series:
    df = pd.read_excel(path, sheet_name="quarterly", header=1)
    df = df[df["date"].astype(str).str.match(r"^\d{4}:Q[1-4]$")]
    idx = pd.PeriodIndex(df["date"].str.replace(":", "-"), freq="Q").to_timestamp(how="start")
    return pd.Series(pd.to_numeric(df[column], errors="coerce").values, index=idx, name=column).dropna()


def load_series(spec: SeriesSpec) -> pd.Series:
    _, path = _source_file(spec)
    if not path.exists():
        raise FileNotFoundError(f"{spec.id}: {path} not downloaded yet")
    if spec.provider == "fred":
        s = _parse_fred(path, spec.id)
    elif spec.provider == "gsw":
        s = read_gsw_table(path)[spec.column].dropna()
    elif spec.provider == "spf":
        s = _parse_spf(path, spec.sheet)
    elif spec.provider == "fernald":
        s = _parse_fernald(path, spec.column)
    else:
        raise ValueError(spec.provider)
    s.name = spec.id
    return s.astype(float)


def load_all(specs: dict[str, SeriesSpec]) -> dict[str, pd.Series]:
    return {sid: load_series(spec) for sid, spec in specs.items()}


def quarter_is_complete(s: pd.Series, period: pd.Period, freq: str) -> bool:
    """Whether every value of ``period`` has been published."""
    inside = s[(s.index >= period.start_time) & (s.index <= period.end_time)]
    if inside.empty:
        return False
    if freq == "Q" or s.index.max() > period.end_time:
        # Later data exist, so this quarter is final even if a month is
        # missing (e.g. the October 2025 household survey was never run);
        # FRED likewise averages whatever observations it has.
        return True
    if freq == "M":
        return inside.index.month.nunique() == 3
    # Daily: complete once data reach the last few days of the quarter.
    return s.index.max() >= period.end_time.normalize() - pd.Timedelta(days=4)


def to_quarterly(s: pd.Series, freq: str, *, complete_only: bool = True) -> pd.Series:
    """Quarterly average indexed by quarter start.

    With ``complete_only`` a quarter still in progress is dropped; partial
    quarters enter the model through proxies instead.
    """
    if s.empty:
        return s
    grouped = s.groupby(s.index.to_period("Q")).mean()
    if complete_only:
        grouped = grouped[[quarter_is_complete(s, p, freq) for p in grouped.index]]
    return pd.Series(grouped.values, index=grouped.index.to_timestamp(how="start"), name=s.name)
