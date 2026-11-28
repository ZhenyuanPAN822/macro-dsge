"""Point-in-time data: what each source showed on a past date.

Past snapshots are rebuilt from the data as it was published at the time, so
"this week" can compare with a real week-ago reading even on the first day.

- FRED series: the FRED API's real-time records (ALFRED). For every
  observation they give the date a value was first published and the date it
  was revised, so the series as known on any day is exact. Needs a FRED API
  key (see ``macro_dsge.secrets``).
- The other files only exist in their latest version, so availability follows
  publication lags (``GSW_LAG_BDAYS``, ``spf_release``, ``fernald_produced``).
  Later revisions of their older values cannot be undone.

Without a key, FRED series fall back to "observations dated before the day",
which lets in data published later (e.g. a monthly figure released a few weeks
after its month); the snapshot's ``build`` field says which way it was made.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.parse
import urllib.request
from datetime import date, datetime

import pandas as pd

from macro_dsge.data.sources import SeriesSpec, _source_file
from macro_dsge.paths import RAW_DIR
from macro_dsge.secrets import scrub

API_URL = "https://api.stlouisfed.org/fred/series/observations"
VINTAGE_DIR = RAW_DIR / "alfred"
GSW_LAG_BDAYS = 3      # the Fed posts the GSW curve a few business days after the fact
FERNALD_SPACING = 91   # days between Fernald's quarterly updates


# --------------------------------------------------------------------------
# FRED real-time records


def _window_path():
    return VINTAGE_DIR / "window.json"


def _read_window() -> dict:
    try:
        return json.loads(_window_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _observations(sid: str, start: str, key: str, *, timeout: int = 60, retries: int = 3) -> list[dict]:
    rows: list[dict] = []
    while True:
        query = urllib.parse.urlencode({
            "series_id": sid, "api_key": key, "file_type": "json",
            "realtime_start": start, "realtime_end": "9999-12-31",
            "limit": 100000, "offset": len(rows),
        })
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(f"{API_URL}?{query}", timeout=timeout) as resp:
                    page = json.load(resp)
                break
            except Exception as err:
                if attempt == retries - 1:
                    raise RuntimeError(scrub(f"{sid}: {err}", key)) from None
                time.sleep(2 * (attempt + 1))
        obs = page.get("observations", [])
        rows += obs
        if not obs or len(rows) >= int(page.get("count", len(rows))):
            return rows


def table_covers(entry: dict | None, day: pd.Timestamp) -> bool:
    """Whether a cached table can answer "as known on ``day``".

    It must start on or before ``day`` and have been fetched after ``day``
    ended, so nothing published later on that day is missing.
    """
    if not entry:
        return False
    return entry["start"] <= day.strftime("%Y-%m-%d") < entry["fetched_on"]


def ensure_vintages(specs: dict[str, SeriesSpec], start: pd.Timestamp, key: str,
                    *, through: pd.Timestamp | None = None) -> list[dict]:
    """Download the real-time records of every FRED series from ``start`` on.

    A cached table is reused when it already covers ``start`` through
    ``through``. Returns the series that failed (they fall back to the
    approximate rule).
    """
    through = through if through is not None else start
    window = _read_window()
    failures = []
    VINTAGE_DIR.mkdir(parents=True, exist_ok=True)
    s = start.strftime("%Y-%m-%d")
    for sid, spec in specs.items():
        if spec.provider != "fred":
            continue
        entry = window.get(sid)
        if table_covers(entry, start) and table_covers(entry, through):
            continue
        try:
            rows = _observations(sid, s, key)
        except Exception as err:
            failures.append({"file": f"alfred/{sid}.csv", "error": str(err),
                             "using_cache": (VINTAGE_DIR / f"{sid}.csv").exists()})
            continue
        frame = pd.DataFrame(rows, columns=["date", "value", "realtime_start", "realtime_end"])
        tmp = VINTAGE_DIR / f"{sid}.csv.part"
        frame.to_csv(tmp, index=False)
        tmp.replace(VINTAGE_DIR / f"{sid}.csv")
        window[sid] = {"start": s, "fetched_on": date.today().isoformat(),
                       "fetched_at": datetime.now().isoformat(timespec="seconds")}
        _window_path().write_text(json.dumps(window, indent=1), encoding="utf-8")
    return failures


def load_table(sid: str) -> pd.DataFrame | None:
    path = VINTAGE_DIR / f"{sid}.csv"
    if not path.exists():
        return None
    t = pd.read_csv(path, dtype=str)
    t["value"] = pd.to_numeric(t["value"], errors="coerce")  # FRED writes "." for missing
    return t


def fred_as_of(table: pd.DataFrame, day: pd.Timestamp) -> pd.Series:
    """The series exactly as FRED showed it on ``day`` (ISO dates compare as text)."""
    d = day.strftime("%Y-%m-%d")
    t = table[(table["realtime_start"] <= d) & (table["realtime_end"] >= d)].dropna(subset=["value"])
    s = pd.Series(t["value"].to_numpy(dtype=float), index=pd.to_datetime(t["date"]))
    return s[~s.index.duplicated(keep="last")].sort_index()


# --------------------------------------------------------------------------
# Publication rules for the files without real-time records


def spf_release(quarter_start: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The SPF for a quarter comes out around the middle of its second month."""
    return quarter_start + pd.DateOffset(months=1, days=14)


def fernald_produced(spec: SeriesSpec) -> pd.Timestamp | None:
    """The "Produced on <date>" stamp at the top of Fernald's quarterly sheet."""
    _, path = _source_file(spec)
    try:
        head = pd.read_excel(path, sheet_name="quarterly", header=None, nrows=1).iloc[0, 0]
    except Exception:
        return None
    m = re.search(r"Produced on (\w+ \d{1,2}, \d{4})", str(head))
    return pd.Timestamp(datetime.strptime(m.group(1), "%B %d, %Y")) if m else None


def raw_as_of(specs: dict[str, SeriesSpec], day: pd.Timestamp,
              current: dict[str, pd.Series]) -> tuple[dict[str, pd.Series], dict]:
    """Every raw series as it could be known at the end of ``day``.

    Returns the series and a ``build`` description for the snapshot.
    """
    window = _read_window()
    out: dict[str, pd.Series] = {}
    exact, approx = [], []
    produced: dict[str, pd.Timestamp | None] = {}
    for sid, spec in specs.items():
        s = current[sid]
        if spec.provider == "fred":
            table = load_table(sid) if table_covers(window.get(sid), day) else None
            if table is not None:
                out[sid] = fred_as_of(table, day)
                exact.append(sid)
                continue
            out[sid] = s[s.index < day]
        elif spec.provider == "gsw":
            out[sid] = s[s.index <= day - pd.offsets.BDay(GSW_LAG_BDAYS)]
        elif spec.provider == "spf":
            out[sid] = s[spf_release(s.index) <= day]
        elif spec.provider == "fernald":
            if "fernald" not in produced:
                produced["fernald"] = fernald_produced(spec)
            stamp = produced["fernald"]
            drop = 0 if stamp is None or day >= stamp else math.ceil((stamp - day).days / FERNALD_SPACING)
            out[sid] = s.iloc[: len(s) - drop] if drop else s
        else:
            out[sid] = s[s.index < day]
        approx.append(sid)
    info = {"mode": "backfill", "fred_exact": not any(specs[s].provider == "fred" for s in approx),
            "exact": exact, "approximate": approx}
    return out, info
