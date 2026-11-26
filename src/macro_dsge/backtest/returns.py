"""Monthly US stock returns from the Kenneth French Data Library (CRSP, with dividends).

Only the returns are used (market, risk-free rate, 12 value-weighted industry
portfolios), not the factors. Returns are decimals, indexed by month-end.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile

import pandas as pd

from macro_dsge.paths import RAW_DIR

FRENCH_DIR = RAW_DIR / "french"
BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {"factors": "F-F_Research_Data_Factors", "industries": "12_Industry_Portfolios"}


def fetch(refresh: bool = False) -> None:
    FRENCH_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        csv = FRENCH_DIR / f"{name}.csv"
        if csv.exists() and not refresh:
            continue
        with urllib.request.urlopen(f"{BASE}{name}_CSV.zip", timeout=120) as resp:
            z = zipfile.ZipFile(io.BytesIO(resp.read()))
        member = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        csv.write_bytes(z.read(member))


def _section(path, title: str | None) -> pd.DataFrame:
    """The first monthly table (or the one under ``title``) of a French CSV."""
    lines = path.read_text(encoding="latin-1").splitlines()
    start = 0
    if title:
        start = next(i for i, ln in enumerate(lines) if ln.strip().startswith(title))
    header = next(i for i in range(start, len(lines)) if lines[i].startswith(","))
    rows = []
    for ln in lines[header + 1:]:
        cell = ln.split(",")[0].strip()
        if not (cell.isdigit() and len(cell) == 6):
            break
        rows.append(ln)
    frame = pd.read_csv(io.StringIO("\n".join([lines[header]] + rows)), index_col=0)
    frame.index = pd.to_datetime(frame.index.astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)
    frame.columns = [c.strip() for c in frame.columns]
    return frame.astype(float) / 100.0


def load_returns() -> dict[str, pd.DataFrame | pd.Series]:
    """``market_excess``, ``rf`` (Series) and ``industry_excess`` (DataFrame), monthly."""
    fac = _section(FRENCH_DIR / f"{FILES['factors']}.csv", None)
    ind = _section(FRENCH_DIR / f"{FILES['industries']}.csv", "Average Value Weighted Returns -- Monthly")
    rf = fac["RF"]
    ind = ind.loc[ind.index.intersection(rf.index)]
    ind = ind.where(ind > -0.99)          # French codes missing values as -99.99
    return {"market_excess": fac["Mkt-RF"], "rf": rf, "industry_excess": ind.sub(rf, axis=0)}
