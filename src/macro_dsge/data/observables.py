"""Turn raw series into Model 1002's quarterly observables.

The formulas mirror DSGE.jl's ``src/models/representative/m1002/observables.jl``
(fwd transforms) and ``src/data/transformations.jl``. Units are the model's:
quarterly percent changes, quarterly-rate interest rates, 100*log levels.
Differences from the NY Fed's data are listed in OBSERVABLE_NOTES.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

from macro_dsge.data.sources import SeriesSpec, to_quarterly

# Raw series each observable needs (official quarterly definition).
OBSERVABLE_INPUTS: dict[str, list[str]] = {
    "obs_gdp": ["GDP", "GDPDEF", "CNP16OV"],
    "obs_hours": ["AWHNONAG", "CE16OV", "CNP16OV"],
    "obs_wages": ["COMPNFB", "GDPDEF"],
    "obs_gdpdeflator": ["GDPDEF"],
    "obs_corepce": ["PCEPILFE"],
    "obs_nominalrate": ["DFF"],
    "obs_consumption": ["PCE", "GDPDEF", "CNP16OV"],
    "obs_investment": ["FPI", "GDPDEF", "CNP16OV"],
    "obs_spread": ["BAA", "GS10"],
    "obs_longinflation": ["CPI10"],
    "obs_longrate": ["SVENY10"],
    "obs_tfp": ["TFP_DTFP", "TFP_ALPHA"],
    "obs_gdi": ["GDI", "GDPDEF", "CNP16OV"],
}

OBSERVABLE_NOTES: dict[str, str] = {
    "obs_spread": "纽约联储 2016Q4 起把 Baa 换成 ICE BBB 15 年以上收益率；FRED 只公开后者最近 3 年，这里全程用穆迪 Baa。",
    "obs_longinflation": "纽约联储用 Haver 的 ASACX10（1991 年前拼接了其他调查）；这里用费城联储 SPF CPI10，1991Q4 之前缺失。",
    "obs_longrate": "纽约联储用 Haver 的 FYCCZA；这里用美联储 GSW 10 年期零息收益率 SVENY10，两者口径相同。",
    "obs_tfp": "纽约联储用 Haver 转载的 Fernald 序列；这里直接用旧金山联储发布的原始文件。",
}


def hp_trend(y: np.ndarray, lam: float = 1600.0) -> np.ndarray:
    """Hodrick-Prescott trend of the non-missing span (as DSGE.jl.hpfilter)."""
    y = np.asarray(y, float)
    ok = np.flatnonzero(~np.isnan(y))
    out = np.full_like(y, np.nan)
    if ok.size < 4:
        return out
    i, j = ok[0], ok[-1] + 1
    seg = pd.Series(y[i:j]).interpolate().to_numpy()  # interior gaps only
    n = seg.size
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    A = sparse.eye(n) + lam * (D.T @ D)
    out[i:j] = spsolve(A.tocsc(), seg)
    return out


def oneqtrpctchange(x: pd.Series) -> pd.Series:
    return 100.0 * np.log(x).diff()


def quarterly_levels(raw: dict[str, pd.Series], specs: dict[str, SeriesSpec]) -> pd.DataFrame:
    """Complete-quarter averages of every raw series, on one quarterly index."""
    cols = {
        sid: to_quarterly(raw[sid], specs[sid].freq)
        for sid in raw
        if specs[sid].freq in ("D", "M", "Q")
    }
    df = pd.DataFrame(cols).sort_index()
    df.index.name = "date"
    return df


def model_observables(
    levels: pd.DataFrame,
    *,
    tfp_mean_start: pd.Timestamp | None = None,
    tfp_mean_end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Official quarterly observables in model units (complete quarters only)."""
    lv = levels.copy()
    pop = lv["CNP16OV"]
    lv["filtered_population"] = pd.Series(hp_trend(pop.values), index=pop.index)

    def percapita(col: str) -> pd.Series:
        return lv[col] / lv["filtered_population"]

    def real(x: pd.Series) -> pd.Series:
        return x / lv["GDPDEF"]

    out = pd.DataFrame(index=lv.index)
    out["obs_gdp"] = oneqtrpctchange(1000 * real(percapita("GDP")))
    lv["hours_total"] = lv["AWHNONAG"] * lv["CE16OV"]
    out["obs_hours"] = 100 * np.log(3 * percapita("hours_total") / 100)
    out["obs_wages"] = oneqtrpctchange(real(lv["COMPNFB"]))
    out["obs_gdpdeflator"] = oneqtrpctchange(lv["GDPDEF"])
    out["obs_corepce"] = oneqtrpctchange(lv["PCEPILFE"])
    out["obs_nominalrate"] = lv["DFF"] / 4
    out["obs_consumption"] = oneqtrpctchange(1000 * real(percapita("PCE")))
    out["obs_investment"] = oneqtrpctchange(10000 * real(percapita("FPI")))
    out["obs_spread"] = (lv["BAA"] - lv["GS10"]) / 4
    out["obs_longinflation"] = (lv["CPI10"] - 0.5) / 4
    out["obs_longrate"] = lv["SVENY10"] / 4

    dtfp = lv["TFP_DTFP"]
    window = dtfp
    if tfp_mean_start is not None:
        window = window[window.index >= tfp_mean_start]
    if tfp_mean_end is not None:
        window = window[window.index <= tfp_mean_end]
    out["obs_tfp"] = (dtfp - window.mean()) / (4 * (1 - lv["TFP_ALPHA"]))
    out["obs_gdi"] = oneqtrpctchange(1000 * real(percapita("GDI")))

    # A quarter counts only when all of its inputs are complete.
    for obs, inputs in OBSERVABLE_INPUTS.items():
        missing = lv[inputs].isna().any(axis=1)
        out.loc[missing, obs] = np.nan
    return out
