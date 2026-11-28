"""Mixed-frequency inputs: noisy estimates of quarters not yet published.

Each proxy turns daily or monthly data into an estimate of a quarterly model
observable plus a measurement-error variance. The bias and variance come from
a backtest: for every past quarter, rebuild the proxy using only as much of the
quarter as is available today and compare it with the published value.
See config/proxies.toml.

Two options make the live estimate follow the latest market data:

- ``rest = "last"``: the quarter's average is estimated as the average so far
  for the elapsed part plus the latest value for the rest of the quarter
  (rates are close to a random walk day to day). Without it the estimate is
  the average so far, which barely moves late in a quarter.
- ``bridge``: GSW yields are published once a week. Days after the last GSW
  date are filled with the GSW value moved by the day-to-day change of
  Treasury constant-maturity yields from FRED.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from macro_dsge.data.observables import hp_trend
from macro_dsge.data.sources import read_gsw_table, to_quarterly
from macro_dsge.paths import CONFIG_DIR


@dataclass
class ProxyValue:
    observable: str
    date: pd.Timestamp          # quarter start
    value: float                # model units, bias-corrected
    noise_var: float
    raw_value: float
    bias: float
    coverage: str               # how much of the quarter the inputs cover
    desc: str
    inputs_last: dict[str, str] = field(default_factory=dict)


def load_proxy_config(path: Path | None = None) -> dict:
    path = path or CONFIG_DIR / "proxies.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# helpers


def quarter_of(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.to_period("Q").start_time


def _combine(raw: dict[str, pd.Series], names: list[str], how: str | None) -> pd.Series:
    series = [raw[n] for n in names]
    if len(series) == 1:
        return series[0]
    df = pd.concat(series, axis=1, keys=names).dropna()
    if how == "diff":
        return df[names[0]] - df[names[1]]
    if how == "product":
        return df[names[0]] * df[names[1]]
    raise ValueError(f"unknown combine {how!r}")


def population_paths(raw: dict[str, pd.Series], upto: pd.Timestamp) -> tuple[pd.Series, pd.Series]:
    """HP-filtered population level and its 100*log growth, extended to ``upto``.

    Quarters beyond the published data repeat the last filtered growth rate.
    """
    pop_q = to_quarterly(raw["CNP16OV"], "M")
    level = pd.Series(hp_trend(pop_q.values), index=pop_q.index).dropna()
    growth = 100 * np.log(level).diff()
    last_g = growth.iloc[-1]
    q = level.index[-1]
    while q < upto:
        q = q + pd.offsets.QuarterBegin(1, startingMonth=1)
        level.loc[q] = level.iloc[-1] * np.exp(last_g / 100)
        growth.loc[q] = last_g
    return level.sort_index(), growth.sort_index()


def _robust_stats(errors: pd.Series, exclude: list[pd.Timestamp]) -> tuple[float, float, int]:
    e = errors.dropna()
    e = e[~e.index.isin(exclude)]
    if len(e) < 8:
        return 0.0, float(e.var()) if len(e) > 1 else np.nan, len(e)
    return float(e.mean()), float(e.var(ddof=1)), len(e)


# --------------------------------------------------------------------------
# transforms of a partial-quarter statistic into model units


def _to_model_units(kind: str, stat: float, prev_mean: float | None, q: pd.Timestamp,
                    pop_level: pd.Series, pop_growth: pd.Series) -> float:
    if kind == "rate":
        return stat / 4
    if kind == "growth":
        return 100 * np.log(stat / prev_mean)
    if kind == "growth_percapita":
        return 100 * np.log(stat / prev_mean) - pop_growth.get(q, np.nan)
    if kind == "hours":
        return 100 * np.log(3 * stat / pop_level.get(q, np.nan) / 100)
    if kind == "annualized_growth_percapita":
        return 100 * np.log1p(stat / 100) / 4 - pop_growth.get(q, np.nan)
    raise ValueError(kind)


# --------------------------------------------------------------------------
# methods


def _expected_average(window: pd.Series, frac: float, rest: str | None) -> float:
    """Estimate of the quarter's average from the days in ``window``.

    ``frac`` is the share of the quarter that ``window`` covers. With
    ``rest = "last"`` the remaining share is filled with the latest value.
    """
    if not len(window):
        return np.nan
    mean = float(window.mean())
    if rest is None:
        return mean
    if rest != "last":
        raise ValueError(f"unknown rest {rest!r}")
    return frac * mean + (1 - frac) * float(window.iloc[-1])


def _quarter_share(q: pd.Timestamp, last_day: pd.Timestamp) -> float:
    end_q = q + pd.offsets.QuarterBegin(1, startingMonth=1)
    return min(1.0, ((last_day - q).days + 1) / (end_q - q).days)


def _partial_average(series: pd.Series, q: pd.Timestamp, frac: float, rest: str | None = None) -> float:
    end_q = q + pd.offsets.QuarterBegin(1, startingMonth=1)
    cutoff = q + (end_q - q) * frac
    window = series[(series.index >= q) & (series.index < cutoff)]
    return _expected_average(window, frac, rest)


def bridge(base: pd.Series, daily: pd.Series) -> pd.Series:
    """``base`` extended past its last date with the day-to-day changes of ``daily``."""
    base, daily = base.dropna(), daily.dropna()
    if base.empty or daily.empty:
        return base
    last = base.index.max()
    anchor = daily[daily.index <= last]
    tail = daily[daily.index > last]
    if anchor.empty or tail.empty:
        return base
    return pd.concat([base, base.iloc[-1] + (tail - anchor.iloc[-1])])


def _months_in(series: pd.Series, q: pd.Timestamp, k: int) -> pd.Series:
    end_q = q + pd.offsets.QuarterBegin(1, startingMonth=1)
    inside = series[(series.index >= q) & (series.index < end_q)]
    return inside.iloc[:k]


def _quarter_mean(series: pd.Series, q: pd.Timestamp) -> float:
    end_q = q + pd.offsets.QuarterBegin(1, startingMonth=1)
    inside = series[(series.index >= q) & (series.index < end_q)]
    return float(inside.mean()) if len(inside) else np.nan


def build_proxies(
    official: pd.DataFrame,
    raw: dict[str, pd.Series],
    as_of: pd.Timestamp,
    config: dict | None = None,
) -> list[ProxyValue]:
    """Proxies for every observable quarter not yet published, up to ``as_of``."""
    config = config or load_proxy_config()
    settings = config.get("settings", {})
    exclude = [pd.Timestamp(d) for d in settings.get("error_exclude", [])]
    hist_start = pd.Timestamp(settings.get("error_history_start", "1990-01-01"))
    current_q = quarter_of(as_of)
    pop_level, pop_growth = population_paths(raw, current_q)
    out: list[ProxyValue] = []

    for name, spec in config["proxy"].items():
        method = spec["method"]
        if method == "policy_path":
            out.extend(_policy_path(spec, official, as_of, raw))
            continue
        obs = name
        col = official[obs] if obs in official else pd.Series(dtype=float)
        last_official = col.dropna().index.max() if col.notna().any() else official.index[0]
        targets = pd.date_range(last_official + pd.offsets.QuarterBegin(1, startingMonth=1), current_q, freq="QS")
        if len(targets) == 0:
            continue
        series = _combine(raw, spec["series"], spec.get("combine"))
        bridged_from = None
        if spec.get("bridge") and spec["bridge"] in raw:
            last_base = series.dropna().index.max()
            series = bridge(series, raw[spec["bridge"]])
            if series.index.max() > last_base:
                bridged_from = last_base
        kind = spec["transform"]
        rest = spec.get("rest")
        history = col.loc[hist_start:].dropna()

        for q in targets:
            if method == "partial_average":
                end_q = q + pd.offsets.QuarterBegin(1, startingMonth=1)
                avail = series[(series.index >= q) & (series.index < end_q)]
                if avail.empty:
                    continue
                last_day = avail.index.max()
                frac = _quarter_share(q, last_day)
                stat = _expected_average(avail, frac, rest)
                value = _to_model_units(kind, stat, None, q, pop_level, pop_growth)
                hist = pd.Series({
                    hq: _to_model_units(kind, _partial_average(series, hq, frac, rest), None, hq, pop_level, pop_growth)
                    for hq in history.index
                })
                coverage = f"{len(avail)} 个交易日（季度进度 {frac:.0%}）"
                if rest == "last" and frac < 1:
                    coverage += "，其余按最新值"
                if bridged_from is not None:
                    coverage += f"，{bridged_from.date()} 之后按 {spec['bridge']} 的日变动延伸"
                inputs_last = {"/".join(spec["series"]): str(last_day.date())}
            elif method in ("partial_growth", "partial_level"):
                months = _months_in(series, q, 3)
                k = len(months)
                if k == 0:
                    continue
                prev_q = q - pd.offsets.QuarterBegin(1, startingMonth=1)
                prev_mean = _quarter_mean(series, prev_q)
                value = _to_model_units(kind, float(months.mean()), prev_mean, q, pop_level, pop_growth)

                def hist_value(hq: pd.Timestamp) -> float:
                    m = _months_in(series, hq, k)
                    pm = _quarter_mean(series, hq - pd.offsets.QuarterBegin(1, startingMonth=1))
                    return _to_model_units(kind, float(m.mean()), pm, hq, pop_level, pop_growth) if len(m) == k else np.nan

                hist = pd.Series({hq: hist_value(hq) for hq in history.index})
                coverage = f"{k}/3 个月"
                inputs_last = {"/".join(spec["series"]): str(months.index.max().date())}
            elif method == "nowcast":
                nowcast = series.get(q, np.nan)
                if np.isnan(nowcast):
                    continue
                value = _to_model_units(kind, float(nowcast), None, q, pop_level, pop_growth)
                hist = pd.Series({
                    hq: _to_model_units(kind, float(series[hq]), None, hq, pop_level, pop_growth)
                    for hq in history.index if hq in series.index
                })
                end_q = q + pd.offsets.QuarterBegin(1, startingMonth=1)
                frac = float(np.clip((as_of - q).days / (end_q - q).days, 0, 1))
                rmse = spec["rmse_start"] + (spec["rmse_final"] - spec["rmse_start"]) * frac
                coverage = f"GDPNow（季度进度 {frac:.0%}）"
                inputs_last = {"GDPNOW": str(q.date())}
            else:
                raise ValueError(f"unknown proxy method {method}")

            errors = hist - history.reindex(hist.index)
            bias, var, n = _robust_stats(errors, exclude)
            if method == "nowcast":
                var = (rmse / 4) ** 2   # annualized pp → quarterly units
            if not np.isfinite(value) or not np.isfinite(var):
                continue
            out.append(ProxyValue(
                observable=obs, date=q, value=value - bias, noise_var=var,
                raw_value=value, bias=bias, coverage=coverage,
                desc=spec.get("desc", ""), inputs_last=inputs_last,
            ))
    return out


# --------------------------------------------------------------------------
# expected policy-rate path from the GSW curve


def svensson_zero(m: np.ndarray, b0, b1, b2, b3, t1, t2) -> np.ndarray:
    """Svensson zero-coupon yield (percent, continuously compounded)."""
    m = np.asarray(m, float)
    x1, x2 = m / t1, m / t2
    f1 = (1 - np.exp(-x1)) / x1
    f2 = f1 - np.exp(-x1)
    f3 = (1 - np.exp(-x2)) / x2 - np.exp(-x2)
    return b0 + b1 * f1 + b2 * f2 + b3 * f3


def gsw_forward_paths(horizons: int, start: pd.Timestamp) -> pd.DataFrame:
    """Daily average forward rate (annual %) for quarters 1..horizons ahead."""
    gsw = read_gsw_table()
    gsw = gsw.loc[start:, ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]].dropna()
    # Pre-1980s rows use the Nelson-Siegel form (BETA3 = 0); TAU2 then is irrelevant.
    out = {}
    for h in range(1, horizons + 1):
        m1, m2 = (h - 0.5) / 4, (h + 0.5) / 4
        y1 = svensson_zero(m1, *gsw.values.T)
        y2 = svensson_zero(m2, *gsw.values.T)
        out[f"obs_nominalrate{h}"] = (y2 * m2 - y1 * m1) / (m2 - m1)
    return pd.DataFrame(out, index=gsw.index)


# Treasury constant-maturity yields used to carry the GSW forwards past the last GSW date.
CMT_SERIES = {0.25: "DGS3MO", 0.5: "DGS6MO", 1.0: "DGS1", 2.0: "DGS2"}


def cmt_forward_paths(raw: dict[str, pd.Series], horizons: int) -> pd.DataFrame:
    """The same quarter-ahead forwards as ``gsw_forward_paths``, from FRED CMT yields.

    Yields are interpolated linearly in maturity (flat below 3 months). Only
    the day-to-day changes are used, so the par-versus-zero difference drops out.
    """
    if any(sid not in raw for sid in CMT_SERIES.values()):
        return pd.DataFrame()
    curve = pd.concat({m: raw[sid] for m, sid in CMT_SERIES.items()}, axis=1).dropna()
    mats = np.array(list(CMT_SERIES))
    out = {}
    for h in range(1, horizons + 1):
        m1, m2 = (h - 0.5) / 4, (h + 0.5) / 4
        y1 = np.array([np.interp(m1, mats, row) for row in curve.values])
        y2 = np.array([np.interp(m2, mats, row) for row in curve.values])
        out[f"obs_nominalrate{h}"] = (y2 * m2 - y1 * m1) / (m2 - m1)
    return pd.DataFrame(out, index=curve.index)


def _policy_path(spec: dict, official: pd.DataFrame, as_of: pd.Timestamp,
                 raw: dict[str, pd.Series] | None = None) -> list[ProxyValue]:
    start = pd.Timestamp(spec.get("history_start", "2008-10-01"))
    horizons = int(spec.get("horizons", 6))
    fwd = gsw_forward_paths(horizons, start)
    # The live file simply ends where the Fed has published; a backdated run must also
    # respect the publication lag (the backtest sets lag_bdays).
    lag = int(spec.get("lag_bdays", 0))
    fwd = fwd[fwd.index <= (as_of - pd.offsets.BDay(lag) if lag else as_of)]
    if fwd.empty:
        return []
    gsw_last = fwd.index.max()
    if spec.get("bridge") == "cmt" and raw is not None:
        cmt = cmt_forward_paths({k: v[v.index <= as_of] for k, v in raw.items()}, horizons)
        if not cmt.empty and cmt.index.max() > gsw_last:
            fwd = pd.DataFrame({c: bridge(fwd[c], cmt[c]) for c in fwd.columns})
    rest = spec.get("rest")
    noise_var = (spec.get("noise_annual_bp", 15) / 100 / 4) ** 2
    current_q = quarter_of(as_of)
    out = []
    for q, grp in fwd.groupby(fwd.index.to_period("Q")):
        qs = q.start_time
        last_day = grp.index.max()
        partial = qs == current_q
        frac = _quarter_share(qs, last_day)
        coverage = f"{len(grp)} 个交易日（当季进行中）" if partial else "整季"
        if partial and rest == "last" and frac < 1:
            coverage += "，其余按最新值"
        if last_day > gsw_last:
            coverage += f"，{gsw_last.date()} 之后按国债收益率日变动延伸"
        inputs_last = {"GSW": str(min(last_day, gsw_last).date())}
        if last_day > gsw_last:
            inputs_last["/".join(CMT_SERIES.values())] = str(last_day.date())
        for col in fwd.columns:
            if col in official and pd.notna(official.at[qs, col] if qs in official.index else np.nan):
                continue
            val = _expected_average(grp[col], frac, rest if partial else None) / 4
            out.append(ProxyValue(
                observable=col, date=qs, value=val, noise_var=noise_var, raw_value=val, bias=0.0,
                coverage=coverage, desc=spec.get("desc", ""), inputs_last=inputs_last,
            ))
    return out
