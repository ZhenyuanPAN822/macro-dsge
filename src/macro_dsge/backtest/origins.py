"""One model run per origin day, shared by the four checks of config/dsge_value.toml.

For every quarterly origin D (last NYSE trading day of January, April, July, October)
the model is filtered on the quarterly information set of D: official complete-quarter
data as published by D, the parameter vintage estimated before D, no current-quarter
proxies. One run gives

- the forecasts of GDP growth, core PCE inflation and the policy rate (and those of the
  statistical benchmarks fitted to the same data),
- the filtered path of the states over the whole history as it looked on D (the
  training features of the long-sample return test),
- the real-time state estimates for the reliability check.

A second set of origins (the 15th of each quarter's second month) runs the model as the
daily job does, with the current-quarter proxies, for the comparison with the SPF.

    uv run --group backtest python -m macro_dsge.backtest.origins [--workers 10]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
import tomllib
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from macro_dsge.backtest.benchmarks import ar_forecast, bvar_forecast, naive_forecast
from macro_dsge.backtest.features import decision_days
from macro_dsge.paths import CONFIG_DIR, DATA_DIR, RAW_DIR

CONFIG_FILE = CONFIG_DIR / "dsge_value.toml"
OUT_DIR = DATA_DIR / "backtest" / "value"
TARGETS = {"gdp": "obs_gdp", "corepce": "obs_corepce", "ffr": "obs_nominalrate"}
BVAR_VARS = ["obs_gdp", "obs_hours", "obs_wages", "obs_gdpdeflator", "obs_corepce", "obs_nominalrate",
             "obs_consumption", "obs_investment", "obs_spread"]
BVAR_OWN_MEAN = {"obs_gdp": 0.0, "obs_wages": 0.0, "obs_consumption": 0.0, "obs_investment": 0.0,
                 "obs_hours": 1.0, "obs_gdpdeflator": 1.0, "obs_corepce": 1.0, "obs_nominalrate": 1.0,
                 "obs_spread": 1.0}
STATE_SERIES = ["agg_output_gap", "anc_natural_rate", "hh_real_rate_gap", "anc_inflation_target"]
MAX_STEPS = 9          # quarters after T; h = step - 1


def load_config() -> dict:
    return tomllib.loads(CONFIG_FILE.read_text(encoding="utf-8"))


def config_hash() -> str:
    return hashlib.sha256(CONFIG_FILE.read_bytes()).hexdigest()[:12]


def quarter_start(day: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(day).to_period("Q").start_time


def shift_quarter(q: pd.Timestamp, k: int) -> pd.Timestamp:
    return (pd.Timestamp(q).to_period("Q") + k).start_time


def month_ends(first: str, last: str) -> list[pd.Timestamp]:
    """Last NYSE trading day of every month from ``first``'s month through ``last``'s."""
    days = decision_days(first, str((pd.Timestamp(last) + pd.offsets.MonthEnd(0)).date()))
    return [d for d in days if d <= pd.Timestamp(last)]


def quarterly_origins(first: str, last: str) -> list[pd.Timestamp]:
    return [d for d in month_ends(first, last) if d.month in (1, 4, 7, 10)]


def spf_origins(first: str, last: str) -> list[pd.Timestamp]:
    from macro_dsge.data.vintages import spf_release

    quarters = pd.date_range(quarter_start(first), quarter_start(last), freq="QS")
    return [d for d in spf_release(quarters) if d <= pd.Timestamp(last)]


def covid_exclude() -> pd.DatetimeIndex:
    from macro_dsge.backtest.params import ESTIMATION_EXCLUDE

    return ESTIMATION_EXCLUDE


# --------------------------------------------------------------------------
# the quarterly information set


def quarterly_data(pit, bundle, day: pd.Timestamp):
    """Official complete-quarter data as published by ``day``, through the quarter before
    ``day``'s; the expected policy path for completed quarters once the ZLB is known."""
    from macro_dsge.backtest.pit import EXCLUDED_OBSERVABLES, ZLB_KNOWN, _blank
    from macro_dsge.pipeline import assemble_data, official_data

    day = pd.Timestamp(day)
    raw = pit.raw(day)
    last = shift_quarter(quarter_start(day), -1)
    data = official_data(bundle, raw, pit.specs, end=last)
    path = [c for c in data.frame.columns if c.startswith("obs_nominalrate") and c != "obs_nominalrate"]
    if day >= ZLB_KNOWN:
        full, _ = assemble_data(bundle, raw, pit.specs, day, copy.deepcopy(pit.proxy_config))
        for c in path:
            data.frame[c] = full.frame[c].reindex(data.frame.index)
    else:
        data.frame[path] = np.nan
    _blank(data, EXCLUDED_OBSERVABLES)
    return data, raw


def population_growth(raw: dict, specs: dict, last: pd.Timestamp) -> float:
    """Mean quarterly log growth (%) of HP-filtered population over the latest 4 quarters."""
    from macro_dsge.data.observables import hp_trend, quarterly_levels

    pop = quarterly_levels(raw, specs)["CNP16OV"]
    trend = pd.Series(hp_trend(pop.to_numpy()), index=pop.index).loc[:last].dropna()
    return float((100 * np.log(trend).diff()).iloc[-4:].mean())


def log_gdp(raw: dict, specs: dict, last: pd.Timestamp, *, per_capita: bool) -> pd.Series:
    """100 * log real GDP (per head of HP-filtered population if asked), complete quarters."""
    from macro_dsge.data.observables import hp_trend, quarterly_levels

    lv = quarterly_levels(raw, specs)
    y = lv["GDP"] / lv["GDPDEF"]
    if per_capita:
        y = y / pd.Series(hp_trend(lv["CNP16OV"].to_numpy()), index=lv.index)
    return (100 * np.log(y)).loc[:last].dropna()


def one_sided_hp(y: pd.Series, lam: float = 1600.0, min_obs: int = 12) -> pd.Series:
    """HP gap of each quarter using data through that quarter only."""
    from macro_dsge.data.observables import hp_trend

    v = y.to_numpy(float)
    out = np.full(len(v), np.nan)
    for i in range(min_obs - 1, len(v)):
        out[i] = v[i] - hp_trend(v[:i + 1], lam)[-1]
    return pd.Series(out, index=y.index)


def average_rate_weights(b, quarters: int = 40) -> tuple[np.ndarray, float]:
    """Weights on the state for the average expected policy rate over the next ``quarters``
    quarters, annual % (same as ``bond.expected_avg_rate``)."""
    i = b.pseudo.index("NominalFFR")
    w, c = b.ZZ_pseudo[i], b.DD_pseudo[i]
    acc, wk = np.zeros_like(w), w @ b.TTT
    for _ in range(quarters):
        acc += wk
        wk = wk @ b.TTT
    return 4 * acc / quarters, float(4 * c)


def model_forecasts(b, state: np.ndarray, steps: int, *, include_current: bool) -> dict[str, np.ndarray]:
    """Observation-equation forecasts (model units) of the targets, ``steps`` quarters on.
    With ``include_current`` the first value is the fitted value at the state's own quarter."""
    out = {k: [] for k in TARGETS}
    s = np.asarray(state, float)
    for step in range(steps + 1):
        if step or include_current:
            for k, obs in TARGETS.items():
                i = b.observables.index(obs)
                out[k].append(float(b.ZZ[i] @ s + b.DD[i]))
        s = b.TTT @ s
    return {k: np.asarray(v[:steps]) for k, v in out.items()}


def to_annual(target: str, values: np.ndarray, pop_growth: float) -> np.ndarray:
    """Model units (quarterly %) to the reported target (annualised %)."""
    return 4 * (values + pop_growth) if target == "gdp" else 4 * values


# --------------------------------------------------------------------------
# workers


def _run_quarterly(day: pd.Timestamp, bundle_file: str, cfg: dict, final: bool) -> dict:
    from macro_dsge.agents import INDICATORS, indicator_weights
    from macro_dsge.backtest import features as fm
    from macro_dsge.pipeline import run_smoother

    pit = fm._PIT
    b = pit.bundle_for(fm._bundle(bundle_file), day)
    data, raw = quarterly_data(pit, b, day)
    res = run_smoother(b, data)
    last = data.dates[-1]
    fc = cfg["forecast"]["models"]
    exclude = covid_exclude()

    popg = population_growth(raw, pit.specs, last)
    targets = pd.date_range(shift_quarter(last, 1), periods=MAX_STEPS, freq="QS")
    rows = []
    dsge = model_forecasts(b, res.filtered[-1], MAX_STEPS, include_current=False)
    frame = data.frame
    bvar = bvar_forecast(frame.loc[fc["bvar_start"]:, BVAR_VARS], last, MAX_STEPS, lags=fc["bvar_lags"],
                         tight=fc["bvar_tightness"], cross=fc["bvar_cross"], decay=fc["bvar_decay"],
                         own_mean=BVAR_OWN_MEAN, exclude=exclude)
    naive_q = {"gdp": fc["naive_gdp_quarters"], "corepce": fc["naive_corepce_quarters"], "ffr": 1}
    for k, obs in TARGETS.items():
        by_model = {
            "dsge_q": dsge[k],
            "naive": naive_forecast(frame[obs], last, MAX_STEPS, naive_q[k]),
            "ar": ar_forecast(frame[obs], last, MAX_STEPS, max_lag=fc["ar_max_lag"],
                              window=fc["ar_window_quarters"], exclude=exclude),
            "bvar": bvar[obs].to_numpy(),
        }
        for model, vals in by_model.items():
            for step, (q, v) in enumerate(zip(targets, to_annual(k, vals, popg)), start=1):
                rows.append({"origin": day, "set": "same_info", "model": model, "target": k,
                             "quarter": q, "h": step - 1, "value": float(v)})

    w40, c40 = average_rate_weights(b)
    weights = {i.id: indicator_weights(i, b) for i in INDICATORS if i.id in STATE_SERIES}
    paths = pd.DataFrame(index=data.dates)
    for sid, wt in weights.items():
        paths[f"{sid}.f"] = res.filtered @ wt.w + wt.c
    paths["rate40.f"] = res.filtered @ w40 + c40
    paths["hp_gap_pc"] = one_sided_hp(log_gdp(raw, pit.specs, last, per_capita=True),
                                      cfg["reliability"]["hp_lambda"]).reindex(data.dates)
    from macro_dsge.data.observables import hp_trend

    y_agg = log_gdp(raw, pit.specs, last, per_capita=False)
    hp_last = float(y_agg.iloc[-1] - hp_trend(y_agg.to_numpy(), cfg["reliability"]["hp_lambda"])[-1])
    out = {"kind": "q", "origin": day, "last": last, "forecasts": rows, "paths": paths,
           "hp_rt": (y_agg.index[-1], hp_last),
           "meta": {"bundle": bundle_file.rsplit("/", 1)[-1], "loglik": float(res.loglik),
                    "pop_growth": popg, "last_gdp": str(frame["obs_gdp"].last_valid_index().date())}}
    if final:
        fin = pd.DataFrame(index=data.dates)
        for sid, wt in weights.items():
            fin[f"{sid}.s"] = res.smoothed @ wt.w + wt.c
            fin[f"{sid}.f"] = paths[f"{sid}.f"]
        i = b.observables.index("obs_tfp")
        fin["tfp_model"] = res.smoothed @ b.ZZ[i] + b.DD[i]
        fin["hp_gap_final"] = (y_agg - hp_trend(y_agg.to_numpy(), cfg["reliability"]["hp_lambda"])).reindex(data.dates)
        out["final"] = fin
    return out


def _run_spf(day: pd.Timestamp, bundle_file: str) -> dict:
    from macro_dsge.backtest import features as fm
    from macro_dsge.pipeline import run_smoother

    pit = fm._PIT
    b = pit.bundle_for(fm._bundle(bundle_file), day)
    data = pit.model_data(b, day)
    res = run_smoother(b, data)
    q0 = data.dates[-1]
    assert q0 == quarter_start(day)
    popg = population_growth(pit.raw(day), pit.specs, shift_quarter(q0, -1))
    fc = model_forecasts(b, res.smoothed[-1], MAX_STEPS, include_current=True)
    rows = []
    for k in TARGETS:
        for h, v in enumerate(to_annual(k, fc[k], popg)):
            rows.append({"origin": day, "set": "spf", "model": "dsge_full", "target": k,
                         "quarter": shift_quarter(q0, h), "h": h, "value": float(v)})
    return {"kind": "spf", "origin": day, "forecasts": rows}


def target_actuals(raw: dict, specs: dict) -> pd.DataFrame:
    """Annualised log growth of real GDP and of the core PCE price index, by quarter."""
    from macro_dsge.data.observables import quarterly_levels

    lv = quarterly_levels(raw, specs)
    out = pd.DataFrame({"gdp": 400 * np.log(lv["GDP"] / lv["GDPDEF"]).diff(),
                        "corepce": 400 * np.log(lv["PCEPILFE"]).diff()})
    if "DFF" in lv:
        out["ffr"] = lv["DFF"]
    return out


def _run_actual(day: pd.Timestamp) -> dict:
    from macro_dsge.backtest import features as fm

    pit = fm._PIT
    a = target_actuals(pit.raw(day), pit.specs)[["gdp", "corepce"]]
    return {"kind": "actual", "day": day, "values": a.iloc[-8:]}


def _worker_init():
    from threadpoolctl import threadpool_limits

    from macro_dsge.backtest import features as fm

    threadpool_limits(1)
    fm._init_worker()


def _dispatch(job):
    kind = job[0]
    if kind == "q":
        return _run_quarterly(*job[1:])
    if kind == "spf":
        return _run_spf(*job[1:])
    return _run_actual(job[1])


# --------------------------------------------------------------------------
# SPF forecasts


def spf_forecasts(first: str, last: str, horizons: list[int]) -> pd.DataFrame:
    """SPF mean forecasts, annualised log growth, by survey quarter and horizon."""
    path = RAW_DIR / "spf" / "meanLevel.xlsx"
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gdp = pd.read_excel(path, sheet_name="RGDP")
        core = pd.read_excel(path, sheet_name="COREPCE")
    for sheet, target in ((gdp, "gdp"), (core, "corepce")):
        for _, r in sheet.iterrows():
            q0 = pd.Timestamp(year=int(r["YEAR"]), month=3 * int(r["QUARTER"]) - 2, day=1)
            if not (quarter_start(first) <= q0 <= quarter_start(last)):
                continue
            for h in horizons:
                if target == "gdp":
                    a, b = r.get(f"RGDP{h + 1}"), r.get(f"RGDP{h + 2}")
                    v = 400 * np.log(b / a) if pd.notna(a) and pd.notna(b) else np.nan
                else:
                    x = r.get(f"COREPCE{h + 2}")
                    v = 100 * np.log1p(x / 100) if pd.notna(x) else np.nan
                if pd.notna(v):
                    rows.append({"origin": q0 + pd.DateOffset(months=1, days=14), "set": "spf", "model": "spf",
                                 "target": target, "quarter": shift_quarter(q0, h), "h": h, "value": float(v)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------


def build(workers: int = 10) -> None:
    from macro_dsge.backtest.params import bundle_path, vintage_dates, vintage_for
    from macro_dsge.data.sources import load_all, load_series_specs

    cfg = load_config()
    first, last = cfg["common"]["first_origin"], cfg["common"]["last_origin"]
    vintages = [v for v in vintage_dates() if bundle_path(v).exists()]
    bundle_of = lambda d: str(bundle_path(vintage_for(d, vintages)))  # noqa: E731
    q_days = quarterly_origins(first, last)
    jobs = [("q", d, bundle_of(d), cfg, d == q_days[-1]) for d in q_days]
    jobs += [("spf", d, bundle_of(d)) for d in spf_origins(first, last)]
    jobs += [("actual", d) for d in month_ends(first, last)]
    t = time.time()
    with ProcessPoolExecutor(workers, initializer=_worker_init) as pool:
        results = list(pool.map(_dispatch, jobs, chunksize=2))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fc = pd.DataFrame([r for res in results if res["kind"] in ("q", "spf") for r in res["forecasts"]])
    spf = spf_forecasts(first, last, cfg["forecast"]["models"]["spf_horizons"])
    fc = pd.concat([fc, spf[spf["origin"] <= pd.Timestamp(last)]], ignore_index=True)
    fc.to_csv(OUT_DIR / "forecasts.csv", index=False)

    q_res = [r for r in results if r["kind"] == "q"]
    paths = pd.concat([r["paths"].assign(origin=r["origin"]).rename_axis("quarter").reset_index() for r in q_res])
    paths.to_csv(OUT_DIR / "paths.csv", index=False)
    pd.DataFrame([{"origin": r["origin"], "quarter": r["hp_rt"][0], "hp_gap_rt": r["hp_rt"][1]} for r in q_res]
                 ).to_csv(OUT_DIR / "hp_realtime.csv", index=False)
    next(r for r in q_res if "final" in r)["final"].rename_axis("quarter").to_csv(OUT_DIR / "final.csv")
    (OUT_DIR / "origins_meta.json").write_text(json.dumps(
        {str(r["origin"].date()): dict(r["meta"], last=str(r["last"].date())) for r in q_res}, indent=1))

    # actuals: the first month-end at which a quarter's value can be computed, and today's data
    firsts: dict[tuple[str, pd.Timestamp], tuple[pd.Timestamp, float]] = {}
    for r in sorted((r for r in results if r["kind"] == "actual"), key=lambda r: r["day"]):
        for col in ("gdp", "corepce"):
            for q, v in r["values"][col].dropna().items():
                firsts.setdefault((col, q), (r["day"], float(v)))
    specs = load_series_specs()
    latest = target_actuals(load_all(specs), specs)
    acts = latest.rename(columns={"gdp": "gdp.latest", "corepce": "corepce.latest"})
    for col in ("gdp", "corepce"):
        acts[f"{col}.first"] = pd.Series({q: v for (c, q), (_, v) in firsts.items() if c == col})
        acts[f"{col}.first_day"] = pd.Series({q: d for (c, q), (d, _) in firsts.items() if c == col})
    acts.loc["2000-10-01":].rename_axis("quarter").to_csv(OUT_DIR / "actuals.csv")
    print(f"{len(q_res)} quarterly origins, {sum(r['kind'] == 'spf' for r in results)} SPF origins, "
          f"{len(fc)} forecasts → {OUT_DIR} ({(time.time() - t) / 60:.1f} min)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args(argv)
    build(args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
