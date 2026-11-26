"""Run the pre-registered backtest end to end and write the results.

    uv run --group backtest python -m macro_dsge.backtest.run [--placebo-runs N] [--workers 10]

Needs data/backtest/features.csv (``python -m macro_dsge.backtest.features``)
and the French return files (``returns.fetch``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from macro_dsge.backtest import evaluate as ev
from macro_dsge.backtest.config import config_hash, load_config
from macro_dsge.backtest.features import FEATURE_FILE
from macro_dsge.backtest.ml import make_models, walk_forward
from macro_dsge.backtest.returns import fetch, load_returns
from macro_dsge.paths import DATA_DIR

RESULT_DIR = DATA_DIR / "backtest" / "results"


# --------------------------------------------------------------------------
# data


def next_month(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Month-end of the month after each decision day (the month its label covers)."""
    return (days.to_period("M") + 1).to_timestamp(how="end").normalize()


def feature_sets(raw: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    f = cfg["features"]
    dsge = raw[[f"dsge.{k}" for k in f["dsge_levels"]]].copy()
    for k in f["dsge_changes_3m"]:
        dsge[f"d3.dsge.{k}"] = raw[f"dsge.{k}"].diff(3)
    for g in f["gap_contributions"]:
        dsge[f"gapc.{g}"] = raw[f"gapc.{g}"]
    rawm = raw[[f"raw.{k}" for k in f["raw_macro"]]].copy()
    for k in f["raw_changes_3m"]:
        rawm[f"d3.raw.{k}"] = raw[f"raw.{k}"].diff(3)
    return {"dsge": dsge, "raw": rawm, "dsge+raw": pd.concat([dsge, rawm], axis=1)}


def labels(days: pd.DatetimeIndex, rets: dict) -> dict:
    nm = next_month(days)
    mkt = rets["market_excess"].reindex(nm)
    mkt.index = days
    ind = rets["industry_excess"].reindex(nm)
    ind.index = days
    rf = rets["rf"].reindex(nm)
    rf.index = days
    return {"market": mkt, "industries": ind, "rf": rf}


def panel(X: pd.DataFrame, ind: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Pooled (day, industry) rows: macro features + industry dummies; target = relative return."""
    assets = list(ind.columns)
    rows = []
    for a in assets:
        part = X.copy()
        for b in assets:
            part[f"is.{b}"] = float(a == b)
        part["asset"] = a
        rows.append(part)
    P = pd.concat(rows).reset_index().set_index(["decision_day", "asset"]).sort_index()
    rel = ind.sub(ind.mean(axis=1), axis=0)
    y = rel.stack(future_stack=True)
    y.index.names = ["decision_day", "asset"]
    return P, y.reindex(P.index)


# --------------------------------------------------------------------------
# one variant


def run_timing(X: pd.DataFrame, lab: dict, cfg: dict, n_jobs: int = 1):
    s = cfg["sample"]
    fac = make_models(cfg, cfg["model"]["seed"], n_jobs)
    res = walk_forward(X, lab["market"], min_train=s["min_train_months"], refit_month=s["refit_month"],
                       factories=fac, winsorize=cfg["model"]["winsorize"])
    w = ev.timing_weights(res.predictions)
    r, to = ev.timing_returns(w, lab["market"], cfg["returns"]["cost_bps"])
    return res, w, r, to


def run_rotation(X: pd.DataFrame, lab: dict, cfg: dict, n_jobs: int = 1):
    s = cfg["sample"]
    P, y = panel(X, lab["industries"])
    fac = make_models(cfg, cfg["model"]["seed"], n_jobs)
    res = walk_forward(P, y, min_train=s["min_train_months"], refit_month=s["refit_month"],
                       factories=fac, winsorize=cfg["model"]["winsorize"], day_level=0)
    scores = res.predictions.unstack("asset")
    w = ev.topk_weights(scores, cfg["strategy"]["rotation"]["top_k"])
    r, to = ev.portfolio_returns(w, lab["industries"], cfg["returns"]["cost_bps"])
    return res, scores, w, r, to


# --------------------------------------------------------------------------
# placebo: the same pipeline with the labels shifted in time (no real signal)


def _shift(frame, k: int):
    vals = np.roll(frame.to_numpy(), k, axis=0)
    return type(frame)(vals, index=frame.index, **({"columns": frame.columns} if hasattr(frame, "columns") else {}))


_P = {}


def _placebo_init(X, lab, cfg):
    # one thread per worker: the tree models otherwise start a thread per core in every
    # worker, and 10 workers x 12 threads spend most of their time switching
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
    _P.update(X=X, lab=lab, cfg=cfg)


def _placebo_one(args):
    kind, k = args
    X, lab, cfg = _P["X"], _P["lab"], _P["cfg"]
    shifted = {"market": _shift(lab["market"], k), "industries": _shift(lab["industries"], k), "rf": lab["rf"]}
    if kind == "timing":
        _, _, r, _ = run_timing(X, shifted, cfg)
        active = r - shifted["market"].reindex(r.index)
    else:
        _, _, _, r, _ = run_rotation(X, shifted, cfg)
        active = r - shifted["industries"].reindex(r.index).mean(axis=1)
    return float(active.mean() / active.std(ddof=1) * np.sqrt(12))


def placebo(kind: str, X, lab, cfg, runs: int, workers: int) -> list[float]:
    rng = np.random.default_rng(cfg["model"]["seed"])
    n = int(lab["market"].notna().sum())
    block = cfg["placebo"]["block_months"]
    shifts = rng.integers(block, n - block, size=runs)
    with ProcessPoolExecutor(workers, initializer=_placebo_init, initargs=(X, lab, cfg)) as pool:
        return list(pool.map(_placebo_one, [(kind, int(k)) for k in shifts]))


# --------------------------------------------------------------------------
# main


def subperiods(active: pd.Series, strat: pd.Series, bench: pd.Series) -> list[dict]:
    out = []
    earned = next_month(pd.DatetimeIndex(active.index))     # split by the month the return is earned
    for a, b in [("2008-01-01", "2013-12-31"), ("2014-01-01", "2019-12-31"), ("2020-01-01", "2026-12-31")]:
        m = (earned >= a) & (earned <= b)
        x = active[m].dropna()
        if len(x) < 12:
            continue
        out.append({"period": f"{a[:4]}–{min(int(b[:4]), earned[m].max().year)}", "months": int(len(x)),
                    "active_ann": float(x.mean() * 12),
                    "strategy_sharpe": float(strat[m].mean() / strat[m].std() * np.sqrt(12)),
                    "benchmark_sharpe": float(bench[m].mean() / bench[m].std() * np.sqrt(12))})
    return out


def main(argv: list[str] | None = None) -> int:
    global RESULT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--placebo-runs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--features", default=str(FEATURE_FILE))
    ap.add_argument("--out", default=str(RESULT_DIR))
    args = ap.parse_args(argv)
    RESULT_DIR = Path(args.out)
    t0 = time.time()
    cfg = load_config()
    fetch()
    rets = load_returns()
    raw = pd.read_csv(args.features, index_col=0, parse_dates=True)
    raw = raw[raw.index >= cfg["sample"]["first_decision"]]
    lab = labels(raw.index, rets)
    keep = lab["market"].notna()           # decision days whose next month has a return
    raw = raw[keep]
    lab = {k: v[keep] for k, v in lab.items()}
    sets = feature_sets(raw, cfg)
    cost = cfg["returns"]["cost_bps"]
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # prevailing-mean benchmark forecast: average market excess return of every month
    # completed by the decision day, since 1926 (known at the time)
    mkt_hist = rets["market_excess"]
    prevailing = pd.Series({d: mkt_hist[mkt_hist.index <= d.to_period("M").to_timestamp(how="end")].mean()
                            for d in raw.index})

    out = {"config_hash": config_hash(), "variants": {}, "benchmarks": {}}
    series = {}

    # ---- timing
    for name, X in sets.items():
        res, w, r, to = run_timing(X, lab, cfg, n_jobs=args.workers)
        mkt = lab["market"].reindex(r.index)
        active = r - mkt
        out["variants"][f"timing:{name}"] = {
            "strategy": ev.summary(r, lab["rf"], to),
            "active": {"ann_mean": float(active.mean() * 12),
                       "info_ratio": float(active.mean() / active.std() * np.sqrt(12)),
                       "bootstrap_p": ev.stationary_bootstrap_p(active)},
            "oos_r2_vs_prevailing_mean": ev.oos_r2(res.predictions, lab["market"], prevailing),
            "clark_west": ev.clark_west(res.predictions, lab["market"], prevailing),
            "hit_rate": float(((res.predictions > 0) == (lab["market"].reindex(res.predictions.index) > 0)).mean()),
            "share_invested": float(w.mean()),
            "refits": res.refits,
            "subperiods": subperiods(active, r, mkt),
        }
        series[f"timing:{name}"] = r
        series[f"timing:{name}:weight"] = w
        series[f"timing:{name}:pred"] = res.predictions
        if res.importances is not None:
            res.importances.mean().sort_values(ascending=False).to_csv(RESULT_DIR / f"importance_timing_{name}.csv")
        print(f"timing:{name} done ({time.time() - t0:.0f}s)", flush=True)

    oos = series["timing:dsge"].index
    bh = lab["market"].reindex(oos)
    out["benchmarks"]["buy_and_hold"] = ev.summary(bh, lab["rf"])
    # 10-month moving average of the total-return index (known at the decision day)
    tr = (1 + rets["market_excess"] + rets["rf"]).cumprod()
    month_end = oos.to_period("M").to_timestamp(how="end").normalize()
    w_sma = (tr >= tr.rolling(10).mean()).astype(float).reindex(month_end)
    w_sma.index = oos
    r_sma, to_sma = ev.timing_returns(w_sma, lab["market"], cost)
    out["benchmarks"]["sma10_timing"] = ev.summary(r_sma, lab["rf"], to_sma)
    series["buy_and_hold"] = bh
    series["sma10_timing"] = r_sma

    # ---- rotation
    ind = lab["industries"]
    for name, X in sets.items():
        res, scores, w, r, to = run_rotation(X, lab, cfg, n_jobs=args.workers)
        ew = ind.reindex(r.index).mean(axis=1)
        active = r - ew
        k = cfg["strategy"]["rotation"]["top_k"]
        bottom = (scores.rank(axis=1, ascending=True, method="first") <= k).astype(float) / k
        ls = (w * ind.reindex(w.index)).sum(axis=1) - (bottom * ind.reindex(w.index)).sum(axis=1)
        out["variants"][f"rotation:{name}"] = {
            "strategy": ev.summary(r, lab["rf"], to),
            "active": {"ann_mean": float(active.mean() * 12),
                       "info_ratio": float(active.mean() / active.std() * np.sqrt(12)),
                       "bootstrap_p": ev.stationary_bootstrap_p(active)},
            "long_short_top_minus_bottom": {"ann_mean": float(ls.mean() * 12),
                                            "t": float(ls.mean() / ls.std() * np.sqrt(len(ls)))},
            "refits": res.refits,
            "subperiods": subperiods(active, r, ew),
        }
        series[f"rotation:{name}"] = r
        w.to_csv(RESULT_DIR / f"weights_rotation_{name}.csv")
        if res.importances is not None:
            res.importances.mean().sort_values(ascending=False).to_csv(RESULT_DIR / f"importance_rotation_{name}.csv")
        print(f"rotation:{name} done ({time.time() - t0:.0f}s)", flush=True)

    oos_r = series["rotation:dsge"].index
    ew = ind.reindex(oos_r).mean(axis=1)
    out["benchmarks"]["equal_weight_industries"] = ev.summary(ew, lab["rf"])
    # 12-1 month momentum: top 3 industries by return over months t-11..t-1 (known at the decision day)
    ind_hist = rets["industry_excess"].add(rets["rf"], axis=0)
    mom = (1 + ind_hist).rolling(11).apply(np.prod, raw=True).shift(1) - 1
    mom_d = mom.reindex(oos_r.to_period("M").to_timestamp(how="end").normalize())
    mom_d.index = oos_r
    w_mom = ev.topk_weights(mom_d, cfg["strategy"]["rotation"]["top_k"])
    r_mom, to_mom = ev.portfolio_returns(w_mom, ind, cost)
    out["benchmarks"]["momentum_top3"] = ev.summary(r_mom, lab["rf"], to_mom)
    series["equal_weight_industries"] = ew
    series["momentum_top3"] = r_mom

    # ---- multiple-testing discount over the pre-registered variants
    actives = {}
    for v in cfg["variants"]["list"]:
        r = series[v]
        bench = series["buy_and_hold"] if v.startswith("timing") else series["equal_weight_industries"]
        actives[v] = (r - bench.reindex(r.index)).dropna()
    trial_sr = [a.mean() / a.std() * np.sqrt(12) for a in actives.values()]
    for v, a in actives.items():
        out["variants"][v]["deflated_sharpe_active"] = ev.deflated_sharpe(a, len(actives), trial_sr)

    # ---- placebo for the two headline DSGE variants
    runs = args.placebo_runs if args.placebo_runs is not None else cfg["placebo"]["runs"]
    if runs:
        for kind in ("timing", "rotation"):
            dist = placebo(kind, sets["dsge"], lab, cfg, runs, args.workers)
            actual = out["variants"][f"{kind}:dsge"]["active"]["info_ratio"]
            out["variants"][f"{kind}:dsge"]["placebo"] = {
                "runs": runs, "p_value": float((np.asarray(dist) >= actual).mean()),
                "quantiles": {q: float(np.quantile(dist, q)) for q in (0.05, 0.5, 0.95)}}
            pd.Series(dist).to_csv(RESULT_DIR / f"placebo_{kind}.csv", index=False)
            print(f"placebo {kind} done ({time.time() - t0:.0f}s)", flush=True)

    pd.DataFrame(series).to_csv(RESULT_DIR / "monthly.csv")
    out["oos_first"] = str(oos[0].date())
    out["oos_last_decision"] = str(oos[-1].date())
    out["elapsed_min"] = (time.time() - t0) / 60
    (RESULT_DIR / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    print(f"done in {(time.time() - t0) / 60:.1f} min → {RESULT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
