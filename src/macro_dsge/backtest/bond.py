"""US Treasury backtest: do the DSGE readings help time a 10-year zero-coupon bond?

Pre-registered in ``config/bond_backtest.toml``. Same decision days, point-in-time
features and walk-forward engine as the stock backtest (``run.py``); the learners are
a sign-constrained linear regression and the stock backtest's tree ensemble with
monotonic constraints, both using the theory signs from the config.

    uv run --group backtest python -m macro_dsge.backtest.bond --rates   # model rate path (1 min)
    uv run --group backtest python -m macro_dsge.backtest.bond --power   # power check first
    uv run --group backtest python -m macro_dsge.backtest.bond           # the backtest

Labels. A decision day D's label is the 10-year zero's holding-period return from D's
close to the next decision day's close, priced off the GSW (Svensson) curve, minus the
French one-month T-bill return of that calendar month. It is known at the next
decision day, so the walk-forward rule "train on rows dated before D" stays valid.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import tomllib
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from macro_dsge.backtest import evaluate as ev
from macro_dsge.backtest.features import FEATURE_FILE, decision_days
from macro_dsge.backtest.ml import walk_forward
from macro_dsge.backtest.returns import load_returns
from macro_dsge.backtest.run import next_month, subperiods
from macro_dsge.data.proxies import svensson_zero
from macro_dsge.data.sources import read_gsw_table
from macro_dsge.data.vintages import GSW_LAG_BDAYS
from macro_dsge.paths import CONFIG_DIR, DATA_DIR, PROJECT_ROOT

CONFIG_FILE = CONFIG_DIR / "bond_backtest.toml"
RATES_FILE = DATA_DIR / "backtest" / "bond_model_rates.csv"
RESULT_DIR = DATA_DIR / "backtest" / "bond_results"
PUBLIC_DIR = PROJECT_ROOT / "results" / "backtest" / "bond"
PARAMS = ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]


def load_config() -> dict:
    return tomllib.loads(CONFIG_FILE.read_text())


def config_hash() -> str:
    return hashlib.sha256(CONFIG_FILE.read_bytes()).hexdigest()[:12]


# --------------------------------------------------------------------------
# the curve, labels and features


def gsw_curve(table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Daily Svensson parameters. Nelson-Siegel rows (BETA3 = 0) carry a dummy TAU2."""
    g = (read_gsw_table() if table is None else table)[PARAMS].copy()
    ns = g["BETA3"] == 0
    g.loc[ns, "TAU2"] = 1.0
    return g.dropna()


def zero_yield(curve: pd.DataFrame, days, maturity) -> np.ndarray:
    """Zero yields (annual %, continuous) on the last curve date on or before each day."""
    idx = curve.index.searchsorted(pd.DatetimeIndex(days), side="right") - 1
    if (idx < 0).any():
        raise ValueError("no curve before the first requested day")
    rows = curve.iloc[idx]
    stale = (pd.DatetimeIndex(days) - rows.index).days
    if (stale > 7).any():
        raise ValueError(f"curve more than a week old for {list(pd.DatetimeIndex(days)[stale > 7].date)}")
    return svensson_zero(np.asarray(maturity, float), *rows.to_numpy().T)


def holding_excess(days: pd.DatetimeIndex, curve: pd.DataFrame, rf: pd.Series, maturity: float) -> pd.Series:
    """Excess return of an n-year zero from each decision day to the next one."""
    days = pd.DatetimeIndex(days)
    d0, d1 = days[:-1], days[1:]
    dt = (d1 - d0).days.to_numpy() / 365.25
    y0 = zero_yield(curve, d0, np.full(len(d0), maturity))
    y1 = zero_yield(curve, d1, maturity - dt)
    gross = np.exp((maturity * y0 - (maturity - dt) * y1) / 100) - 1
    bill = rf.reindex(next_month(d0)).to_numpy()
    out = pd.Series(np.append(gross - bill, np.nan), index=days)
    return out


def bond_features(days: pd.DatetimeIndex, curve: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    """The pre-registered features; curve values as published (GSW lag) on each day."""
    seen = pd.DatetimeIndex(days) - pd.offsets.BDay(GSW_LAG_BDAYS)
    n = len(days)
    y10 = zero_yield(curve, seen, np.full(n, 10.0))
    y9 = zero_yield(curve, seen, np.full(n, 9.0))
    y1 = zero_yield(curve, seen, np.full(n, 1.0))
    f = feat.reindex(days)
    return pd.DataFrame({
        "tp10_model": y10 - f["dsge.exp_ffr_avg_40q"].to_numpy(),
        "output_gap": f["dsge.agg_output_gap"].to_numpy(),
        "fb10": (10 * y10 - 9 * y9) - y1,
    }, index=days)


# --------------------------------------------------------------------------
# the model's expected policy-rate path (one more reading per decision day)


def expected_avg_rate(b, state: np.ndarray, quarters: int = 40) -> float:
    """Average expected policy rate over the next ``quarters`` quarters (annual %).

    Same weights as Model 1002's own measurement equation for the 10-year yield
    (obs_longrate = this average + the measurement error e_lr), so 10-year yield minus
    this value is the model's term premium. CCC is zero, so no intercept path.
    """
    i = b.pseudo.index("NominalFFR")
    w, c = b.ZZ_pseudo[i], b.DD_pseudo[i]
    acc, wk = np.zeros_like(w), w @ b.TTT
    for _ in range(quarters):
        acc += wk
        wk = wk @ b.TTT
    return float(4 * (acc @ state / quarters + c))


def _rate_one(args):
    from macro_dsge.backtest import features as fm
    from macro_dsge.pipeline import run_smoother

    day, bundle_file = args
    b = fm._PIT.bundle_for(fm._bundle(bundle_file), day)
    res = run_smoother(b, fm._PIT.model_data(b, day))
    return day, expected_avg_rate(b, res.smoothed[-1])


def _rate_worker_init():
    from threadpoolctl import threadpool_limits

    from macro_dsge.backtest import features as fm

    threadpool_limits(1)
    fm._init_worker()


def build_rates(workers: int) -> pd.Series:
    """The model's expected 10-year average policy rate on every decision day, with the
    same point-in-time data, parameter vintage and pre-ZLB rule as features.csv."""
    from macro_dsge.backtest.params import bundle_path, vintage_dates, vintage_for

    days = pd.read_csv(FEATURE_FILE, index_col=0, parse_dates=True).index
    vintages = [v for v in vintage_dates() if bundle_path(v).exists()]
    jobs = [(d, str(bundle_path(vintage_for(d, vintages)))) for d in days]
    with ProcessPoolExecutor(workers, initializer=_rate_worker_init) as pool:
        rows = dict(pool.map(_rate_one, jobs, chunksize=4))
    s = pd.Series(rows, name="dsge.exp_ffr_avg_40q").sort_index()
    s.index.name = "decision_day"
    s.to_frame().to_csv(RATES_FILE)
    return s


# --------------------------------------------------------------------------
# learners


class SignedLinear:
    """Least squares with each slope restricted to its theory sign (or zero)."""

    def __init__(self, signs: list[int]):
        self.signs = list(signs)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SignedLinear":
        A = np.column_stack([np.ones(len(X)), X])
        lo = [-np.inf] + [0.0 if s > 0 else -np.inf for s in self.signs]
        hi = [np.inf] + [np.inf if s > 0 else 0.0 for s in self.signs]
        self.coef_ = lsq_linear(A, y, bounds=(lo, hi)).x
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.coef_[0] + np.asarray(X) @ self.coef_[1:]


def factories(learner: str, signs: list[int], cfg: dict, n_jobs: int = 1) -> dict:
    if learner == "signed_ols":
        return {"ols": lambda: SignedLinear(signs)}
    m = cfg["model"]["monotone_trees"]
    g, r, seed = m["gbt"], m["rf"], m["seed"]
    return {
        "gbt": lambda: HistGradientBoostingRegressor(
            max_depth=g["max_depth"], learning_rate=g["learning_rate"], max_iter=g["max_iter"],
            min_samples_leaf=g["min_samples_leaf"], l2_regularization=g["l2_regularization"],
            monotonic_cst=signs, early_stopping=False, random_state=seed),
        "rf": lambda: RandomForestRegressor(
            n_estimators=r["n_estimators"], max_depth=r["max_depth"], min_samples_leaf=r["min_samples_leaf"],
            max_features=r["max_features"], monotonic_cst=signs, random_state=seed, n_jobs=n_jobs),
    }


def feature_sets(F: pd.DataFrame, cfg: dict) -> dict[str, tuple[pd.DataFrame, list[int]]]:
    d, r = cfg["features"]["dsge"], cfg["features"]["raw"]
    both = d | r
    return {name: (F[list(spec)], [int(v) for v in spec.values()])
            for name, spec in [("dsge", d), ("raw", r), ("dsge+raw", both)]}


def predict(learner: str, X: pd.DataFrame, signs: list[int], y: pd.Series, cfg: dict, n_jobs: int = 1):
    s = cfg["sample"]
    return walk_forward(X, y, min_train=s["min_train_months"], refit_month=s["refit_month"],
                        factories=factories(learner, signs, cfg, n_jobs),
                        winsorize=cfg["model"][learner]["winsorize"])


# --------------------------------------------------------------------------
# data assembly


def assemble(cfg: dict) -> dict:
    rets = load_returns()
    curve = gsw_curve()
    feat = pd.read_csv(FEATURE_FILE, index_col=0, parse_dates=True)
    if not RATES_FILE.exists():
        raise SystemExit("no bond_model_rates.csv: run `python -m macro_dsge.backtest.bond --rates` first")
    rates = pd.read_csv(RATES_FILE, index_col=0, parse_dates=True)
    if not rates.index.equals(feat.index):
        raise SystemExit("bond_model_rates.csv is out of date with features.csv: rebuild it with --rates")
    feat = feat.join(rates)
    days = pd.DatetimeIndex(feat.index[feat.index >= cfg["sample"]["first_decision"]])
    n = cfg["asset"]["maturity_years"]
    y = holding_excess(days, curve, rets["rf"], n)
    keep = y.notna() & rets["rf"].reindex(next_month(days)).notna().to_numpy()
    days, y = days[keep], y[keep]
    F = bond_features(days, curve, feat)
    # history since 1971 for the prevailing mean and the momentum benchmark (returns only)
    hist_days = pd.DatetimeIndex(decision_days(cfg["asset"]["history_start"], str(days[-1].date())))
    hist_days = hist_days.union(days)
    hist = holding_excess(hist_days, curve, rets["rf"], n)
    prevailing = pd.Series({d: hist[hist.index < d].dropna().mean() for d in days})
    mom = pd.Series({d: float(np.prod(1 + hist[hist.index < d].dropna().iloc[-12:]) - 1) for d in days})
    return {"days": days, "y": y, "F": F, "prevailing": prevailing, "momentum": mom, "rf": rets["rf"]}


# --------------------------------------------------------------------------
# placebo and power


_P: dict = {}


def _init(data, cfg):
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)                   # see run._placebo_init
    _P.update(data=data, cfg=cfg)


def _placebo_one(args) -> float:
    learner, name, k = args
    data, cfg = _P["data"], _P["cfg"]
    X, signs = feature_sets(data["F"], cfg)[name]
    ys = pd.Series(np.roll(data["y"].to_numpy(), k), index=data["y"].index)
    res = predict(learner, X, signs, ys, cfg)
    w = ev.timing_weights(res.predictions)
    r, _ = ev.timing_returns(w, ys, cfg["asset"]["cost_bps"])
    active = r - ys.reindex(r.index)
    return float(active.mean() / active.std(ddof=1) * np.sqrt(12))


def placebo(learner: str, name: str, data: dict, cfg: dict, workers: int) -> list[float]:
    t = cfg["tests"]
    n = len(data["y"])
    rng = np.random.default_rng(cfg["model"]["monotone_trees"]["seed"])
    shifts = rng.integers(t["placebo_block_months"], n - t["placebo_block_months"], size=t["placebo_runs"])
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(data, cfg)) as pool:
        return list(pool.map(_placebo_one, [(learner, name, int(k)) for k in shifts]))


def power(data: dict, cfg: dict) -> dict:
    """Detection rate for a synthetic feature of known strength (uses only y, not the real features' fit)."""
    y, prev = data["y"], data["prevailing"]
    X0, signs0 = feature_sets(data["F"], cfg)["dsge"]
    out = []
    for rho in cfg["power"]["rhos"]:
        for learner in cfg["variants"]["learners"]:
            rows = []
            for seed in range(cfg["power"]["seeds"]):
                rng = np.random.default_rng(5000 + seed)
                z = ((y - y.mean()) / y.std()).to_numpy()
                X = X0.copy()
                X["synthetic"] = rho * z + np.sqrt(1 - rho ** 2) * rng.normal(size=len(y))
                res = predict(learner, X, signs0 + [1], y, cfg, n_jobs=8)
                rows.append((ev.oos_r2(res.predictions, y, prev),
                             ev.clark_west(res.predictions, y, prev)["p_one_sided"]))
            a = np.array(rows)
            item = {"rho": rho, "true_r2": rho ** 2, "learner": learner, "seeds": len(rows),
                    "oos_r2_mean": float(a[:, 0].mean()), "detected": int((a[:, 1] < 0.05).sum())}
            out.append(item)
            print(f"power rho={rho:.2f} (R²≈{rho ** 2:.2%}) {learner}: OOS R² {item['oos_r2_mean']:+.3f}, "
                  f"detected {item['detected']}/{len(rows)}", flush=True)
    return {"config_hash": config_hash(), "results": out}


# --------------------------------------------------------------------------
# main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", action="store_true", help="compute the model's expected rate path first")
    ap.add_argument("--power", action="store_true", help="run only the pre-registered power check")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--placebo-runs", type=int, default=None)
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    cfg = load_config()
    if args.placebo_runs is not None:
        cfg["tests"]["placebo_runs"] = args.placebo_runs
    t0 = time.time()
    if args.rates:
        s = build_rates(args.workers)
        print(f"model rate path for {len(s)} decision days → {RATES_FILE} ({time.time() - t0:.0f}s)")
        return 0
    data = assemble(cfg)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    if args.power:
        out = power(data, cfg)
        (RESULT_DIR / "power.json").write_text(json.dumps(out, indent=1))
        shutil.copy2(RESULT_DIR / "power.json", PUBLIC_DIR / "power.json")
        print(f"power check done in {(time.time() - t0) / 60:.1f} min")
        return 0

    y, prev, cost = data["y"], data["prevailing"], cfg["asset"]["cost_bps"]
    out = {"config_hash": config_hash(), "variants": {}, "benchmarks": {}}
    series = {}
    for learner in cfg["variants"]["learners"]:
        for name, (X, signs) in feature_sets(data["F"], cfg).items():
            res = predict(learner, X, signs, y, cfg, n_jobs=args.workers)
            w = ev.timing_weights(res.predictions)
            r, to = ev.timing_returns(w, y, cost)
            bh = y.reindex(r.index)
            active = r - bh
            key = f"{learner}:{name}"
            out["variants"][key] = {
                "strategy": ev.summary(r, data["rf"].reindex(next_month(r.index)).set_axis(r.index), to),
                "active": {"ann_mean": float(active.mean() * 12),
                           "info_ratio": float(active.mean() / active.std() * np.sqrt(12)),
                           "bootstrap_p": ev.stationary_bootstrap_p(active)},
                "oos_r2_vs_prevailing_mean": ev.oos_r2(res.predictions, y, prev),
                "clark_west": ev.clark_west(res.predictions, y, prev),
                "hit_rate": float(((res.predictions > 0) == (y.reindex(res.predictions.index) > 0)).mean()),
                "share_invested": float(w.mean()),
                "refits": [{k: (str(v.date()) if isinstance(v, pd.Timestamp) else v) for k, v in f.items()}
                           for f in res.refits],
                "subperiods": subperiods(active, r, bh),
            }
            series[key] = r
            series[f"{key}:weight"] = w
            series[f"{key}:pred"] = res.predictions
            print(f"{key} done ({time.time() - t0:.0f}s)", flush=True)

    oos = series[f"signed_ols:dsge"].index
    rfm = data["rf"].reindex(next_month(oos)).set_axis(oos)
    bh = y.reindex(oos)
    series["buy_and_hold"] = bh
    out["benchmarks"]["buy_and_hold"] = ev.summary(bh, rfm)
    wm = (data["momentum"].reindex(oos) > 0).astype(float)
    rm, tom = ev.timing_returns(wm, y, cost)
    series["tsmom12"] = rm
    out["benchmarks"]["tsmom12"] = ev.summary(rm, rfm, tom)

    keys = list(out["variants"])
    sharpes = [out["variants"][k]["active"]["info_ratio"] for k in keys]
    for k in keys:
        active = series[k] - bh
        out["variants"][k]["deflated_sharpe_active"] = ev.deflated_sharpe(active, len(keys), sharpes)

    for learner in cfg["variants"]["learners"]:
        key = f"{learner}:dsge"
        dist = placebo(learner, "dsge", data, cfg, args.workers)
        pd.Series(dist, name="info_ratio").to_csv(RESULT_DIR / f"placebo_{learner}_dsge.csv", index=False)
        actual = out["variants"][key]["active"]["info_ratio"]
        out["variants"][key]["placebo"] = {"runs": len(dist), "p_value": float(np.mean(np.array(dist) >= actual)),
                                           "quantiles": {q: float(np.quantile(dist, q)) for q in (0.05, 0.5, 0.95)}}
        print(f"placebo {key} done ({time.time() - t0:.0f}s)", flush=True)

    out["oos_first"] = str(oos[0].date())
    out["oos_last_decision"] = str(oos[-1].date())
    out["elapsed_min"] = (time.time() - t0) / 60
    (RESULT_DIR / "summary.json").write_text(json.dumps(out, indent=1, default=str))
    pd.DataFrame(series).to_csv(RESULT_DIR / "monthly.csv")
    data["F"].assign(label=y).to_csv(RESULT_DIR / "features_and_labels.csv")
    for f in ["summary.json", "monthly.csv", *[p.name for p in RESULT_DIR.glob("placebo_*.csv")]]:
        shutil.copy2(RESULT_DIR / f, PUBLIC_DIR / f)
    print(f"done in {out['elapsed_min']:.1f} min → {RESULT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
