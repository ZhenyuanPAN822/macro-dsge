"""Check 4 of config/dsge_value.toml: do the model's states carry information about
asset returns? Long training sample, one or two theory-signed variables, quarterly holding.

At every quarterly decision day D the whole history of filtered states is recomputed with
the data and parameters of D (``origins.py``), so the regression can train on every quarter
since 1965 without using anything published after D.

    uv run --group backtest python -m macro_dsge.backtest.longsample --power   # first
    uv run --group backtest python -m macro_dsge.backtest.longsample
"""

from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np
import pandas as pd
from scipy import stats

from macro_dsge.backtest import evaluate as ev
from macro_dsge.backtest.bond import SignedLinear, gsw_curve, zero_yield
from macro_dsge.backtest.features import decision_days
from macro_dsge.backtest.forecast import holm
from macro_dsge.backtest.origins import OUT_DIR, config_hash, load_config, shift_quarter
from macro_dsge.backtest.returns import load_returns
from macro_dsge.data.vintages import GSW_LAG_BDAYS

RESULT_FILE = OUT_DIR / "returns_results.json"
POWER_FILE = OUT_DIR / "returns_power.json"
PERIODS = 4            # decisions per year


# --------------------------------------------------------------------------
# rows, labels and the curve features


def row_days(first_row: str, last_row: str) -> pd.Series:
    """Decision day of every row (quarter): the last NYSE trading day of the month after it ends."""
    quarters = pd.date_range(first_row, last_row, freq="QS")
    ends = [q + pd.offsets.MonthEnd(4) for q in quarters]
    days = decision_days(str(ends[0].date()), str(ends[-1].date()))
    by_month = {(d.year, d.month): d for d in days}
    return pd.Series([by_month[(e.year, e.month)] for e in ends], index=quarters)


def compound(monthly: pd.Series, day: pd.Timestamp, months: int = 3) -> float:
    """Compounded return over the ``months`` calendar months after ``day``'s month (NaN if incomplete)."""
    month_end = pd.Timestamp(day) + pd.offsets.MonthEnd(0)      # a decision day can fall before the calendar month-end
    idx = [month_end + pd.offsets.MonthEnd(k) for k in range(1, months + 1)]
    vals = monthly.reindex(idx)
    return float(np.prod(1 + vals.to_numpy()) - 1) if vals.notna().all() else np.nan


def stock_labels(days: pd.Series, rets: dict) -> pd.DataFrame:
    total = rets["market_excess"] + rets["rf"]
    bill = pd.Series({q: compound(rets["rf"], d) for q, d in days.items()})
    asset = pd.Series({q: compound(total, d) for q, d in days.items()})
    return pd.DataFrame({"excess": asset - bill, "bill": bill})


def bond_labels(days: pd.Series, rets: dict, curve: pd.DataFrame, maturity: float = 10.0) -> pd.DataFrame:
    """Excess return of the 10-year zero from each decision day to the next one."""
    d = pd.DatetimeIndex(days.to_numpy())
    d0, d1 = d[:-1], d[1:]
    dt = (d1 - d0).days.to_numpy() / 365.25
    y0 = zero_yield(curve, d0, np.full(len(d0), maturity))
    y1 = zero_yield(curve, d1, maturity - dt)
    gross = np.append(np.exp((maturity * y0 - (maturity - dt) * y1) / 100) - 1, np.nan)
    bill = pd.Series({q: compound(rets["rf"], day) for q, day in days.items()})
    return pd.DataFrame({"excess": pd.Series(gross, index=days.index) - bill, "bill": bill})


def curve_features(days: pd.Series, curve: pd.DataFrame) -> pd.DataFrame:
    """Yields as published on each row's decision day (GSW lag)."""
    seen = pd.DatetimeIndex(days.to_numpy()) - pd.offsets.BDay(GSW_LAG_BDAYS)
    n = len(seen)
    y10 = zero_yield(curve, seen, np.full(n, 10.0))
    y9 = zero_yield(curve, seen, np.full(n, 9.0))
    y1 = zero_yield(curve, seen, np.full(n, 1.0))
    return pd.DataFrame({"y10": y10, "fb10": (10 * y10 - 9 * y9) - y1}, index=days.index)


def origin_features(path: pd.DataFrame, curve_f: pd.DataFrame) -> pd.DataFrame:
    """The registered features for every row, as they looked on one origin day."""
    # GDP of the latest quarter is occasionally not out yet (shutdowns): keep the last published HP gap
    f = pd.DataFrame({"gap": path["agg_output_gap.f"], "hp_gap": path["hp_gap_pc"].ffill(limit=2)})
    f["tp10"] = curve_f["y10"].reindex(f.index) - path["rate40.f"]
    f["fb10"] = curve_f["fb10"].reindex(f.index)
    return f


def variants(cfg: dict, asset: str) -> dict[str, dict[str, int]]:
    spec = cfg["returns"]["features"][asset]
    sets = {"dsge": dict(spec["dsge"]), "raw": dict(spec["raw"]), "dsge+raw": dict(spec["dsge"]) | dict(spec["raw"])}
    return {k: sets[k] for k in cfg["returns"]["features"]["feature_sets"]}


# --------------------------------------------------------------------------
# statistics


def ols(x: np.ndarray, y: np.ndarray, nw_lags: int = 4) -> dict:
    """OLS with an intercept; plain and Newey-West t-values of each slope."""
    X = np.column_stack([np.ones(len(y)), x])
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    u = y - X @ beta
    n, k = X.shape
    se = np.sqrt(np.diag(xtx_inv) * (u @ u) / (n - k))
    g = X * u[:, None]
    S = g.T @ g / n
    for lag in range(1, nw_lags + 1):
        w = 1 - lag / (nw_lags + 1)
        c = g[lag:].T @ g[:-lag] / n
        S += w * (c + c.T)
    se_nw = np.sqrt(np.diag(n * xtx_inv @ S @ xtx_inv))
    r2 = 1 - (u @ u) / ((y - y.mean()) @ (y - y.mean()))
    return {"beta": beta, "t": beta / se, "t_nw": beta / se_nw, "r2": float(r2), "resid": u}


def predictive_bootstrap(x: np.ndarray, y: np.ndarray, sign: int, *, reps: int, seed: int = 0) -> dict:
    """One-sided test that x predicts the following return y with the given sign.

    Null: no predictability, x an AR(1) (Kendall-corrected) whose innovations are drawn
    together with the return residuals of the same period, so the Stambaugh bias of a
    persistent regressor is in the null distribution.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    fit = ols(x, y)
    rho = np.polyfit(x[:-1], x[1:], 1)[0]
    rho_c = min(rho + (1 + 3 * rho) / n, 0.999)
    c = x[1:].mean() - rho_c * x[:-1].mean()
    v = x[1:] - c - rho_c * x[:-1]              # innovation of x over the period y[:-1] is earned
    u = fit["resid"]
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n - 1, size=(reps, n - 1))
    vs, us = v[pick], u[:-1][pick]
    xs = np.empty((reps, n))
    xs[:, 0] = x[0]
    for t in range(1, n):
        xs[:, t] = c + rho_c * xs[:, t - 1] + vs[:, t - 1]
    ys = y.mean() + np.column_stack([us, u[rng.integers(0, n, size=reps)]])
    xc = xs - xs.mean(axis=1, keepdims=True)
    yc = ys - ys.mean(axis=1, keepdims=True)
    sxx = (xc ** 2).sum(axis=1)
    b = (xc * yc).sum(axis=1) / sxx
    resid = yc - b[:, None] * xc
    t_star = b / np.sqrt((resid ** 2).sum(axis=1) / (n - 2) / sxx)
    t_obs = fit["t"][1]
    p = float((sign * t_star >= sign * t_obs).mean())
    return {"n": n, "slope": float(fit["beta"][1]), "t": float(t_obs), "t_nw": float(fit["t_nw"][1]),
            "r2": fit["r2"], "rho": float(rho), "corr_innovations": float(np.corrcoef(u[:-1], v)[0, 1]),
            "p_one_sided": p, "bootstrap_mean_t": float(t_star.mean())}


def amihud_hurvich(x: np.ndarray, y: np.ndarray, sign: int) -> dict:
    """Amihud & Hurvich (2004) reduced-bias test that x predicts the following return y.

    The innovation of x, computed with the bias-corrected AR(1) coefficient, is added to
    the predictive regression; the slope's standard error also carries the estimation
    error of the AR(1) coefficient. One-sided p-value in the direction of ``sign``.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    x0, x1, yy = x[:-1], x[1:], y[:-1]
    xc = x0 - x0.mean()
    rho = float(xc @ (x1 - x1.mean()) / (xc @ xc))
    rho_c = rho + (1 + 3 * rho) / n + 3 * (1 + 3 * rho) / n ** 2
    v = x1 - (x1.mean() - rho_c * x0.mean()) - rho_c * x0
    X = np.column_stack([np.ones(n - 1), x0, v])
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ yy
    e = yy - X @ beta
    var_b = (e @ e) / (n - 4) * xtx_inv[1, 1]
    var_rho = ((x1 - x1.mean() - rho * xc) ** 2).sum() / (n - 3) / (xc @ xc)
    se = math.sqrt(beta[2] ** 2 * (1 + 3 / n + 9 / n ** 2) ** 2 * var_rho + var_b)
    t = float(beta[1] / se)
    return {"slope": float(beta[1]), "t": t, "p_one_sided": float(1 - stats.norm.cdf(sign * t)),
            "rho_corrected": float(rho_c), "innovation_loading": float(beta[2])}


def summary(excess: pd.Series, bill: pd.Series, turnover: pd.Series | None = None) -> dict:
    x = excess.dropna()
    total = x + bill.reindex(x.index)
    wealth = (1 + total).cumprod()
    years = len(x) / PERIODS
    out = {"quarters": int(len(x)), "ann_return": float(wealth.iloc[-1] ** (1 / years) - 1),
           "ann_vol": float(x.std(ddof=1) * math.sqrt(PERIODS)),
           "sharpe": float(x.mean() / x.std(ddof=1) * math.sqrt(PERIODS)) if x.std(ddof=1) > 0 else float("nan"),
           "max_drawdown": float((wealth / wealth.cummax() - 1).min())}
    if turnover is not None:
        out["turnover_per_year"] = float(turnover.reindex(x.index).sum() / years)
    return out


def deflated_sharpe(active: pd.Series, n_trials: int, trial_sharpes_annual: list[float]) -> dict:
    """``evaluate.deflated_sharpe`` for quarterly returns."""
    x = active.dropna()
    n, sd = len(x), x.std(ddof=1)
    if sd == 0:
        return {"sharpe_annual": 0.0, "dsr": float("nan")}
    sr = x.mean() / sd
    var_sr = np.var(np.asarray(trial_sharpes_annual) / math.sqrt(PERIODS), ddof=1)
    emc = 0.5772156649
    sr0 = math.sqrt(var_sr) * ((1 - emc) * stats.norm.ppf(1 - 1 / n_trials)
                               + emc * stats.norm.ppf(1 - 1 / (n_trials * math.e))) if var_sr > 0 else 0.0
    g3, g4 = stats.skew(x), stats.kurtosis(x, fisher=False)
    z = (sr - sr0) * math.sqrt(n - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return {"sharpe_annual": float(sr * math.sqrt(PERIODS)), "benchmark_sharpe_annual": float(sr0 * math.sqrt(PERIODS)),
            "dsr": float(stats.norm.cdf(z))}


# --------------------------------------------------------------------------
# the walk through the origins


def assemble(cfg: dict) -> dict:
    r = cfg["returns"]
    paths = pd.read_csv(OUT_DIR / "paths.csv", parse_dates=["quarter", "origin"])
    rets = load_returns()
    curve = gsw_curve()
    last_row = shift_quarter(pd.Timestamp(r["last_decision"]).to_period("Q").start_time, -1)
    first = min(r["assets"]["stock_first_row"], r["assets"]["bond_first_row"])
    days = row_days(first, str(last_row.date()))
    bond_days = days.loc[r["assets"]["bond_first_row"]:]
    labels = {"stock": stock_labels(days.loc[r["assets"]["stock_first_row"]:], rets),
              "bond": bond_labels(bond_days, rets, curve)}
    return {"paths": {o: g.set_index("quarter").drop(columns="origin") for o, g in paths.groupby("origin")},
            "days": days, "labels": labels, "curve_f": curve_features(bond_days, curve)}


def fit_predict(F: pd.DataFrame, y: pd.Series, signs: dict[str, int], target: pd.Timestamp, winsorize: float):
    """Sign-constrained regression on the rows before ``target`` with a known label."""
    cols = list(signs)
    train = pd.concat([F[cols], y.rename("y")], axis=1).loc[:shift_quarter(target, -1)].dropna()
    lo, hi = train["y"].quantile(winsorize), train["y"].quantile(1 - winsorize)
    model = SignedLinear(list(signs.values())).fit(train[cols].to_numpy(), train["y"].clip(lo, hi).to_numpy())
    pred = float(model.predict(F.loc[[target], cols].to_numpy())[0])
    # the prevailing mean is the same regression with every slope at zero (same winsorised labels),
    # so the model nests it and Clark-West compares like with like
    return pred, float(train["y"].clip(lo, hi).mean()), len(train), model.coef_


def real_time(cfg: dict, data: dict) -> dict:
    r = cfg["returns"]
    out: dict = {}
    series: dict[str, pd.Series] = {}
    origins = sorted(o for o in data["paths"] if o <= pd.Timestamp(r["last_decision"]))
    for asset in ("stock", "bond"):
        lab = data["labels"][asset]
        y = lab["excess"]
        cost = r["assets"][f"{asset}_cost_bps"]
        res = {}
        for name, signs in variants(cfg, asset).items():
            rows = []
            for o in origins:
                target = shift_quarter(o.to_period("Q").start_time, -1)
                F = origin_features(data["paths"][o], data["curve_f"]).loc[y.index[0]:]
                assert F.index.max() == target and data["days"][target] == o
                pred, mean, n_train, coef = fit_predict(F, y, signs, target, r["features"]["winsorize"])
                if n_train < r["real_time"]["min_train_rows"]:
                    continue
                rows.append({"quarter": target, "pred": pred, "prevailing": mean, "n_train": n_train,
                             **{f"coef.{c}": v for c, v in zip(signs, coef[1:])}})
            p = pd.DataFrame(rows).set_index("quarter")
            p = p[y.reindex(p.index).notna()]
            actual = y.reindex(p.index)
            w = (p["pred"] > 0).astype(float)
            turnover = w.diff().abs().fillna(w.abs())
            strat = w * actual - turnover * cost / 1e4
            active = strat - actual
            cell = {"n": int(len(p)), "first": str(p.index[0].date()), "last": str(p.index[-1].date()),
                    "oos_r2": ev.oos_r2(p["pred"], actual, p["prevailing"]),
                    "clark_west": ev.clark_west(p["pred"], actual, p["prevailing"]),
                    "strategy": summary(strat, lab["bill"], turnover), "share_invested": float(w.mean()),
                    "active_ann": float(active.mean() * PERIODS),
                    "info_ratio": float(active.mean() / active.std(ddof=1) * math.sqrt(PERIODS)) if active.std() > 0 else 0.0,
                    "bootstrap_p": ev.stationary_bootstrap_p(active, mean_block=2.0) if active.std() > 0 else float("nan"),
                    "coef_first": {c: float(p[f"coef.{c}"].iloc[0]) for c in signs},
                    "coef_last": {c: float(p[f"coef.{c}"].iloc[-1]) for c in signs},
                    "subperiods": {}}
            by_day = pd.DataFrame({"active": active, "pred": p["pred"], "actual": actual, "prev": p["prevailing"]})
            by_day.index = pd.DatetimeIndex(data["days"].reindex(p.index).to_numpy())    # decision day, not row quarter
            for lo, hi in r["real_time"]["subperiods"]:
                part = by_day.loc[lo:hi]
                cell["subperiods"][f"{lo[:4]}-{hi[:4]}"] = {
                    "n": int(len(part)), "active_ann": float(part["active"].mean() * PERIODS),
                    "oos_r2": ev.oos_r2(part["pred"], part["actual"], part["prev"])}
            res[name] = cell
            series[f"{asset}.{name}:strategy"] = strat
            series[f"{asset}.{name}:pred"] = p["pred"]
            series[f"{asset}.{name}:weight"] = w
        idx = next(iter(res.values()))
        sample = y.loc[idx["first"]:idx["last"]]
        res["buy_and_hold"] = {"strategy": summary(sample, lab["bill"])}
        series[f"{asset}:buy_and_hold"] = sample
        series[f"{asset}:bill"] = lab["bill"].reindex(sample.index)
        out[asset] = res
    names = [(a, v) for a in ("stock", "bond") for v in variants(cfg, a)]
    irs = [out[a][v]["info_ratio"] for a, v in names]
    for a, v in names:
        active = series[f"{a}.{v}:strategy"] - series[f"{a}:buy_and_hold"]
        out[a][v]["deflated_sharpe"] = deflated_sharpe(active, len(names), irs)
    pd.DataFrame(series).rename_axis("quarter").to_csv(OUT_DIR / "returns_quarterly.csv")
    return out


def fresh_sample(cfg: dict, data: dict) -> dict:
    """Predictive regressions on the history visible at the first origin."""
    r = cfg["returns"]
    first = min(data["paths"])
    target = shift_quarter(first.to_period("Q").start_time, -1)
    out: dict = {"origin": str(first.date())}
    pvals = {}
    for asset in ("stock", "bond"):
        y = data["labels"][asset]["excess"]
        F = origin_features(data["paths"][first], data["curve_f"]).loc[y.index[0]:shift_quarter(target, -1)]
        signs = variants(cfg, asset)["dsge+raw"]
        res = {}
        for col, sign in signs.items():
            d = pd.concat([F[col], y.rename("y")], axis=1).dropna()
            xv, yv = d[col].to_numpy(), d["y"].to_numpy()
            boot = predictive_bootstrap(xv, yv, sign, reps=r["fresh_sample"]["bootstrap_reps"])
            ah = amihud_hurvich(xv, yv, sign)
            res[col] = dict(boot, sign=sign, first=str(d.index[0].date()), last=str(d.index[-1].date()),
                            p_bootstrap=boot["p_one_sided"], p_one_sided=ah["p_one_sided"],
                            slope_reduced_bias=ah["slope"], t_reduced_bias=ah["t"], sd_x=float(xv.std(ddof=1)))
            pvals[f"{asset}.{col}"] = res[col]["p_one_sided"]
        joint_cols = list(variants(cfg, asset)["dsge"])
        if len(joint_cols) > 1:
            d = pd.concat([F[joint_cols], y.rename("y")], axis=1).dropna()
            fit = ols(d[joint_cols].to_numpy(), d["y"].to_numpy())
            res["joint_dsge"] = {"n": int(len(d)), "r2": fit["r2"],
                                 "slopes": {c: float(b) for c, b in zip(joint_cols, fit["beta"][1:])},
                                 "t_nw": {c: float(t) for c, t in zip(joint_cols, fit["t_nw"][1:])}}
        out[asset] = res
    adj = holm(pvals)
    for k, p in adj.items():
        asset, col = k.split(".")
        out[asset][col]["p_holm"] = p
    return out


# --------------------------------------------------------------------------
# power


def _signed_slope_path(x: np.ndarray, y: np.ndarray, sign: int, start: int) -> tuple[np.ndarray, np.ndarray]:
    """Expanding one-variable sign-constrained forecasts for rows ``start`` on, and the prevailing mean."""
    n = len(x)
    pred, prev = np.empty(n - start), np.empty(n - start)
    for i, t in enumerate(range(start, n)):
        xt, yt = x[:t], y[:t]
        b = np.cov(xt, yt, ddof=0)[0, 1] / xt.var()
        b = b if b * sign > 0 else 0.0
        pred[i] = yt.mean() + b * (x[t] - xt.mean())
        prev[i] = yt.mean()
    return pred, prev


def power(cfg: dict, data: dict) -> dict:
    r, pw = cfg["returns"], cfg["returns"]["power"]
    last = max(data["paths"])
    first = min(data["paths"])
    split = shift_quarter(first.to_period("Q").start_time, -2)      # last fresh-sample row
    F = origin_features(data["paths"][last], data["curve_f"])
    rng = np.random.default_rng(pw["seed"])
    out = []
    for asset, col in (("stock", "gap"), ("bond", "tp10")):
        sign = variants(cfg, asset)["dsge"][col]
        y = data["labels"][asset]["excess"]
        d = pd.concat([F[col], y.rename("y")], axis=1).dropna()
        x, sd_y = d[col].to_numpy(), float(d["y"].std())
        n_fresh = int((d.index <= split).sum())
        xz = (x - x.mean()) / x.std()
        for r2 in pw["r2"]:
            hits_fresh = hits_rt = 0
            for _ in range(pw["sims"]):
                ys = sd_y * (sign * math.sqrt(r2) * xz + math.sqrt(1 - r2) * rng.normal(size=len(x)))
                hits_fresh += amihud_hurvich(x[:n_fresh], ys[:n_fresh], sign)["p_one_sided"] < 0.05
                pred, prev = _signed_slope_path(x, ys, sign, n_fresh)
                idx = pd.RangeIndex(len(pred))
                cw = ev.clark_west(pd.Series(pred, idx), pd.Series(ys[n_fresh:], idx), pd.Series(prev, idx))
                hits_rt += cw["p_one_sided"] < 0.05
            item = {"asset": asset, "feature": col, "true_r2": r2, "sims": pw["sims"], "n_fresh": n_fresh,
                    "n_real_time": len(x) - n_fresh, "fresh_detected": hits_fresh / pw["sims"],
                    "real_time_detected": hits_rt / pw["sims"]}
            out.append(item)
            print(f"power {asset}/{col} R²={r2:.0%}: 新样本检出 {item['fresh_detected']:.0%}（n={n_fresh}），"
                  f"实时样本检出 {item['real_time_detected']:.0%}（n={item['n_real_time']}）", flush=True)
    return {"config_hash": config_hash(), "results": out}


def size_check(sims: int = 1000, seed: int = 0) -> dict:
    """Actual rejection rates at a nominal one-sided 5% (and power at a true R² of 3%) of the
    plain t-test, the null bootstrap and Amihud-Hurvich, on simulated persistent regressors
    whose innovations move with the return. Uses no real data."""
    rng = np.random.default_rng(seed)
    out = []
    cases = [(0.95, 0.8, -1, 143), (0.98, 0.8, -1, 143), (0.90, 0.3, -1, 143), (0.95, 0.3, -1, 143),
             (0.90, -0.9, 1, 116), (0.95, -0.9, 1, 116), (0.98, -0.9, 1, 116)]
    for rho, delta, sign, n in cases:
        item = {"rho": rho, "corr_innovations": delta, "sign": sign, "n": n, "sims": sims}
        for label, slope in (("size", 0.0), ("power_r2_3pct", sign * math.sqrt(0.03 / 0.97 * (1 - rho ** 2)))):
            hits = np.zeros(3)
            for _ in range(sims):
                v = rng.normal(size=n)
                u = delta * v + math.sqrt(1 - delta ** 2) * rng.normal(size=n)
                x = np.empty(n)
                x[0] = rng.normal() / math.sqrt(1 - rho ** 2)
                for t in range(1, n):
                    x[t] = rho * x[t - 1] + v[t - 1]
                y = slope * x + u
                boot = predictive_bootstrap(x, y, sign, reps=500, seed=int(rng.integers(1 << 30)))
                hits += [1 - stats.norm.cdf(sign * boot["t"]) < 0.05, boot["p_one_sided"] < 0.05,
                         amihud_hurvich(x, y, sign)["p_one_sided"] < 0.05]
            item[label] = dict(zip(("plain_t", "bootstrap", "amihud_hurvich"), (hits / sims).tolist()))
        out.append(item)
        print(f"rho={rho:.2f} corr={delta:+.1f} n={n}: 水平 " + " / ".join(f"{v:.3f}" for v in item["size"].values())
              + "   功效 " + " / ".join(f"{v:.3f}" for v in item["power_r2_3pct"].values()), flush=True)
    return {"order": ["plain_t", "bootstrap", "amihud_hurvich"], "cases": out}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--power", action="store_true", help="run only the pre-registered power check")
    ap.add_argument("--size", action="store_true", help="simulated size of the predictive-regression tests (no data)")
    args = ap.parse_args(argv)
    if args.size:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "returns_size.json").write_text(json.dumps(size_check(), indent=1))
        return 0
    cfg = load_config()
    data = assemble(cfg)
    if args.power:
        POWER_FILE.write_text(json.dumps(power(cfg, data), indent=1))
        return 0
    out = {"config_hash": config_hash(), "fresh_sample": fresh_sample(cfg, data), "real_time": real_time(cfg, data)}
    RESULT_FILE.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("新样本（第一个决策日能看到的历史）：")
    for asset in ("stock", "bond"):
        for col, v in out["fresh_sample"][asset].items():
            if col == "joint_dsge":
                continue
            print(f"  {asset}/{col:7s} n={v['n']:3d}  斜率 {v['slope']:+.4f}（理论 {v['sign']:+d}）  t_NW {v['t_nw']:+.2f}  "
                  f"R² {v['r2']:.1%}  减偏 p {v['p_one_sided']:.3f}  Holm {v['p_holm']:.3f}  自助 p {v['p_bootstrap']:.3f}")
    print("实时样本：")
    for asset in ("stock", "bond"):
        bh = out["real_time"][asset]["buy_and_hold"]["strategy"]
        print(f"  {asset} 买入持有：年化 {bh['ann_return']:.1%}  夏普 {bh['sharpe']:.2f}  回撤 {bh['max_drawdown']:.0%}")
        for name, v in out["real_time"][asset].items():
            if name == "buy_and_hold":
                continue
            s = v["strategy"]
            print(f"  {asset}/{name:9s} n={v['n']}  OOS R² {v['oos_r2']:+.1%}  CW p {v['clark_west']['p_one_sided']:.3f}  "
                  f"年化 {s['ann_return']:.1%}  夏普 {s['sharpe']:.2f}  回撤 {s['max_drawdown']:.0%}  "
                  f"持有 {v['share_invested']:.0%}  相对 {v['active_ann']:+.1%}  p {v['bootstrap_p']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
