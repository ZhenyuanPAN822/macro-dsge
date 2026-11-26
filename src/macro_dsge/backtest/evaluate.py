"""Turn predictions into portfolios and measure them (out of sample only)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------
# portfolios. All returns are monthly decimals in excess of the T-bill rate,
# indexed by decision day (the month they are earned is the following one).


def timing_weights(pred: pd.Series) -> pd.Series:
    return (pred > 0).astype(float)


def timing_returns(weights: pd.Series, market_excess: pd.Series, cost_bps: float) -> tuple[pd.Series, pd.Series]:
    turnover = weights.diff().abs().fillna(weights.abs())
    gross = weights * market_excess.reindex(weights.index)
    return gross - turnover * cost_bps / 1e4, turnover


def topk_weights(scores: pd.DataFrame, k: int) -> pd.DataFrame:
    """Equal weights on the k highest scores per row (rows: days, columns: assets)."""
    rank = scores.rank(axis=1, ascending=False, method="first")
    return (rank <= k).astype(float) / k


def portfolio_returns(weights: pd.DataFrame, asset_excess: pd.DataFrame, cost_bps: float) -> tuple[pd.Series, pd.Series]:
    w = weights.fillna(0.0)
    turnover = w.diff().abs().sum(axis=1)
    turnover.iloc[0] = w.iloc[0].abs().sum()
    gross = (w * asset_excess.reindex(w.index)[w.columns]).sum(axis=1)
    return gross - turnover * cost_bps / 1e4, turnover


# --------------------------------------------------------------------------
# metrics


def summary(excess: pd.Series, rf: pd.Series, turnover: pd.Series | None = None) -> dict:
    x = excess.dropna()
    total = x + rf.reindex(x.index).fillna(0.0)
    wealth = (1 + total).cumprod()
    dd = wealth / wealth.cummax() - 1
    years = len(x) / 12
    out = {
        "months": int(len(x)),
        "ann_return": float(wealth.iloc[-1] ** (1 / years) - 1) if years > 0 else np.nan,
        "ann_excess_mean": float(x.mean() * 12),
        "ann_vol": float(x.std(ddof=1) * math.sqrt(12)),
        "sharpe": float(x.mean() / x.std(ddof=1) * math.sqrt(12)) if x.std(ddof=1) > 0 else np.nan,
        "max_drawdown": float(dd.min()),
        "skew": float(stats.skew(x)),
        "kurtosis": float(stats.kurtosis(x, fisher=False)),
    }
    if turnover is not None:
        out["turnover_per_year"] = float(turnover.reindex(x.index).sum() / years)
    return out


def oos_r2(pred: pd.Series, actual: pd.Series, bench: pd.Series) -> float:
    """Campbell-Thompson out-of-sample R^2 against a benchmark forecast."""
    idx = actual.dropna().index.intersection(pred.index).intersection(bench.index)
    a, p, b = actual[idx], pred[idx], bench[idx]
    return float(1 - ((a - p) ** 2).sum() / ((a - b) ** 2).sum())


def clark_west(pred: pd.Series, actual: pd.Series, bench: pd.Series) -> dict:
    """Clark-West (2007) MSPE-adjusted test that the model beats the nested benchmark."""
    idx = actual.dropna().index.intersection(pred.index).intersection(bench.index)
    a, p, b = actual[idx], pred[idx], bench[idx]
    f = (a - b) ** 2 - ((a - p) ** 2 - (b - p) ** 2)
    n = len(f)
    lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    t = f.mean() / math.sqrt(_newey_west_var(f.to_numpy(), lags) / n)
    return {"t": float(t), "p_one_sided": float(1 - stats.norm.cdf(t))}


def _newey_west_var(x: np.ndarray, lags: int) -> float:
    x = x - x.mean()
    n = len(x)
    v = x @ x / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        v += 2 * w * (x[k:] @ x[:-k]) / n
    return float(v)


def stationary_bootstrap_p(active: pd.Series, *, reps: int = 5000, mean_block: float = 6.0,
                           seed: int = 0) -> float:
    """One-sided p-value that the mean active return is <= 0 (Politis-Romano)."""
    x = active.dropna().to_numpy()
    n = len(x)
    rng = np.random.default_rng(seed)
    centered = x - x.mean()
    p_new = 1 / mean_block
    stats_ = np.empty(reps)
    for r in range(reps):
        idx = np.empty(n, dtype=int)
        idx[0] = rng.integers(n)
        new = rng.random(n) < p_new
        jumps = rng.integers(n, size=n)
        for t in range(1, n):
            idx[t] = jumps[t] if new[t] else (idx[t - 1] + 1) % n
        stats_[r] = centered[idx].mean()
    return float((stats_ >= x.mean()).mean())


def deflated_sharpe(active: pd.Series, n_trials: int, trial_sharpes: list[float]) -> dict:
    """Bailey & Lopez de Prado (2014): probability the true Sharpe exceeds the best of
    ``n_trials`` unskilled ones. Monthly Sharpe, non-annualized inside the formula."""
    x = active.dropna()
    n = len(x)
    sr = x.mean() / x.std(ddof=1)
    g3 = stats.skew(x)
    g4 = stats.kurtosis(x, fisher=False)
    var_sr = np.var(np.asarray(trial_sharpes) / math.sqrt(12), ddof=1) if len(trial_sharpes) > 1 else 0.0
    emc = 0.5772156649
    if n_trials > 1 and var_sr > 0:
        sr0 = math.sqrt(var_sr) * ((1 - emc) * stats.norm.ppf(1 - 1 / n_trials)
                                   + emc * stats.norm.ppf(1 - 1 / (n_trials * math.e)))
    else:
        sr0 = 0.0
    z = (sr - sr0) * math.sqrt(n - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return {"sharpe_annual": float(sr * math.sqrt(12)), "benchmark_sharpe_annual": float(sr0 * math.sqrt(12)),
            "dsr": float(stats.norm.cdf(z))}
