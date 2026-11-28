"""Statistical forecasting benchmarks for the DSGE forecast comparison (config/dsge_value.toml).

All of them see exactly what the model sees in the quarterly information set: the
official observables in model units as known on the origin day, through quarter ``last``.
A series whose latest quarters are not published yet is forecast from its own last value
(AR, naive) or filled with the VAR's one-step forecast (BVAR).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _tail_block(y: pd.Series) -> pd.Series:
    """The last run of consecutive non-missing quarters."""
    y = y.loc[:y.last_valid_index()]
    gaps = np.flatnonzero(y.isna().to_numpy())
    return y.iloc[gaps[-1] + 1:] if len(gaps) else y


def _steps_from(end: pd.Timestamp, last: pd.Timestamp, steps: int) -> int:
    """Iterations needed from a series ending at ``end`` to cover ``steps`` quarters after ``last``."""
    return steps + (last.to_period("Q") - end.to_period("Q")).n


def naive_forecast(y: pd.Series, last: pd.Timestamp, steps: int, quarters: int) -> np.ndarray:
    """The mean of the latest ``quarters`` published values, for every horizon."""
    y = y.loc[:last].dropna()
    return np.full(steps, float(y.iloc[-quarters:].mean()))


def _lagged(v: np.ndarray, p: int, rows: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(rows))] + [v[rows - k] for k in range(1, p + 1)])


def ar_fit(y: pd.Series, *, max_lag: int = 4, window: int = 80, exclude=()) -> np.ndarray:
    """OLS AR(p), p chosen by BIC on a common sample. Returns [const, phi_1..phi_p]."""
    v = y.to_numpy(float)
    rows = np.arange(max(max_lag, len(v) - window), len(v))
    bad = y.index.isin(pd.DatetimeIndex(exclude))
    rows = rows[[not bad[r - max_lag:r + 1].any() for r in rows]]
    best = None
    for p in range(1, max_lag + 1):
        X = _lagged(v, p, rows)
        beta, *_ = np.linalg.lstsq(X, v[rows], rcond=None)
        sse = float(((v[rows] - X @ beta) ** 2).sum())
        bic = len(rows) * np.log(sse / len(rows)) + (p + 1) * np.log(len(rows))
        if best is None or bic < best[0]:
            best = (bic, beta)
    return best[1]


def ar_forecast(y: pd.Series, last: pd.Timestamp, steps: int, *, max_lag: int = 4, window: int = 80,
                exclude=()) -> np.ndarray:
    """Iterated AR(p) forecasts for the ``steps`` quarters after ``last``."""
    y = _tail_block(y.loc[:last])
    beta = ar_fit(y, max_lag=max_lag, window=window, exclude=exclude)
    p = len(beta) - 1
    hist = list(y.to_numpy(float)[-p:])
    n = _steps_from(y.index[-1], last, steps)
    out = []
    for _ in range(n):
        nxt = beta[0] + sum(beta[k] * hist[-k] for k in range(1, p + 1))
        hist.append(nxt)
        out.append(nxt)
    return np.asarray(out[-steps:])


def bvar_fit(Y: pd.DataFrame, *, lags: int, tight: float, cross: float, decay: float,
             own_mean: dict[str, float], exclude=()) -> np.ndarray:
    """Posterior mean of a Minnesota-prior VAR, equation by equation.

    Returns B with one row per equation: [const, lag-1 block, ..., lag-``lags`` block].
    Prior sd of the coefficient on lag l of variable j in equation i is
    ``tight * (sigma_i / sigma_j) * (cross if i != j) / l**decay``; the constant is flat.
    """
    V = Y.to_numpy(float)
    n, m = V.shape
    bad = Y.index.isin(pd.DatetimeIndex(exclude)) | np.isnan(V).any(axis=1)
    rows = np.array([r for r in range(lags, n) if not bad[r - lags:r + 1].any()])
    X = np.column_stack([np.ones(len(rows))] + [V[rows - k] for k in range(1, lags + 1)])
    sigma = np.empty(m)
    for i in range(m):
        Xi = _lagged(V[:, i], lags, rows)
        b, *_ = np.linalg.lstsq(Xi, V[rows, i], rcond=None)
        sigma[i] = np.sqrt(((V[rows, i] - Xi @ b) ** 2).sum() / (len(rows) - lags - 1))
    B = np.empty((m, 1 + m * lags))
    XtX = X.T @ X
    for i, name in enumerate(Y.columns):
        prec = np.zeros(1 + m * lags)             # prior precision; 0 for the constant
        mean = np.zeros(1 + m * lags)
        for lag in range(1, lags + 1):
            for j in range(m):
                sd = tight * sigma[i] / sigma[j] * (1.0 if i == j else cross) / lag ** decay
                prec[1 + (lag - 1) * m + j] = 1.0 / sd ** 2
        mean[1 + i] = own_mean[name]
        A = XtX + sigma[i] ** 2 * np.diag(prec)
        B[i] = np.linalg.solve(A, X.T @ V[rows, i] + sigma[i] ** 2 * prec * mean)
    return B


def bvar_forecast(Y: pd.DataFrame, last: pd.Timestamp, steps: int, *, lags: int, tight: float, cross: float,
                  decay: float, own_mean: dict[str, float], exclude=()) -> pd.DataFrame:
    """Forecasts for the ``steps`` quarters after ``last``; missing values in the latest
    quarters are replaced by the VAR's own one-step forecast, published ones are kept."""
    Y = Y.loc[:last]
    B = bvar_fit(Y, lags=lags, tight=tight, cross=cross, decay=decay, own_mean=own_mean, exclude=exclude)
    V = Y.to_numpy(float).copy()
    m = V.shape[1]

    def step(hist: np.ndarray) -> np.ndarray:
        x = np.concatenate([[1.0]] + [hist[-k] for k in range(1, lags + 1)])
        return B @ x

    incomplete = np.flatnonzero(np.isnan(V).any(axis=1))
    first_gap = len(V)
    while first_gap - 1 in incomplete:            # only a ragged tail is filled
        first_gap -= 1
    if np.isnan(V[first_gap - lags:first_gap]).any():
        raise ValueError("missing values inside the VAR history")
    for r in range(first_gap, len(V)):
        fill = step(V[:r])
        V[r] = np.where(np.isnan(V[r]), fill, V[r])
    hist = V
    out = np.empty((steps, m))
    for s in range(steps):
        nxt = step(hist)
        hist = np.vstack([hist, nxt])
        out[s] = nxt
    idx = pd.date_range(last + pd.offsets.QuarterBegin(1, startingMonth=1), periods=steps, freq="QS")
    return pd.DataFrame(out, index=idx, columns=Y.columns)
