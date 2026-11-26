"""Walk-forward learning: fit on the past only, predict the next month.

Timing convention. A row is a decision day D (month-end close). Its label is the
return of the following month, which becomes known at the next decision day.
So when deciding at D, every row dated strictly before D has a known label and
may be used for training; nothing dated D or later may. The engine enforces
this and ``tests/test_backtest.py`` checks it by perturbing the future.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor


def make_models(cfg: dict, seed: int, n_jobs: int = 1) -> dict:
    g, r = cfg["model"]["gbt"], cfg["model"]["rf"]
    return {
        "gbt": lambda: HistGradientBoostingRegressor(
            max_depth=g["max_depth"], learning_rate=g["learning_rate"], max_iter=g["max_iter"],
            min_samples_leaf=g["min_samples_leaf"], l2_regularization=g["l2_regularization"],
            early_stopping=False, random_state=seed),
        "rf": lambda: RandomForestRegressor(
            n_estimators=r["n_estimators"], max_depth=r["max_depth"], min_samples_leaf=r["min_samples_leaf"],
            max_features=r["max_features"], random_state=seed, n_jobs=n_jobs),
    }


class Ensemble:
    """Average of the configured tree models; medians fill missing features."""

    def __init__(self, factories: dict, winsorize: float):
        self.factories = factories
        self.winsorize = winsorize

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Ensemble":
        self.columns = list(X.columns)
        self.fill = X.median()
        lo, hi = y.quantile(self.winsorize), y.quantile(1 - self.winsorize)
        yc = y.clip(lo, hi)
        Xf = X.fillna(self.fill).to_numpy()
        self.models = {k: f().fit(Xf, yc.to_numpy()) for k, f in self.factories.items()}
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xf = X[self.columns].fillna(self.fill).to_numpy()
        return np.mean([m.predict(Xf) for m in self.models.values()], axis=0)

    def importances(self) -> pd.Series:
        rf = self.models.get("rf")
        if rf is None:
            return pd.Series(dtype=float)
        return pd.Series(rf.feature_importances_, index=self.columns)


@dataclass
class WalkForwardResult:
    predictions: pd.Series                     # index: decision day (or (day, asset))
    refits: list[dict] = field(default_factory=list)
    importances: pd.DataFrame | None = None


def oos_days(days: pd.DatetimeIndex, min_train: int) -> pd.DatetimeIndex:
    """Decision days with at least ``min_train`` earlier (labelled) days."""
    return days[min_train:]


def walk_forward(X: pd.DataFrame, y: pd.Series, *, min_train: int, refit_month: int,
                 factories: dict, winsorize: float, day_level: int | None = None) -> WalkForwardResult:
    """Expanding-window fit, refit every year in ``refit_month``.

    ``X``/``y`` are indexed by decision day, or by (day, asset) with the day in
    index level ``day_level`` (pooled panel). Rows with a missing label are
    dropped from training only.
    """
    day_of = (lambda idx: idx) if day_level is None else (lambda idx: idx.get_level_values(day_level))
    days = pd.DatetimeIndex(sorted(set(day_of(X.index))))
    test_days = oos_days(days, min_train)
    preds, refits, imps = [], [], {}
    model = None
    for d in test_days:
        if model is None or d.month == refit_month:
            train = day_of(X.index) < d
            Xt, yt = X[train], y[train]
            ok = yt.notna()
            Xt, yt = Xt[ok], yt[ok]
            assert (day_of(Xt.index) < d).all()
            model = Ensemble(factories, winsorize).fit(Xt, yt)
            fit = model.predict(Xt)
            ss = float(((yt - yt.mean()) ** 2).sum())
            refits.append({"day": d, "n_train": int(len(yt)), "first_train": str(day_of(Xt.index).min().date()),
                           "last_train": str(day_of(Xt.index).max().date()),
                           "r2_in_sample": 1 - float(((yt - fit) ** 2).sum()) / ss if ss > 0 else np.nan})
            imps[d] = model.importances()
        rows = day_of(X.index) == d
        p = pd.Series(model.predict(X[rows]), index=X.index[rows])
        preds.append(p)
    return WalkForwardResult(pd.concat(preds), refits, pd.DataFrame(imps).T if imps else None)
