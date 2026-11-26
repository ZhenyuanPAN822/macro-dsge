"""Backtest: no information from after the decision day may reach a decision."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from macro_dsge.backtest import evaluate as ev  # noqa: E402
from macro_dsge.backtest.ml import walk_forward  # noqa: E402
from macro_dsge.backtest.params import vintage_dates, vintage_for  # noqa: E402
from macro_dsge.backtest.run import next_month  # noqa: E402

CFG = {"model": {"gbt": {"max_depth": 2, "learning_rate": 0.1, "max_iter": 20, "min_samples_leaf": 5,
                         "l2_regularization": 1.0},
                 "rf": {"n_estimators": 20, "max_depth": 3, "min_samples_leaf": 3, "max_features": 0.5}}}


def _factories():
    from macro_dsge.backtest.ml import make_models
    return make_models(CFG, 0)


def _synthetic(n=60, k=4, seed=1):
    rng = np.random.default_rng(seed)
    days = pd.DatetimeIndex([pd.offsets.BDay().rollback(d) for d in pd.date_range("2001-01-31", periods=n, freq="ME")])
    X = pd.DataFrame(rng.normal(size=(n, k)), index=days, columns=[f"f{i}" for i in range(k)])
    y = pd.Series(0.5 * X["f0"].to_numpy() + rng.normal(scale=0.5, size=n), index=days)
    return X, y


def test_predictions_do_not_depend_on_the_future():
    X, y = _synthetic()
    base = walk_forward(X, y, min_train=24, refit_month=1, factories=_factories(), winsorize=0.0).predictions
    cut = X.index[40]
    X2, y2 = X.copy(), y.copy()
    rng = np.random.default_rng(7)
    X2.loc[X2.index >= cut] = rng.normal(size=X2.loc[X2.index >= cut].shape) * 10
    # the label of the row before ``cut`` covers the month ending at ``cut``: also unknown before it
    y2.loc[y2.index >= X.index[39]] = rng.normal(size=int((y2.index >= X.index[39]).sum())) * 10
    pert = walk_forward(X2, y2, min_train=24, refit_month=1, factories=_factories(), winsorize=0.0).predictions
    before = base.index < cut
    assert before.sum() > 10
    np.testing.assert_allclose(base[before].to_numpy(), pert[before].to_numpy())
    assert not np.allclose(base[~before].to_numpy(), pert[~before].to_numpy())


def test_panel_predictions_do_not_depend_on_the_future():
    X, y = _synthetic()
    assets = ["a", "b", "c"]
    P = pd.concat({a: X for a in assets}, names=["asset"]).swaplevel().sort_index()
    P.index.names = ["decision_day", "asset"]
    for a in assets:
        P[f"is.{a}"] = (P.index.get_level_values(1) == a).astype(float)
    yp = pd.concat({a: y * (i + 1) for i, a in enumerate(assets)}, names=["asset"]).swaplevel().sort_index()
    yp.index.names = P.index.names
    base = walk_forward(P, yp, min_train=24, refit_month=1, factories=_factories(), winsorize=0.0, day_level=0)
    cut = X.index[40]
    yp2 = yp.copy()
    days = yp2.index.get_level_values(0)
    yp2[days >= X.index[39]] = 99.0
    pert = walk_forward(P, yp2, min_train=24, refit_month=1, factories=_factories(), winsorize=0.0, day_level=0)
    before = base.predictions.index.get_level_values(0) < cut
    np.testing.assert_allclose(base.predictions[before].to_numpy(), pert.predictions[before].to_numpy())
    for r in base.refits:
        assert pd.Timestamp(r["last_train"]) < r["day"]


def test_first_out_of_sample_day_has_enough_history():
    X, y = _synthetic()
    res = walk_forward(X, y, min_train=24, refit_month=1, factories=_factories(), winsorize=0.0)
    assert res.predictions.index[0] == X.index[24]
    assert res.refits[0]["n_train"] == 24


def test_parameter_vintage_is_strictly_earlier():
    vs = vintage_dates(2000, 2003)
    assert vintage_for(pd.Timestamp("2001-12-31"), vs) == pd.Timestamp("2000-12-29")
    assert vintage_for(pd.Timestamp("2002-01-31"), vs) == pd.Timestamp("2001-12-31")
    with pytest.raises(ValueError):
        vintage_for(pd.Timestamp("2000-12-29"), vs)


def test_label_is_the_following_calendar_month():
    days = pd.DatetimeIndex(["2001-03-30", "2001-12-31", "2004-02-27"])
    assert list(next_month(days).strftime("%Y-%m-%d")) == ["2001-04-30", "2002-01-31", "2004-03-31"]


def test_topk_and_costs():
    scores = pd.DataFrame([[3, 2, 1], [1, 2, 3]], columns=list("abc"),
                          index=pd.to_datetime(["2001-01-31", "2001-02-28"]))
    w = ev.topk_weights(scores, 1)
    assert w.iloc[0].tolist() == [1.0, 0.0, 0.0] and w.iloc[1].tolist() == [0.0, 0.0, 1.0]
    rets = pd.DataFrame(0.01, index=scores.index, columns=list("abc"))
    r, to = ev.portfolio_returns(w, rets, cost_bps=10)
    assert to.tolist() == [1.0, 2.0]
    assert np.allclose(r.to_numpy(), [0.01 - 0.001, 0.01 - 0.002])


# --------------------------------------------------------------------------
# point-in-time data (needs the downloaded real-time records)


def _pit():
    from macro_dsge.backtest.pit import FULL_VINTAGE_DIR, PointInTime
    from macro_dsge.data.sources import load_all, load_series_specs

    if not (FULL_VINTAGE_DIR / "meta.json").exists():
        pytest.skip("real-time records not downloaded")
    specs = load_series_specs()
    return PointInTime(specs, load_all(specs))


@pytest.mark.parametrize("day", ["2001-01-31", "2008-09-30", "2020-03-31"])
def test_point_in_time_values_were_published_by_the_day(day):
    from macro_dsge.backtest.pit import EXCLUDED_SERIES, GSW_LAG_BDAYS, UNREVISED
    from macro_dsge.data.vintages import spf_release

    pit = _pit()
    d = pd.Timestamp(day)
    raw = pit.raw(d)
    for sid, t in pit.tables.items():
        s = raw[sid]
        known = t[t["realtime_start"] <= day].dropna(subset=["value"])
        pairs = set(zip(pd.to_datetime(known["date"]), known["value"].round(6)))
        assert all((i, round(v, 6)) in pairs for i, v in s.items()), sid
    for sid in UNREVISED:
        assert raw[sid].index.max() < d
    assert raw["SVENY10"].index.max() <= d - pd.offsets.BDay(GSW_LAG_BDAYS)
    assert (spf_release(raw["CPI10"].index) <= d).all()
    for sid in EXCLUDED_SERIES:
        assert raw[sid].empty


def test_point_in_time_refuses_dates_without_records():
    pit = _pit()
    with pytest.raises(ValueError):
        pit.raw(pd.Timestamp("1999-12-31"))         # core PCE records start 2000-08
    with pytest.raises(ValueError):
        pit.raw(pd.Timestamp.today().normalize() + pd.Timedelta(days=1))   # after the download
