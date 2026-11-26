"""Treasury backtest: label arithmetic, timing of the curve, and the theory-sign learners."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from macro_dsge.backtest import bond  # noqa: E402

DAYS = pd.DatetimeIndex(["2020-01-31", "2020-02-28", "2020-03-31", "2020-04-30"])


def _flat_curve(level: float, start="2019-12-01", end="2020-05-31") -> pd.DataFrame:
    idx = pd.bdate_range(start, end)
    return pd.DataFrame({"BETA0": level, "BETA1": 0.0, "BETA2": 0.0, "BETA3": 0.0, "TAU1": 1.0, "TAU2": 1.0},
                        index=idx)


def test_flat_curve_earns_the_yield():
    curve = _flat_curve(3.0)
    rf = pd.Series(0.0, index=pd.date_range("2020-01-31", "2020-06-30", freq="ME"))
    out = bond.holding_excess(DAYS, curve, rf, 10.0)
    dt = (DAYS[1:] - DAYS[:-1]).days.to_numpy() / 365.25
    np.testing.assert_allclose(out.iloc[:-1].to_numpy(), np.exp(0.03 * dt) - 1, rtol=1e-12)
    assert np.isnan(out.iloc[-1])


def test_rising_yields_lose_money_and_bills_are_subtracted():
    curve = _flat_curve(3.0)
    curve.loc["2020-02-03":, "BETA0"] = 4.0           # yields jump one point in February
    rf = pd.Series(0.001, index=pd.date_range("2020-01-31", "2020-06-30", freq="ME"))
    out = bond.holding_excess(DAYS, curve, rf, 10.0)
    dt = (DAYS[1] - DAYS[0]).days / 365.25
    expected = np.exp((10 * 3.0 - (10 - dt) * 4.0) / 100) - 1 - 0.001
    assert out.iloc[0] == pytest.approx(expected) and out.iloc[0] < -0.08


def test_label_uses_only_the_curve_at_the_two_decision_days():
    curve = _flat_curve(3.0)
    rf = pd.Series(0.0, index=pd.date_range("2020-01-31", "2020-06-30", freq="ME"))
    base = bond.holding_excess(DAYS, curve, rf, 10.0)
    c2 = curve.copy()
    c2.loc["2020-03-02":, "BETA0"] = 9.0               # after the first label's end (2020-02-28)
    pert = bond.holding_excess(DAYS, c2, rf, 10.0)
    assert pert.iloc[0] == pytest.approx(base.iloc[0]) and pert.iloc[1] != pytest.approx(base.iloc[1])


def test_features_use_the_curve_as_published():
    curve = _flat_curve(3.0)
    feat = pd.DataFrame({"dsge.exp_ffr_avg_40q": 2.0, "dsge.agg_output_gap": -1.0}, index=DAYS)
    base = bond.bond_features(DAYS, curve, feat)
    c2 = curve.copy()
    c2.loc["2020-01-29":"2020-01-31", "BETA0"] = 9.0   # the last 3 business days before 2020-01-31
    pert = bond.bond_features(DAYS, c2, feat)
    pd.testing.assert_frame_equal(base, pert)
    assert base["tp10_model"].iloc[0] == pytest.approx(1.0) and base["fb10"].iloc[0] == pytest.approx(0.0)


def test_signed_linear_keeps_theory_signs():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = -0.5 * X[:, 0] - 0.5 * X[:, 1] + 0.1 + rng.normal(scale=0.1, size=200)
    m = bond.SignedLinear([1, -1]).fit(X, y)
    assert m.coef_[1] == pytest.approx(0.0, abs=1e-9) and m.coef_[2] < -0.4
    assert m.coef_[0] == pytest.approx(0.1, abs=0.05)


def test_monotone_trees_follow_the_sign():
    cfg = bond.load_config()
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 1))
    y = -X[:, 0] + rng.normal(scale=0.5, size=300)     # data say "down", theory says "up"
    grid = np.linspace(-2, 2, 21).reshape(-1, 1)
    for name, f in bond.factories("monotone_trees", [1], cfg).items():
        p = f().fit(X, y).predict(grid)
        assert np.all(np.diff(p) >= -1e-12), name


def test_config_lists_six_variants_with_signs():
    cfg = bond.load_config()
    assert len(cfg["variants"]["learners"]) * len(cfg["variants"]["feature_sets"]) == 6
    assert cfg["features"]["dsge"] == {"tp10_model": 1, "output_gap": -1}
    assert cfg["features"]["raw"] == {"fb10": 1}


def test_expected_rate_matches_the_models_long_rate_equation():
    from macro_dsge.bundle import load_bundle

    b = load_bundle()
    rng = np.random.default_rng(3)
    s = rng.normal(size=len(b.states))
    i = b.observables.index("obs_longrate")
    e = b.state_index("e_lr_t")
    model_long = 4 * (b.ZZ[i] @ s - b.ZZ[i, e] * s[e] + b.DD[i])    # 10-year rate without the error
    assert bond.expected_avg_rate(b, s) == pytest.approx(model_long, rel=1e-10, abs=1e-10)
