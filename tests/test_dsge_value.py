"""The four DSGE-value checks (config/dsge_value.toml): benchmarks, tests, timing, no look-ahead."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from macro_dsge.backtest import benchmarks as bm  # noqa: E402
from macro_dsge.backtest import forecast as fe  # noqa: E402
from macro_dsge.backtest import longsample as ls  # noqa: E402
from macro_dsge.backtest import origins as og  # noqa: E402
from macro_dsge.backtest import states as st  # noqa: E402
from macro_dsge.backtest.pit import FULL_VINTAGE_DIR  # noqa: E402
from macro_dsge.bundle import load_bundle  # noqa: E402

Q = pd.date_range("1960-01-01", periods=200, freq="QS")


def _ar1(n=200, phi=0.7, c=1.0, seed=0, scale=0.3) -> pd.Series:
    rng = np.random.default_rng(seed)
    y = np.empty(n)
    y[0] = c / (1 - phi)
    for t in range(1, n):
        y[t] = c + phi * y[t - 1] + rng.normal(scale=scale)
    return pd.Series(y, index=Q[:n])


# ----------------------------------------------------------------- benchmarks


def test_ar_forecast_iterates_the_fitted_equation():
    y = _ar1()
    beta = bm.ar_fit(y, max_lag=4, window=80)
    f = bm.ar_forecast(y, y.index[-1], 3, max_lag=4, window=80)
    hist = list(y.to_numpy())
    for k in range(3):
        nxt = beta[0] + sum(beta[j] * hist[-j] for j in range(1, len(beta)))
        assert f[k] == pytest.approx(nxt)
        hist.append(nxt)
    assert abs(beta[1:].sum() - 0.7) < 0.2


def test_ar_forecast_with_an_unpublished_last_quarter_steps_from_the_last_value():
    y = _ar1()
    ragged = y.copy()
    ragged.iloc[-1] = np.nan
    full = bm.ar_forecast(y.iloc[:-1], y.index[-2], 4, max_lag=2, window=80)
    f = bm.ar_forecast(ragged, y.index[-1], 3, max_lag=2, window=80)
    np.testing.assert_allclose(f, full[1:])          # same targets, one more step from the same data


def test_ar_leaves_out_the_excluded_quarters():
    y = _ar1(seed=3)
    spike = y.copy()
    bad = y.index[150:154]
    spike.loc[bad] += 50.0
    clean = bm.ar_fit(y.drop(bad).reset_index(drop=True).set_axis(Q[:196]), max_lag=1, window=400)
    fitted = bm.ar_fit(spike, max_lag=1, window=400, exclude=bad)
    polluted = bm.ar_fit(spike, max_lag=1, window=400)
    assert abs(fitted[1] - 0.7) < 0.1 and abs(polluted[1] - fitted[1]) > 0.02
    assert abs(clean[1] - fitted[1]) < 0.1


def test_bvar_leaves_out_the_excluded_quarters():
    Y = _var_data()
    kw = dict(lags=1, tight=10.0, cross=1.0, decay=1.0, own_mean={"a": 0.0, "b": 1.0})
    bad = Y.index[100:104]
    spiked = Y.copy()
    spiked.loc[bad] += 80.0
    clean = bm.bvar_fit(Y, exclude=bad, **kw)
    np.testing.assert_allclose(bm.bvar_fit(spiked, exclude=bad, **kw), clean)   # the spike is never used
    assert np.abs(bm.bvar_fit(spiked, **kw) - clean).max() > 0.05


def _var_data(seed=1, n=200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    A = np.array([[0.5, 0.2], [0.0, 0.8]])
    Y = np.zeros((n, 2))
    for t in range(1, n):
        Y[t] = A @ Y[t - 1] + rng.normal(scale=[1.0, 0.5])
    return pd.DataFrame(Y, index=Q[:n], columns=["a", "b"])


def test_bvar_tends_to_ols_when_loose_and_to_the_prior_when_tight():
    Y = _var_data()
    kw = dict(lags=1, cross=1.0, decay=1.0, own_mean={"a": 0.0, "b": 1.0})
    loose = bm.bvar_fit(Y, tight=1e4, **kw)
    X = np.column_stack([np.ones(len(Y) - 1), Y.to_numpy()[:-1]])
    ols = np.linalg.lstsq(X, Y.to_numpy()[1:], rcond=None)[0].T
    np.testing.assert_allclose(loose, ols, atol=1e-5)
    tight = bm.bvar_fit(Y, tight=1e-6, **kw)
    np.testing.assert_allclose(tight[:, 1:], [[0.0, 0.0], [0.0, 1.0]], atol=1e-6)


def test_bvar_fills_only_the_unpublished_cells_of_the_last_quarter():
    Y = _var_data()
    kw = dict(lags=1, tight=0.2, cross=0.5, decay=1.0, own_mean={"a": 0.0, "b": 1.0})
    ragged = Y.copy()
    ragged.iloc[-1, 0] = np.nan                       # "a" of the last quarter not out yet
    B = bm.bvar_fit(ragged, **kw)
    last = Y.to_numpy()[-1].copy()
    last[0] = (B @ np.concatenate([[1.0], Y.to_numpy()[-2]]))[0]
    f = bm.bvar_forecast(ragged, Y.index[-1], 2, **kw)
    np.testing.assert_allclose(f.iloc[0].to_numpy(), B @ np.concatenate([[1.0], last]))
    assert f.index[0] == og.shift_quarter(Y.index[-1], 1)


def test_naive_forecast_is_the_mean_of_the_latest_published_values():
    y = pd.Series(np.arange(10.0), index=Q[:10])
    y.iloc[-1] = np.nan
    assert bm.naive_forecast(y, Q[9], 2, 4).tolist() == [6.5, 6.5]
    assert bm.naive_forecast(y, Q[9], 1, 1).tolist() == [8.0]


# ----------------------------------------------------------------- forecasts and tests


def test_model_forecasts_follow_the_state_space():
    b = load_bundle()
    rng = np.random.default_rng(0)
    s = rng.normal(size=len(b.states))
    ahead = og.model_forecasts(b, s, 3, include_current=False)
    now = og.model_forecasts(b, s, 3, include_current=True)
    i = b.observables.index("obs_gdp")
    for k in range(1, 4):
        want = b.ZZ[i] @ np.linalg.matrix_power(b.TTT, k) @ s + b.DD[i]
        assert ahead["gdp"][k - 1] == pytest.approx(want)
    assert now["gdp"][0] == pytest.approx(b.ZZ[i] @ s + b.DD[i])
    assert now["gdp"][1] == pytest.approx(ahead["gdp"][0])
    assert og.to_annual("gdp", np.array([0.5]), 0.2)[0] == pytest.approx(2.8)
    assert og.to_annual("ffr", np.array([0.5]), 0.2)[0] == pytest.approx(2.0)


def test_average_rate_weights_match_the_bond_backtest():
    from macro_dsge.backtest.bond import expected_avg_rate

    b = load_bundle()
    s = np.random.default_rng(1).normal(size=len(b.states))
    w, c = og.average_rate_weights(b)
    assert w @ s + c == pytest.approx(expected_avg_rate(b, s))


def test_diebold_mariano_sign_size_and_correction():
    rng = np.random.default_rng(0)
    e2 = rng.normal(size=120)
    worse = fe.diebold_mariano(1.5 * e2, e2, 1)
    assert worse["t"] > 2 and worse["p"] < 0.05
    same = fe.diebold_mariano(e2, rng.normal(size=120), 1)
    assert same["p"] > 0.05
    d = (1.5 * e2) ** 2 - e2 ** 2
    plain = d.mean() / np.sqrt(d.var() / len(d))
    assert worse["t"] == pytest.approx(plain * np.sqrt((120 + 1 - 2) / 120))


def test_diebold_mariano_at_longer_horizons_matches_the_formula():
    rng = np.random.default_rng(4)
    e1, e2 = rng.normal(size=90).cumsum() / 5, rng.normal(size=90)
    for h in (2, 5):
        d = e1 ** 2 - e2 ** 2
        dc, n = d - d.mean(), len(d)
        var = dc @ dc / n + 2 * sum(dc[k:] @ dc[:-k] / n for k in range(1, h))
        want = d.mean() / np.sqrt(var / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        assert fe.diebold_mariano(e1, e2, h)["t"] == pytest.approx(want)


def test_holm_is_monotone_and_at_least_the_raw_p():
    adj = fe.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)
    with_nan = fe.holm({"a": 0.01, "b": float("nan")})
    assert with_nan["a"] == pytest.approx(0.02) and with_nan["b"] == 1.0     # an invalid test still counts


def test_covid_mask_drops_targets_and_data_quarters_in_the_window():
    idx = pd.date_range("2019-07-01", "2022-01-01", freq="QS")
    keep = fe.covid_mask(idx, 2, ["2020-01-01", "2021-01-01"], lead=1)
    kept = set(idx[keep])
    assert pd.Timestamp("2019-10-01") in kept             # data through 2019Q1
    assert pd.Timestamp("2020-07-01") not in kept         # target in the window
    assert pd.Timestamp("2021-10-01") not in kept         # data quarter 2021Q1
    assert pd.Timestamp("2022-01-01") in kept             # data quarter 2021Q2


def test_spf_levels_become_annualised_log_growth(monkeypatch, tmp_path):
    spf = tmp_path / "spf"
    spf.mkdir()
    with pd.ExcelWriter(spf / "meanLevel.xlsx") as xl:
        pd.DataFrame({"YEAR": [2010], "QUARTER": [2], "RGDP1": [100.0], "RGDP2": [101.0], "RGDP3": [102.01],
                      "RGDP4": [np.nan], "RGDP5": [np.nan], "RGDP6": [np.nan]}).to_excel(xl, sheet_name="RGDP", index=False)
        pd.DataFrame({"YEAR": [2010], "QUARTER": [2], "COREPCE2": [2.0], "COREPCE3": [np.nan], "COREPCE4": [np.nan],
                      "COREPCE6": [1.0]}).to_excel(xl, sheet_name="COREPCE", index=False)
    monkeypatch.setattr(og, "RAW_DIR", tmp_path)
    f = og.spf_forecasts("2010-01-01", "2010-12-31", [0, 1, 2, 4]).set_index(["target", "h"])
    assert f.loc[("gdp", 0), "value"] == pytest.approx(400 * np.log(1.01))
    assert f.loc[("gdp", 1), "quarter"] == pd.Timestamp("2010-07-01")
    assert ("gdp", 2) not in f.index
    assert f.loc[("corepce", 0), "value"] == pytest.approx(100 * np.log(1.02))
    assert f.loc[("corepce", 4), "quarter"] == pd.Timestamp("2011-04-01")
    assert f.loc[("gdp", 0), "origin"] == pd.Timestamp("2010-05-15")


def test_origins_are_the_last_trading_days_of_the_quarters_first_months():
    days = og.quarterly_origins("2001-01-31", "2002-12-31")
    assert [d.month for d in days] == [1, 4, 7, 10] * 2
    assert days[0] == pd.Timestamp("2001-01-31") and pd.Timestamp("2002-04-30") in days
    assert og.spf_origins("2001-01-31", "2001-06-30") == [pd.Timestamp("2001-02-15"), pd.Timestamp("2001-05-15")]


# ----------------------------------------------------------------- states


def test_revision_stats_on_a_known_case():
    idx = Q[:40]
    final = pd.Series(np.sin(np.arange(40) / 3.0), index=idx)
    rt = 0.5 * final
    out = st.revision_stats(rt, final, sign=True)
    assert out["corr"] == pytest.approx(1.0) and out["noise_to_signal"] == pytest.approx(0.5)
    assert out["same_sign"] == pytest.approx(1.0)
    assert st.revision_stats(-final, final, sign=True)["same_sign"] < 0.1


def test_realtime_series_takes_each_origins_last_quarter():
    paths = pd.DataFrame({"origin": pd.to_datetime(["2001-01-31"] * 2 + ["2001-04-30"] * 3),
                          "quarter": pd.to_datetime(["2000-07-01", "2000-10-01", "2000-07-01", "2000-10-01", "2001-01-01"]),
                          "x": [1.0, 2.0, 10.0, 20.0, 30.0]})
    rt = st.realtime_series(paths, "x")
    assert rt.to_dict() == {pd.Timestamp("2000-10-01"): 2.0, pd.Timestamp("2001-01-01"): 30.0}


def test_one_sided_hp_uses_only_the_past():
    from macro_dsge.data.observables import hp_trend

    y = pd.Series(np.cumsum(np.random.default_rng(0).normal(size=60)), index=Q[:60])
    gap = og.one_sided_hp(y)
    assert gap.iloc[30] == pytest.approx(y.iloc[30] - hp_trend(y.to_numpy()[:31])[-1])
    y2 = y.copy()
    y2.iloc[31:] += 5.0
    np.testing.assert_allclose(og.one_sided_hp(y2).iloc[:31].dropna(), gap.iloc[:31].dropna())


# ----------------------------------------------------------------- returns


def test_row_days_and_label_months():
    days = ls.row_days("2000-10-01", "2001-04-01")
    assert days[pd.Timestamp("2000-10-01")] == pd.Timestamp("2001-01-31")
    assert days[pd.Timestamp("2001-01-01")] == pd.Timestamp("2001-04-30")
    assert days[pd.Timestamp("2001-04-01")] == pd.Timestamp("2001-07-31")
    months = pd.date_range("2001-01-31", "2001-12-31", freq="ME")
    r = pd.Series(np.arange(1, 13) / 100.0, index=months)
    # a decision day before the calendar month-end still starts with the following month
    assert ls.compound(r, pd.Timestamp("2001-06-29")) == pytest.approx(1.07 * 1.08 * 1.09 - 1)
    assert np.isnan(ls.compound(r, pd.Timestamp("2001-10-31")))
    rets = {"market_excess": r, "rf": pd.Series(0.001, index=months)}
    lab = ls.stock_labels(days, rets)
    assert lab.loc["2000-10-01", "excess"] == pytest.approx(1.021 * 1.031 * 1.041 - 1.001 ** 3)


def test_fit_predict_ignores_rows_from_the_target_on():
    rng = np.random.default_rng(0)
    idx = Q[:120]
    F = pd.DataFrame({"gap": rng.normal(size=120)}, index=idx)
    y = pd.Series(-0.02 * F["gap"] + rng.normal(scale=0.05, size=120), index=idx)
    target = idx[100]
    pred, mean, n, coef = ls.fit_predict(F, y, {"gap": -1}, target, 0.01)
    clipped = y.iloc[:100].clip(y.iloc[:100].quantile(0.01), y.iloc[:100].quantile(0.99))
    assert n == 100 and coef[1] < 0 and mean == pytest.approx(clipped.mean())   # benchmark nested in the model
    y2, F2 = y.copy(), F.copy()
    y2.loc[target:] = 9.0                               # labels not known yet at the target's decision day
    F2.loc[idx[101]:] = 9.0
    assert ls.fit_predict(F2, y2, {"gap": -1}, target, 0.01)[0] == pytest.approx(pred)
    wrong_sign = ls.fit_predict(F, y, {"gap": 1}, target, 0.01)
    assert wrong_sign[3][1] == pytest.approx(0.0, abs=1e-8) and wrong_sign[0] == pytest.approx(y.iloc[:100].clip(
        y.iloc[:100].quantile(0.01), y.iloc[:100].quantile(0.99)).mean())


def _stambaugh_case(rng, n=120, rho=0.95):
    """No predictability, persistent x, innovations that move with the return."""
    v = rng.normal(size=n)
    u = 0.8 * v + 0.6 * rng.normal(size=n)              # good news lifts both x and the return
    x = np.empty(n)
    x[0] = 0.0
    for t in range(1, n):
        x[t] = rho * x[t - 1] + v[t - 1]
    return x, u


def test_predictive_tests_and_their_size_with_a_persistent_regressor():
    rng = np.random.default_rng(1)
    sims, plain, ah = 2000, 0, 0
    for _ in range(sims):
        x, u = _stambaugh_case(rng)
        plain += ls.ols(x, u)["t"][1] < -1.645
        ah += ls.amihud_hurvich(x, u, -1)["p_one_sided"] < 0.05
    assert plain / sims > 0.10                          # the plain t-test over-rejects in the theory direction
    assert 0.03 < ah / sims < 0.075                     # the primary test is close to its nominal 5%
    boot = sum(ls.predictive_bootstrap(*_stambaugh_case(rng), -1, reps=400, seed=k)["p_one_sided"] < 0.05
               for k in range(200))
    assert boot / 200 < 0.12                            # the bootstrap removes most of the bias, not all


def test_states_reliability_keeps_calendar_spacing_when_a_quarter_is_missing():
    idx = Q[:12]
    rt = pd.Series(np.arange(12.0), index=idx).drop(idx[5])          # one quarter without a real-time value
    spaced = rt.reindex(idx)
    change = spaced - spaced.shift(4)
    assert np.isnan(change[idx[5]]) and np.isnan(change[idx[9]]) and change[idx[8]] == 4.0


def test_bond_label_and_curve_features_use_the_right_days():
    days = ls.row_days("2019-07-01", "2020-01-01")                    # decisions end Oct 2019, Jan and Apr 2020
    idx = pd.bdate_range("2019-09-01", "2020-06-30")
    curve = pd.DataFrame({"BETA0": 3.0, "BETA1": 0.0, "BETA2": 0.0, "BETA3": 0.0, "TAU1": 1.0, "TAU2": 1.0}, index=idx)
    curve.loc[days.iloc[1]:, "BETA0"] = 4.0                           # yields jump on the second decision day
    rets = {"rf": pd.Series(0.001, index=pd.date_range("2019-10-31", "2020-09-30", freq="ME"))}
    lab = ls.bond_labels(days, rets, curve)
    dt = (days.iloc[1] - days.iloc[0]).days / 365.25
    assert lab["excess"].iloc[0] == pytest.approx(np.exp((10 * 3.0 - (10 - dt) * 4.0) / 100) - 1 - (1.001 ** 3 - 1))
    assert np.isnan(lab["excess"].iloc[-1])
    cf = ls.curve_features(days, curve)
    assert cf["y10"].tolist() == [3.0, 3.0, 4.0]                      # the jump is seen only after the GSW lag
    assert cf["fb10"].abs().max() < 1e-9


def test_predictive_bootstrap_finds_a_real_signal():
    rng = np.random.default_rng(2)
    n = 150
    x = np.empty(n)
    x[0] = 0.0
    for t in range(1, n):
        x[t] = 0.9 * x[t - 1] + rng.normal()
    y = -0.3 * x + rng.normal(size=n)
    assert ls.predictive_bootstrap(x, y, -1, reps=2000)["p_one_sided"] < 0.01
    assert ls.predictive_bootstrap(x, y, 1, reps=2000)["p_one_sided"] > 0.9
    ah = ls.amihud_hurvich(x, y, -1)
    assert ah["p_one_sided"] < 0.01 and ah["slope"] == pytest.approx(-0.3, abs=0.1)
    assert ls.amihud_hurvich(x, y, 1)["p_one_sided"] > 0.99


def test_signed_slope_path_matches_the_constrained_regression():
    rng = np.random.default_rng(3)
    x = rng.normal(size=60)
    y = 0.5 * x + rng.normal(size=60)
    pred, prev = ls._signed_slope_path(x, y, 1, 40)
    from macro_dsge.backtest.bond import SignedLinear

    m = SignedLinear([1]).fit(x[:45, None], y[:45])
    assert pred[5] == pytest.approx(float(m.predict(x[45:46, None])[0]), abs=1e-8)
    assert prev[5] == pytest.approx(y[:45].mean())
    flat, _ = ls._signed_slope_path(x, y, -1, 40)
    assert flat[5] == pytest.approx(y[:45].mean())


# ----------------------------------------------------------------- point-in-time data (needs the local vintages)

needs_vintages = pytest.mark.skipif(not (FULL_VINTAGE_DIR / "meta.json").exists(),
                                    reason="ALFRED vintages not downloaded")


@pytest.fixture(scope="module")
def pit():
    import warnings

    from macro_dsge.backtest.pit import PointInTime
    from macro_dsge.data.sources import load_all, load_series_specs

    warnings.filterwarnings("ignore")
    specs = load_series_specs()
    return PointInTime(specs, load_all(specs))


@needs_vintages
def test_quarterly_information_set_ends_before_the_origin_quarter_and_has_no_proxies(pit):
    b = load_bundle()
    day = pd.Timestamp("2015-04-30")
    data, _ = og.quarterly_data(pit, pit.bundle_for(b, day), day)
    assert data.dates[-1] == pd.Timestamp("2015-01-01")
    assert (data.noise.to_numpy() == 0).all() and "proxy" not in set(data.sources.to_numpy().ravel())
    assert data.frame[["obs_tfp", "obs_gdi"]].isna().all().all()
    assert pd.notna(data.frame.at[pd.Timestamp("2015-01-01"), "obs_gdp"])       # advance estimate, 29 April
    assert pd.notna(data.frame.at[pd.Timestamp("2015-01-01"), "obs_nominalrate1"])
    early, _ = og.quarterly_data(pit, pit.bundle_for(b, pd.Timestamp("2005-04-29")), pd.Timestamp("2005-04-29"))
    assert early.frame.filter(regex="obs_nominalrate[1-6]").isna().all().all()


@needs_vintages
def test_quarterly_information_set_does_not_change_when_later_data_change(pit):
    import copy

    b = load_bundle()
    day = pd.Timestamp("2012-07-31")
    base, _ = og.quarterly_data(pit, pit.bundle_for(b, day), day)
    later = copy.copy(pit)
    later.tables = {}
    for sid, t in pit.tables.items():
        t2 = t.copy()
        after = t2["realtime_start"] > "2012-07-31"
        t2.loc[after, "value"] = t2.loc[after, "value"] * 1.5
        later.tables[sid] = t2
    later.current = {sid: (s.where(s.index < day, s * 1.5) if sid in ("DFF", "DBAA", "DGS10") else s)
                     for sid, s in pit.current.items()}
    pert, _ = og.quarterly_data(later, later.bundle_for(b, day), day)
    pd.testing.assert_frame_equal(base.frame, pert.frame)
    a0 = og.target_actuals(pit.raw(day), pit.specs).iloc[-8:]
    a1 = og.target_actuals(later.raw(day), later.specs).iloc[-8:]
    pd.testing.assert_frame_equal(a0, a1)
