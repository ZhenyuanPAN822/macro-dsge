import numpy as np
import pandas as pd

from macro_dsge.data.observables import hp_trend, model_observables
from macro_dsge.data.sources import quarter_is_complete, to_quarterly


def test_hp_trend_matches_dense_solution_and_keeps_edges_missing():
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.normal(size=40)) + 100
    y_with_gaps = np.concatenate([[np.nan, np.nan], y, [np.nan]])
    n = y.size
    D = np.zeros((n - 2, n))
    for i in range(n - 2):
        D[i, i:i + 3] = [1, -2, 1]
    dense = np.linalg.solve(np.eye(n) + 1600 * D.T @ D, y)
    out = hp_trend(y_with_gaps)
    assert np.isnan(out[:2]).all() and np.isnan(out[-1])
    np.testing.assert_allclose(out[2:-1], dense, rtol=1e-10)


def test_interior_gap_is_interpolated_not_propagated():
    y = np.linspace(100, 140, 30)
    y[12] = np.nan
    out = hp_trend(y)
    assert np.isfinite(out).all()


def test_monthly_quarter_with_a_missing_month_counts_once_later_data_exist():
    idx = pd.date_range("2025-07-01", "2026-03-01", freq="MS").delete(3)  # drop Oct 2025
    s = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    assert quarter_is_complete(s, pd.Period("2025Q4"), "M")
    q = to_quarterly(s, "M")
    assert pd.Timestamp("2025-10-01") in q.index
    # The last quarter has all three months.
    assert pd.Timestamp("2026-01-01") in q.index


def test_daily_quarter_in_progress_is_dropped():
    idx = pd.bdate_range("2026-07-01", "2026-11-20")
    s = pd.Series(1.0, index=idx)
    q = to_quarterly(s, "D")
    assert pd.Timestamp("2026-07-01") in q.index
    assert pd.Timestamp("2026-10-01") not in q.index


def _levels(n=12, g=0.01, infl=0.005):
    idx = pd.date_range("2000-01-01", periods=n, freq="QS")
    t = np.arange(n)
    pop = 1000.0 + 3.0 * t  # linear, so the HP trend reproduces it exactly
    defl = 100 * np.exp(infl * t)
    real_pc = np.exp(g * t)
    nominal = real_pc * pop * defl
    return pd.DataFrame({
        "GDP": nominal, "GDI": nominal, "PCE": nominal, "FPI": nominal, "GDPDEF": defl,
        "CNP16OV": pop, "AWHNONAG": 34.0, "CE16OV": 0.6 * pop, "COMPNFB": defl * real_pc,
        "PCEPILFE": defl, "DFF": 4.0, "BAA": 6.0, "GS10": 4.0, "CPI10": 2.5, "SVENY10": 4.2,
        "TFP_DTFP": 1.2, "TFP_ALPHA": 0.35,
    }, index=idx)


def test_constant_growth_maps_to_known_model_units():
    obs = model_observables(_levels()).iloc[1:]
    np.testing.assert_allclose(obs["obs_gdp"], 1.0, atol=1e-6)
    np.testing.assert_allclose(obs["obs_consumption"], 1.0, atol=1e-6)
    np.testing.assert_allclose(obs["obs_gdpdeflator"], 0.5, atol=1e-9)
    np.testing.assert_allclose(obs["obs_wages"], 1.0, atol=1e-9)
    np.testing.assert_allclose(obs["obs_nominalrate"], 1.0)
    np.testing.assert_allclose(obs["obs_spread"], 0.5)
    np.testing.assert_allclose(obs["obs_longinflation"], 0.5)
    np.testing.assert_allclose(obs["obs_longrate"], 1.05)
    np.testing.assert_allclose(obs["obs_tfp"], 0.0, atol=1e-12)  # demeaned
    np.testing.assert_allclose(obs["obs_hours"], 100 * np.log(3 * 34 * 0.6 / 100))
