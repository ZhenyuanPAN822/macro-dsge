import numpy as np
import pandas as pd
import pytest

from macro_dsge.data import proxies as px
from macro_dsge.paths import RAW_DIR


def _daily(start, end, f):
    idx = pd.bdate_range(start, end)
    return pd.Series([f(d) for d in idx], index=idx)


def _monthly(start, periods, f):
    idx = pd.date_range(start, periods=periods, freq="MS")
    return pd.Series([f(i) for i in range(periods)], index=idx)


def _raw(as_of):
    pop = _monthly("1985-01-01", 600, lambda i: 1000 * np.exp(0.0007 * i))
    pop = pop[pop.index <= as_of]
    return {
        "CNP16OV": pop,
        "DFF": _daily("1985-01-01", as_of, lambda d: 2.0 + (d.month % 3) * 0.1),
        "PCEPILFE": _monthly("1985-01-01", 600, lambda i: 100 * np.exp(0.002 * i))[lambda s: s.index <= as_of],
    }


def _config():
    return {
        "proxy": {
            "obs_nominalrate": {"method": "partial_average", "series": ["DFF"], "transform": "rate"},
            "obs_corepce": {"method": "partial_growth", "series": ["PCEPILFE"], "transform": "growth"},
        },
        "settings": {"error_exclude": [], "error_history_start": "1990-01-01"},
    }


def _official(raw, through):
    idx = pd.date_range("1985-01-01", through, freq="QS")
    q = raw["DFF"].groupby(raw["DFF"].index.to_period("Q")).mean()
    rate = pd.Series(q.values / 4, index=q.index.to_timestamp()).reindex(idx)
    pce_q = raw["PCEPILFE"].groupby(raw["PCEPILFE"].index.to_period("Q")).mean()
    pce = (100 * np.log(pce_q).diff())
    pce.index = pce.index.to_timestamp()
    return pd.DataFrame({"obs_nominalrate": rate, "obs_corepce": pce.reindex(idx)})


def test_partial_quarter_proxies_target_only_unpublished_quarters():
    as_of = pd.Timestamp("2026-11-13")
    raw = _raw(as_of)
    official = _official(raw, "2026-07-01")
    out = px.build_proxies(official, raw, as_of, _config())
    by = {(p.observable, p.date): p for p in out}
    assert set(by) == {("obs_nominalrate", pd.Timestamp("2026-10-01")), ("obs_corepce", pd.Timestamp("2026-10-01"))}

    rate = by[("obs_nominalrate", pd.Timestamp("2026-10-01"))]
    # Days so far are Oct (2.1) and part of Nov (2.2); December is 2.0.
    assert rate.raw_value == pytest.approx(raw["DFF"]["2026-10-01":].mean() / 4)
    assert rate.noise_var > 0
    # Every past quarter shows the same pattern, so the backtest learns that a
    # mid-quarter average runs high and corrects toward the full-quarter 2.1 / 4.
    assert rate.value < rate.raw_value
    assert rate.value == pytest.approx(2.1 / 4, abs=2e-3)

    pce = by[("obs_corepce", pd.Timestamp("2026-10-01"))]
    assert "2/3" in pce.coverage or "1/3" in pce.coverage
    # Constant monthly growth: true quarterly log growth is 0.6; partial-month
    # proxy is biased low and the bias correction removes it.
    assert pce.value == pytest.approx(0.6, abs=1e-6)


def test_svensson_reduces_to_nelson_siegel_limits():
    # At long maturities the zero yield tends to beta0.
    assert px.svensson_zero(np.array([200.0]), 4.0, -1.0, 0.5, 0.2, 1.5, 8.0)[0] == pytest.approx(4.0, abs=0.06)
    # At very short maturities it tends to beta0 + beta1.
    assert px.svensson_zero(np.array([1e-6]), 4.0, -1.0, 0.5, 0.2, 1.5, 8.0)[0] == pytest.approx(3.0, abs=1e-4)


@pytest.mark.skipif(not (RAW_DIR / "gsw" / "feds200628.csv").exists(), reason="GSW file not downloaded")
def test_svensson_formula_reproduces_published_gsw_yields():
    from macro_dsge.data.sources import read_gsw_table

    gsw = read_gsw_table().loc["2015-01-01":].dropna(subset=["BETA0", "TAU2", "SVENY02", "SVENY10"]).iloc[::50]
    params = gsw[["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]].values.T
    for m in (2, 10):
        fitted = px.svensson_zero(float(m), *params)
        np.testing.assert_allclose(fitted, gsw[f"SVENY{m:02d}"].values, atol=1e-3)


def test_expected_average_fills_the_rest_of_the_quarter_with_the_latest_value():
    window = pd.Series([2.0, 2.0, 2.0, 3.0])
    assert px._expected_average(window, 0.4, None) == pytest.approx(2.25)
    # 40% of the quarter at the average so far, 60% at the latest value.
    assert px._expected_average(window, 0.4, "last") == pytest.approx(0.4 * 2.25 + 0.6 * 3.0)
    assert px._expected_average(window, 1.0, "last") == pytest.approx(2.25)
    with pytest.raises(ValueError):
        px._expected_average(window, 0.4, "first")


def test_latest_day_moves_the_estimate_and_errors_are_recalibrated():
    """A rate that steps once a quarter: the estimate with ``rest = "last"`` follows the
    step on the day it happens, and its backtested error is smaller."""
    as_of = pd.Timestamp("2026-11-13")
    # Each quarter the rate is 2.0 until mid-quarter, then jumps to a quarter-specific level.
    def rate(d):
        q = d.to_period("Q")
        level = 2.0 + 0.5 * ((q.year * 4 + q.quarter) % 3)
        return level if d.day > 10 and d.month % 3 == 2 else (2.0 if d.month % 3 == 1 else level)
    raw = _raw(as_of)
    raw["DFF"] = _daily("1985-01-01", as_of, rate)
    official = _official(raw, "2026-07-01")
    cfg = _config()
    plain = {p.observable: p for p in px.build_proxies(official, raw, as_of, cfg)}["obs_nominalrate"]
    cfg["proxy"]["obs_nominalrate"]["rest"] = "last"
    filled = {p.observable: p for p in px.build_proxies(official, raw, as_of, cfg)}["obs_nominalrate"]
    assert "其余按最新值" in filled.coverage
    assert filled.noise_var < plain.noise_var
    true_q = rate(pd.Timestamp("2026-12-15")) / 4
    assert abs(filled.value - true_q) < abs(plain.value - true_q) + 1e-9


def test_bridge_carries_the_last_value_with_daily_changes():
    base = pd.Series([4.0, 4.1], index=pd.to_datetime(["2026-11-19", "2026-11-20"]))
    daily = pd.Series([3.9, 3.95, 3.90, 3.80],
                      index=pd.to_datetime(["2026-11-19", "2026-11-20", "2026-11-23", "2026-11-24"]))
    out = px.bridge(base, daily)
    assert list(out.index[-2:]) == list(pd.to_datetime(["2026-11-23", "2026-11-24"]))
    np.testing.assert_allclose(out.values, [4.0, 4.1, 4.05, 3.95])
    # Nothing newer than the base: unchanged.
    assert px.bridge(base, daily[daily.index <= "2026-11-20"]).equals(base)


def test_cmt_forwards_on_a_flat_curve_equal_the_yield():
    idx = pd.bdate_range("2026-11-16", "2026-11-20")
    raw = {sid: pd.Series(4.0, index=idx) for sid in px.CMT_SERIES.values()}
    fwd = px.cmt_forward_paths(raw, 6)
    assert list(fwd.columns) == [f"obs_nominalrate{h}" for h in range(1, 7)]
    np.testing.assert_allclose(fwd.values, 4.0)
    assert px.cmt_forward_paths({}, 6).empty


def test_backtest_keeps_the_registered_proxies():
    from macro_dsge.backtest.pit import GSW_LAG_BDAYS, backtest_proxy_config

    live = px.load_proxy_config()
    assert any("rest" in spec or "bridge" in spec for spec in live["proxy"].values())
    cfg = backtest_proxy_config(live)
    assert "obs_gdp" not in cfg["proxy"]
    assert all("rest" not in spec and "bridge" not in spec for spec in cfg["proxy"].values())
    assert cfg["proxy"]["policy_path"]["lag_bdays"] == GSW_LAG_BDAYS
    assert "rest" in live["proxy"]["obs_nominalrate"]   # the live config itself is untouched
