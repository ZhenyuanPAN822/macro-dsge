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
