"""Point-in-time data for backfilled snapshots, and the widget brief."""

import json

import pandas as pd
import pytest

from macro_dsge import brief as brief_mod
from macro_dsge.data import vintages
from macro_dsge.data.sources import SeriesSpec


def _table(rows):
    return pd.DataFrame(rows, columns=["date", "value", "realtime_start", "realtime_end"]).astype(
        {"date": str, "realtime_start": str, "realtime_end": str})


def test_fred_as_of_follows_first_release_and_revisions():
    t = _table([
        ("2026-08-01", 100.0, "2026-09-01", "2026-10-28"),   # August, first print
        ("2026-08-01", 101.0, "2026-10-29", "9999-12-31"),   # August, revised
        ("2026-09-01", 102.0, "2026-10-29", "9999-12-31"),   # September, published 10-29
        ("2026-10-01", float("nan"), "2026-11-25", "9999-12-31"),  # "." in FRED
    ])
    before = vintages.fred_as_of(t, pd.Timestamp("2026-10-28"))
    assert list(before.index.strftime("%Y-%m-%d")) == ["2026-08-01"] and before.iloc[-1] == 100.0
    after = vintages.fred_as_of(t, pd.Timestamp("2026-10-29"))
    assert list(after.values) == [101.0, 102.0]
    assert len(vintages.fred_as_of(t, pd.Timestamp("2026-11-30"))) == 2   # missing value dropped


def test_table_covers_needs_a_fetch_after_the_day():
    entry = {"start": "2026-10-01", "fetched_on": "2026-11-25"}
    assert vintages.table_covers(entry, pd.Timestamp("2026-11-24"))
    assert not vintages.table_covers(entry, pd.Timestamp("2026-11-25"))   # day not over yet
    assert not vintages.table_covers(entry, pd.Timestamp("2026-09-30"))   # before the window
    assert not vintages.table_covers(None, pd.Timestamp("2026-11-24"))


def test_raw_as_of_publication_rules(tmp_path, monkeypatch):
    monkeypatch.setattr(vintages, "VINTAGE_DIR", tmp_path)
    (tmp_path / "window.json").write_text(json.dumps({"DFF": {"start": "2026-11-01", "fetched_on": "2026-11-25"}}))
    _table([("2026-11-20", 3.9, "2026-11-21", "9999-12-31"),
            ("2026-11-23", 3.88, "2026-11-24", "9999-12-31")]).to_csv(tmp_path / "DFF.csv", index=False)
    monkeypatch.setattr(vintages, "fernald_produced", lambda spec: pd.Timestamp("2026-11-06"))
    specs = {
        "DFF": SeriesSpec("DFF", "fred", "D", ""),
        "PCE": SeriesSpec("PCE", "fred", "M", ""),           # no table: approximate rule
        "Y10": SeriesSpec("Y10", "gsw", "D", "", column="SVENY10"),
        "CPI10": SeriesSpec("CPI10", "spf", "Q", "", sheet="CPI10"),
        "TFP": SeriesSpec("TFP", "fernald", "Q", "", column="dtfp"),
    }
    days = pd.bdate_range("2026-11-10", "2026-11-24")
    current = {
        "DFF": pd.Series([0.0], index=pd.to_datetime(["2026-11-24"])),
        "PCE": pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-09-01", "2026-10-01"])),
        "Y10": pd.Series(range(len(days)), index=days, dtype=float),
        "CPI10": pd.Series([2.3, 2.4], index=pd.to_datetime(["2026-07-01", "2026-10-01"])),
        "TFP": pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-04-01", "2026-07-01"])),
    }
    raw, info = vintages.raw_as_of(specs, pd.Timestamp("2026-11-13"), current)
    assert info["exact"] == ["DFF"] and not info["fred_exact"]
    assert raw["DFF"].empty                                              # both values published later
    assert raw["PCE"].index.max() == pd.Timestamp("2026-10-01")          # observation date before the day
    assert raw["Y10"].index.max() == pd.Timestamp("2026-11-10")          # 3 business days earlier
    assert raw["CPI10"].index.max() == pd.Timestamp("2026-07-01")        # Q4 survey not out until 11-15
    assert raw["TFP"].index.max() == pd.Timestamp("2026-07-01")          # after the 11-06 update
    raw, _ = vintages.raw_as_of(specs, pd.Timestamp("2026-11-03"), current)
    assert raw["TFP"].index.max() == pd.Timestamp("2026-04-01")          # before it
    raw, _ = vintages.raw_as_of(specs, pd.Timestamp("2026-11-24"), current)
    assert list(raw["DFF"].values) == [3.9, 3.88]
    assert raw["CPI10"].index.max() == pd.Timestamp("2026-10-01")
    assert raw["TFP"].index.max() == pd.Timestamp("2026-07-01")


def _snap(day_change, week_change, week=True):
    row = {"id": "agg_core_pce", "name": "当季核心 PCE", "full_name": "当季核心 PCE 通胀（模型）",
           "unit": "%", "value": 2.9,
           "changes": {"day": {"change": day_change, "z": day_change, "direction": "当季通胀估计上调"},
                       "week": None if not week else {"change": week_change, "z": week_change,
                                                      "direction": "当季通胀估计上调"}}}
    return {"as_of": "2026-11-25", "quarter": {"current": "2026Q4"}, "watchlist": [row],
            "compare": {"day": {"as_of": "2026-11-24"}, "week": {"as_of": "2026-11-18"} if week else None},
            "data": {"series_updates": {"day": [], "week": []}}, "agents": []}


def test_rule_brief_and_fallback_without_key(monkeypatch):
    assert brief_mod.rule_brief(_snap(0.1, 0.79))["headline"].startswith("本周当季核心 PCE+0.79")
    assert brief_mod.rule_brief(_snap(0.1, 0.0))["headline"] == "本周各项基本持平"
    assert brief_mod.rule_brief(_snap(0.2, None, week=False))["headline"].startswith("今日")
    monkeypatch.setattr(brief_mod, "api_key", lambda name: None)
    assert brief_mod.deepseek_brief(_snap(0.1, 0.79), {})["source"] == "rules"


def test_deepseek_failure_keeps_rule_brief_and_hides_key(monkeypatch):
    monkeypatch.setattr(brief_mod, "api_key", lambda name: "sk-secret")

    def boom(*a, **k):
        raise OSError("connection refused for sk-secret")

    monkeypatch.setattr(brief_mod.urllib.request, "urlopen", boom)
    out = brief_mod.deepseek_brief(_snap(0.1, 0.79), {})
    assert out["source"] == "rules" and "sk-secret" not in out["error"]
