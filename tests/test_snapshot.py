"""Agents and snapshot, using the real exported bundle on simulated data."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from macro_dsge.agents import INDICATORS, SHOCK_GROUPS, indicator_weights, shock_contributions
from macro_dsge.bundle import load_bundle
from macro_dsge.kalman import stationary_init
from macro_dsge.pipeline import ModelData, run_smoother
from macro_dsge.snapshot import (
    SCHEMA, WATCHLIST, build_snapshot, comparison_snapshots, render_text, write_snapshot, write_status,
)


@pytest.fixture(scope="module")
def bundle():
    return load_bundle()


@pytest.fixture(scope="module")
def simulated(bundle):
    rng = np.random.default_rng(11)
    dates = pd.date_range(bundle.presample_start, "2026-10-01", freq="QS")
    systems = bundle.systems_for(dates)
    s, _ = stationary_init(systems[0])
    ys = []
    for sys in systems:
        eps = rng.multivariate_normal(np.zeros(sys.Q.shape[0]), sys.Q)
        s = sys.T @ s + sys.R @ eps + sys.C
        ys.append(sys.Z @ s + sys.D)
    frame = pd.DataFrame(ys, index=dates, columns=bundle.observables)
    frame.loc[: "2008-07-01", [f"obs_nominalrate{i}" for i in range(1, 7)]] = np.nan
    frame.loc["2026-10-01", ["obs_gdi", "obs_wages", "obs_investment"]] = np.nan
    data = ModelData(frame, pd.DataFrame(0.0, index=dates, columns=frame.columns),
                     pd.DataFrame("official", index=dates, columns=frame.columns))
    return data, run_smoother(bundle, data)


def test_bundle_shapes_and_regimes(bundle):
    n = len(bundle.states)
    assert bundle.TTT.shape == (n, n)
    assert bundle.ZZ.shape == (len(bundle.observables), n)
    assert bundle.regime_for(pd.Timestamp("2000-01-01")) == 0
    assert bundle.regime_for(pd.Timestamp("2008-10-01")) == 1
    ant = [bundle.shock_index(f"rm_shl{i}") for i in range(1, 7)]
    assert np.all(bundle.regimes[0][2][ant][:, ant] == 0)
    assert np.all(np.diag(bundle.regimes[1][2])[ant] > 0)


def test_every_indicator_resolves(bundle):
    for ind in INDICATORS:
        w = indicator_weights(ind, bundle)
        assert np.isfinite(w.w).all() and math.isfinite(w.c), ind.id


def test_shock_contributions_add_up_to_the_state(bundle, simulated):
    _, res = simulated
    contrib = shock_contributions(bundle, res.smoothed_shocks, res.smoothed)
    assert contrib.shape == (len(SHOCK_GROUPS) + 1, len(bundle.states))
    np.testing.assert_allclose(contrib.sum(axis=0), res.smoothed[-1], atol=1e-8)


def test_snapshot_schema_changes_and_json(bundle, simulated):
    data, res = simulated
    as_of = pd.Timestamp("2026-11-25")
    snap = build_snapshot(bundle, data, res, [], as_of, {"DFF": "2026-11-24", "GDPNOW": "2026-10-01"},
                          prev=None, latest_values={"DFF": 3.9, "GDPNOW": 2.4})
    assert snap["schema"] == SCHEMA
    assert snap["quarter"]["current"] == "2026Q4"
    assert snap["compare_to"] is None
    assert snap["compare"] == {"day": None, "week": None}
    assert snap["build"] == {"mode": "live"}
    assert [w["id"] for w in snap["watchlist"]] == [i for i, _ in WATCHLIST]
    assert all(w["changes"] == {"day": None, "week": None} for w in snap["watchlist"])
    ids = {i["id"] for ag in snap["agents"] for i in ag["indicators"]}
    assert ids == {i.id for i in INDICATORS}
    text = json.dumps(snap, ensure_ascii=False, allow_nan=False)  # no NaN/inf anywhere

    # Contributions + constant reproduce each indicator value.
    for ag in snap["agents"]:
        for row in ag["indicators"]:
            ind = next(i for i in INDICATORS if i.id == row["id"])
            const = indicator_weights(ind, bundle).c
            assert sum(row["contributions"].values()) + const == pytest.approx(row["value"], abs=1e-3)

    # A later run compares with yesterday ("day") and a week ago ("week").
    prev = json.loads(text)
    prev["as_of"] = "2026-11-24"
    prev["agents"][0]["indicators"][0]["value"] -= 0.5
    prev["data"]["latest"] = [{"series": "DFF", "last_observation": "2026-11-21", "last_value": 3.88},
                              {"series": "GDPNOW", "last_observation": "2026-10-01", "last_value": 2.4}]
    week = json.loads(text)
    week["as_of"] = "2026-11-18"
    week["quarter"]["current"] = "2026Q4"
    week["agents"][0]["indicators"][0]["value"] += 1.0
    week["data"]["latest"] = [{"series": "GDPNOW", "last_observation": "2026-10-01", "last_value": 2.1}]
    snap2 = build_snapshot(bundle, data, res, [], as_of, {"DFF": "2026-11-24", "GDPNOW": "2026-10-01"},
                           prev=prev, week=week, latest_values={"DFF": 3.9, "GDPNOW": 2.4})
    first = snap2["agents"][0]["indicators"][0]
    assert first["change"] == pytest.approx(0.5, abs=1e-6)
    assert first["changes"]["day"]["change"] == pytest.approx(0.5, abs=1e-6)
    assert first["changes"]["week"]["change"] == pytest.approx(-1.0, abs=1e-6)
    assert first["direction"] == INDICATORS[0].up
    assert first["changes"]["week"]["direction"] == INDICATORS[0].down
    assert snap2["compare_to"] == {"as_of": "2026-11-24"}
    assert snap2["compare"]["day"] == {"as_of": "2026-11-24", "days": 1, "quarter_changed": False}
    assert snap2["compare"]["week"] == {"as_of": "2026-11-18", "days": 7, "quarter_changed": False}
    assert "较上次" in snap2["agents"][0]["summary"]
    assert INDICATORS[0].name in snap2["agents"][0]["moves"]["week"]
    updates = snap2["data"]["series_updates"]
    assert [u["series"] for u in updates["day"]] == ["DFF"]          # new observation only
    assert [u["series"] for u in updates["week"]] == ["GDPNOW"]      # same date, revised value
    out = render_text(snap2)
    assert "宏观 DSGE 日报" in out and "本周 = 较 2026-11-18" in out and "GDPNOW 2.10→2.40" in out


def _write(directory, day):
    (directory / f"{day}.json").write_text(json.dumps({"as_of": day}), encoding="utf-8")


def test_comparison_snapshots_pick_yesterday_and_a_week_ago(tmp_path):
    assert comparison_snapshots(pd.Timestamp("2026-11-25"), tmp_path / "missing") == {"day": None, "week": None}
    for day in ("2026-11-10", "2026-11-17", "2026-11-18", "2026-11-24", "2026-11-25"):
        _write(tmp_path, day)
    (tmp_path / "notes.json").write_text("{}", encoding="utf-8")  # not a snapshot
    got = comparison_snapshots(pd.Timestamp("2026-11-25"), tmp_path)
    assert got["day"]["as_of"] == "2026-11-24"      # same-day file excluded
    assert got["week"]["as_of"] == "2026-11-18"     # latest one at least 7 days back
    # With less than a week of history the oldest snapshot stands in.
    got = comparison_snapshots(pd.Timestamp("2026-11-12"), tmp_path)
    assert got["day"]["as_of"] == got["week"]["as_of"] == "2026-11-10"


def test_backfilled_snapshot_does_not_replace_latest(tmp_path):
    snaps = tmp_path / "snapshots"
    write_snapshot({"as_of": "2026-11-20"}, snaps, latest=False)
    assert (snaps / "2026-11-20.json").exists() and not (tmp_path / "latest.json").exists()
    write_snapshot({"as_of": "2026-11-25"}, snaps)
    assert json.loads((tmp_path / "latest.json").read_text())["as_of"] == "2026-11-25"


def test_status_file_records_failures_and_last_good_snapshot(tmp_path):
    (tmp_path / "latest.json").write_text(json.dumps({"as_of": "2026-11-24"}), encoding="utf-8")
    path = write_status(False, pd.Timestamp("2026-11-25"), error="RuntimeError: boom", directory=tmp_path)
    status = json.loads(path.read_text(encoding="utf-8"))
    assert status["ok"] is False and status["error"] == "RuntimeError: boom"
    assert status["as_of"] == "2026-11-25" and status["latest_snapshot"] == "2026-11-24"


def test_story_reads_agents_through_their_mechanisms(bundle, simulated):
    from macro_dsge.story import AGENT_VIEWS, FLAT_Z, STRONG_Z
    data, res = simulated
    snap = build_snapshot(bundle, data, res, [], pd.Timestamp("2026-11-25"), {}, prev=None)
    story = snap["story"]
    assert [a["id"] for a in story["agents"]] == [v.agent for v in AGENT_VIEWS]
    assert all(a["day"] is None and a["state"] for a in story["agents"])
    assert story["driver"] == {"day": None, "week": None}
    assert [d["name"] for d in story["position"]["steady"]][:2] == ["产出 Y", "消费 C"]

    prev = json.loads(json.dumps(snap))
    prev["as_of"] = "2026-11-24"
    firm = next(ag for ag in prev["agents"] if ag["id"] == "firm")
    markup = next(i for i in firm["indicators"] if i["id"] == "firm_price_markup")
    markup["value"] -= 10 * max(markup["sd"], 1e-3)   # today: a big rise
    snap2 = build_snapshot(bundle, data, res, [], pd.Timestamp("2026-11-25"), {}, prev=prev)
    firm_move = next(a for a in snap2["story"]["agents"] if a["id"] == "firm")["day"]
    assert firm_move["arrow"] == 2 and firm_move["text"] == "提价意愿增强"
    hh = next(a for a in snap2["story"]["agents"] if a["id"] == "household")["day"]
    assert hh["arrow"] == 0 and hh["text"] == "基本不变"
    assert FLAT_Z < STRONG_Z
