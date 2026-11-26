"""Build the daily snapshot: the JSON file a desktop widget will read.

Schema ``macro-dsge/snapshot@1`` (all numbers are plain floats; every
``changes`` entry is ``{change, z, direction}`` or null when there is nothing
to compare with):

    as_of, generated_at, build{mode, fred_exact, exact[], approximate[]},
    brief{headline, detail, explain, factors[], sources[], source, inputs{}, error?},
                                                   # DeepSeek analysis: detail = 1–2 sentences for the widget
    markets[ {symbol, name, meaning, date, close, day_pct, week_pct} ],  # ETF moves (live runs only)
    story{position, agents[], driver{day, week}},   # the DSGE reading the widget shows (story.py)
    model{}, quarter{current, progress},
    compare_to{as_of} | null,                       # same as compare.day.as_of
    compare{ day: {as_of, days, quarter_changed} | null,
             week: {as_of, days, quarter_changed} | null },
    watchlist[ {id, name, full_name, unit, value, changes{day, week}} ],
    headline[ {id, name, value, unit, change, change_week, reading} ],
    agents[ {id, name, blurb, summary, moves{day, week}, indicators[ {id, name,
             unit, value, sd, last_quarter, change, change_z, direction,
             changes{day, week}, reading, contributions{}} ]} ],
    steady_state{ fixed[ {name, value, unit} ],
                  deviations[ {id, name, value, change, change_week} ] },
    drivers{ <indicator id>: [ {group, name, value, change, change_week} ] },
    forecast{ quarters[], gdp_growth[], core_pce[], policy_rate[] },
    data{ proxies[], latest[ {series, last_observation, last_value} ],
          series_updates{ day[], week[] }, inputs[], new_since_previous[],
          new_this_week[], fetch_failures[] },
    notes[]

"Today" compares with the latest snapshot dated before ``as_of``; "this week"
with the latest one dated at least 7 days before (until a week of history
exists, the oldest one, and ``compare.week.days`` says how many days that is).
``build.mode`` is "live" for a scheduled run and "backfill" for a past day
rebuilt from point-in-time data (see ``data/vintages.py``). A widget that only
shows moves needs ``compare``, ``watchlist`` and ``brief``; the rest is for
drill-down. ``status.json`` next to ``latest.json`` says whether the last
scheduled run worked.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from macro_dsge.agents import (
    AGENTS, INDICATORS, SHOCK_GROUPS, STEADY_STATE_DEVIATIONS, Indicator, evaluate,
    indicator_weights, shock_contributions,
)
from macro_dsge.bundle import Bundle
from macro_dsge.kalman import SmootherResult
from macro_dsge.pipeline import ModelData
from macro_dsge.paths import OUTPUT_DIR, SNAPSHOT_DIR
from macro_dsge.story import build_story

SCHEMA = "macro-dsge/snapshot@1"
STATUS_SCHEMA = "macro-dsge/status@1"
WEEK_DAYS = 7
FLAT_Z = 0.05  # moves smaller than this many standard deviations read as "flat"
# The fixed rows a "moves only" widget shows: (indicator id, short name).
WATCHLIST = [
    ("agg_output_gap", "产出缺口"),
    ("agg_gdp_growth", "当季 GDP 增长"),
    ("agg_core_pce", "当季核心 PCE"),
    ("hh_real_rate_gap", "实际利率−自然利率"),
    ("cb_expected_rate_4q", "一年后预期利率"),
    ("fin_spread", "信用利差"),
    ("anc_natural_rate", "自然利率 r*"),
    ("anc_inflation_target", "通胀锚 π*"),
]
HEADLINE_IDS = ["agg_output_gap", "hh_real_rate_gap", "agg_core_pce", "cb_expected_rate_4q", "anc_natural_rate"]
DRIVER_IDS = ["agg_output_gap", "agg_core_pce", "hh_real_rate_gap", "cb_policy_rate"]

NOTES = [
    "参数用 DSGE.jl 自带的 Model 1002 取值（纽约联储早年的后验众数），尚未用最新数据重新估计。",
    "模型把人均工时当作平稳变量；2010 年后人口老龄化使工时持续低于长期均值，产出缺口和工时类指标的水平因此偏负，看每日变化比看水平更可靠。",
    "当季数值由日度/月度代理推出，误差方差由历史回测估计；季度官方数据公布后会被替换。",
    "未来 1–6 季预期政策利率用 GSW 国债曲线代替纽约联储使用的 OIS，含少量期限溢价。",
]


def _quarter_label(ts: pd.Timestamp) -> str:
    p = ts.to_period("Q")
    return f"{p.year}Q{p.quarter}"


def _reading(ind: Indicator, value: float) -> str:
    if not ind.threshold:
        return ""
    if value > ind.threshold:
        return ind.positive
    if value < -ind.threshold:
        return ind.negative
    return ind.neutral


def _fmt(x: float, d: int = 2) -> str:
    return f"{x:+.{d}f}"


_DATE_STEM = re.compile(r"\d{4}-\d{2}-\d{2}")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def comparison_snapshots(as_of: pd.Timestamp, directory: Path = SNAPSHOT_DIR) -> dict[str, dict | None]:
    """The snapshots that "today" and "this week" compare with."""
    if not directory.exists():
        return {"day": None, "week": None}
    before = as_of.strftime("%Y-%m-%d")
    files = sorted(p for p in directory.glob("*.json") if _DATE_STEM.fullmatch(p.stem) and p.stem < before)
    if not files:
        return {"day": None, "week": None}
    cutoff = (as_of - pd.Timedelta(days=WEEK_DAYS)).strftime("%Y-%m-%d")
    week_files = [p for p in files if p.stem <= cutoff]
    week_path = week_files[-1] if week_files else files[0]
    day = _load(files[-1])
    return {"day": day, "week": day if week_path == files[-1] else _load(week_path)}


def previous_snapshot(as_of: pd.Timestamp, directory: Path = SNAPSHOT_DIR) -> dict | None:
    return comparison_snapshots(as_of, directory)["day"]


def _change(ind: Indicator, value: float, sd: float, before: float | None) -> dict | None:
    if before is None:
        return None
    # Snapshots store values rounded to 4 decimals; compare like with like so
    # an unchanged value gives exactly zero.
    ch = round(round(value, 4) - before, 4)
    flat = abs(ch) < 10 ** -ind.decimals
    return {"change": ch, "z": None if sd < 1e-6 else round(ch / sd, 3),
            "direction": "" if flat else (ind.up if ch > 0 else ind.down)}


def _compare_meta(other: dict | None, as_of: pd.Timestamp, quarter: str) -> dict | None:
    if other is None:
        return None
    return {"as_of": other["as_of"], "days": (as_of - pd.Timestamp(other["as_of"])).days,
            "quarter_changed": other.get("quarter", {}).get("current") != quarter}


def _diff(value: float, before: float | None) -> float | None:
    return None if before is None else round(round(value, 4) - before, 4)


def _prev_index(prev: dict | None) -> dict[str, dict]:
    if not prev:
        return {}
    out = {}
    for ag in prev.get("agents", []):
        for ind in ag.get("indicators", []):
            out[ind["id"]] = ind
    for dev in prev.get("steady_state", {}).get("deviations", []):
        out["ss:" + dev["id"]] = dev
    for key, rows in prev.get("drivers", {}).items():
        for row in rows:
            out[f"drv:{key}:{row['group']}"] = row
    return out


def _inputs_table(data: ModelData, proxies: list) -> list[dict]:
    """The last two quarters of observations, for spotting new data next time."""
    rows = []
    for q in data.frame.index[-2:]:
        for col in data.frame.columns:
            v = data.frame.at[q, col]
            if pd.isna(v):
                continue
            rows.append({"quarter": _quarter_label(q), "observable": col, "value": float(v),
                         "source": data.sources.at[q, col]})
    return rows


def _new_inputs(inputs: list[dict], other: dict | None) -> list[dict]:
    """Observations that are new or revised relative to an earlier snapshot."""
    if other is None:
        return []
    before = {(r["quarter"], r["observable"]): r for r in other.get("data", {}).get("inputs", [])}
    out = []
    for r in inputs:
        old = before.get((r["quarter"], r["observable"]))
        if old is None or abs(old["value"] - r["value"]) > 1e-9 or old["source"] != r["source"]:
            out.append({**r, "previous": None if old is None else old["value"],
                        "previous_source": None if old is None else old["source"]})
    return out


def _series_updates(latest: list[dict], other: dict | None) -> list[dict]:
    """Raw series with a newer observation, or a changed latest value
    (e.g. a GDPNow revision), relative to an earlier snapshot."""
    if other is None:
        return []
    before = {r["series"]: r for r in other.get("data", {}).get("latest", [])}
    out = []
    for r in latest:
        old = before.get(r["series"])
        if old is None:
            continue
        moved = r["last_observation"] != old["last_observation"]
        revised = (r.get("last_value") is not None and old.get("last_value") is not None
                   and abs(r["last_value"] - old["last_value"]) > 1e-9)
        if moved or revised:
            out.append({"series": r["series"], "last_observation": r["last_observation"],
                        "previous_observation": old["last_observation"],
                        "last_value": r.get("last_value"), "previous_value": old.get("last_value")})
    return out


def build_snapshot(b: Bundle, data: ModelData, res: SmootherResult, proxies: list,
                   as_of: pd.Timestamp, latest_raw: dict[str, str],
                   prev: dict | None = None, week: dict | None = None,
                   fetch_failures: list[dict] | None = None,
                   latest_values: dict[str, float] | None = None,
                   build: dict | None = None) -> dict:
    s_T, V_T = res.smoothed[-1], res.smoothed_cov[-1]
    s_prevq = res.smoothed[-2]
    contrib = shock_contributions(b, res.smoothed_shocks, res.smoothed)
    comps = {"day": prev, "week": week}
    idx = {k: _prev_index(v) for k, v in comps.items()}
    q = data.dates[-1]
    end_q = q + pd.offsets.QuarterBegin(1, startingMonth=1)
    progress = float(np.clip((as_of - q).days / (end_q - q).days, 0, 1))

    values = {}
    agents_out = []
    for ag in AGENTS:
        inds_out = []
        for ind in [i for i in INDICATORS if i.agent == ag.id]:
            iv = evaluate(ind, b, s_T, V_T, contrib)
            wt = indicator_weights(ind, b)
            last_q = float(wt.w @ s_prevq + wt.c)
            changes = {k: _change(ind, iv.value, iv.sd, idx[k].get(ind.id, {}).get("value")) for k in comps}
            day = changes["day"]
            row = {
                "id": ind.id, "name": ind.name, "unit": ind.unit,
                "value": round(iv.value, 4), "sd": round(iv.sd, 4),
                "last_quarter": round(last_q, 4),
                "change": None if day is None else day["change"],
                "change_z": None if day is None else day["z"],
                "direction": "" if day is None else day["direction"],
                "changes": changes,
                "reading": _reading(ind, iv.value),
                "contributions": {k: round(v, 4) for k, v in iv.contributions.items()},
            }
            values[ind.id] = row
            inds_out.append(row)
        agents_out.append({"id": ag.id, "name": ag.name, "blurb": ag.blurb,
                           "summary": _agent_summary(inds_out),
                           "moves": {k: _agent_move(inds_out, k) for k in comps},
                           "indicators": inds_out})

    # Steady state: fixed values and today's deviations from it.
    fixed = _steady_state_fixed(b)
    deviations = []
    for state, name, note in STEADY_STATE_DEVIATIONS:
        i = b.state_index(state)
        v = float(s_T[i])
        deviations.append({"id": state, "name": name, "note": note, "value": round(v, 4),
                           "sd": round(float(np.sqrt(max(V_T[i, i], 0))), 4),
                           "change": _diff(v, idx["day"].get("ss:" + state, {}).get("value")),
                           "change_week": _diff(v, idx["week"].get("ss:" + state, {}).get("value"))})

    drivers = {}
    group_names = {g: n for g, n, _ in SHOCK_GROUPS} | {"initial": "初始条件与常数"}
    for iid in DRIVER_IDS:
        rows = []
        for gid, val in values[iid]["contributions"].items():
            key = f"drv:{iid}:{gid}"
            rows.append({"group": gid, "name": group_names[gid], "value": round(val, 4),
                         "change": _diff(val, idx["day"].get(key, {}).get("value")),
                         "change_week": _diff(val, idx["week"].get(key, {}).get("value"))})
        rows.sort(key=lambda r: -abs(r["value"]))
        drivers[iid] = rows

    def week_change(iid):
        w = values[iid]["changes"]["week"]
        return None if w is None else w["change"]

    headline = [{**{k: values[i][k] for k in ("id", "name", "value", "unit", "change")},
                 "change_week": week_change(i), "reading": values[i]["reading"]}
                for i in HEADLINE_IDS]
    watchlist = [{"id": i, "name": short, "full_name": values[i]["name"], "unit": values[i]["unit"],
                  "value": values[i]["value"], "changes": values[i]["changes"]}
                 for i, short in WATCHLIST]
    quarter = _quarter_label(q)
    inputs = _inputs_table(data, proxies)
    latest = [{"series": k, "last_observation": v,
               **({} if latest_values is None or k not in latest_values
                  else {"last_value": round(float(latest_values[k]), 6)})}
              for k, v in sorted(latest_raw.items())]

    snap = {
        "schema": SCHEMA,
        "as_of": as_of.strftime("%Y-%m-%d"),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "build": build or {"mode": "live"},
        "model": {
            "spec": b.raw["model"]["spec"], "subspec": b.raw["model"]["subspec"],
            "description": b.raw["model"]["description"],
            "parameter_source": b.raw["model"]["parameter_source"],
            "bundle_exported_at": b.raw["model"]["exported_at"],
            "loglik": round(res.loglik, 3),
        },
        "quarter": {"current": quarter, "progress": round(progress, 3)},
        "compare_to": None if prev is None else {"as_of": prev["as_of"]},
        "compare": {k: _compare_meta(v, as_of, quarter) for k, v in comps.items()},
        "watchlist": watchlist,
        "headline": headline,
        "agents": agents_out,
        "steady_state": {
            "note": "稳态由模型参数决定，每天不会变；变的是经济相对稳态的偏离，以及长期锚。",
            "fixed": fixed, "deviations": deviations,
        },
        "drivers": drivers,
        "forecast": _forecast(b, s_T, q),
        "data": {
            "proxies": [
                {"quarter": _quarter_label(p.date), "observable": p.observable, "value": round(p.value, 4),
                 "sd": round(float(np.sqrt(p.noise_var)), 4), "bias_correction": round(-p.bias, 4),
                 "coverage": p.coverage, "desc": p.desc, "inputs_last": p.inputs_last}
                for p in proxies if p.date >= data.dates[-2]
            ],
            "latest": latest,
            "series_updates": {"day": _series_updates(latest, prev), "week": _series_updates(latest, week)},
            "inputs": inputs,
            "new_since_previous": _new_inputs(inputs, prev),
            "new_this_week": _new_inputs(inputs, week),
            "fetch_failures": list(fetch_failures or []),
        },
        "notes": NOTES,
    }
    snap["story"] = build_story(snap)
    return snap


def _agent_summary(rows: list[dict]) -> str:
    parts = []
    level = next((r for r in rows if r["reading"]), None)
    if level:
        parts.append(f"{level['reading']}（{level['name']} {_fmt(level['value'])}{_unit_short(level['unit'])}）")
    else:
        parts.append("，".join(f"{r['name']} {r['value']:.2f}{_unit_short(r['unit'])}" for r in rows[:2]))
    compared = [r for r in rows if r["change_z"] is not None]
    if compared:
        top = max(compared, key=lambda r: abs(r["change_z"]))
        if abs(top["change_z"]) >= 0.05 and top["direction"]:
            parts.append(f"较上次：{top['name']} {_fmt(top['change'], 3)}，{top['direction']}")
        else:
            parts.append("较上次基本持平")
    return "；".join(parts)


def _agent_move(rows: list[dict], key: str) -> str | None:
    """The agent's largest move (in standard deviations) over ``key``."""
    if all(r["changes"][key] is None for r in rows):
        return None
    moved = [r for r in rows if r["changes"][key] is not None and r["changes"][key]["direction"]
             and r["changes"][key]["z"] is not None and abs(r["changes"][key]["z"]) >= FLAT_Z]
    if not moved:
        return "基本持平"
    top = max(moved, key=lambda r: abs(r["changes"][key]["z"]))
    c = top["changes"][key]
    return f"{top['name']} {_signed(c['change'])}，{c['direction']}"


def _signed(x: float | None, d: int = 2) -> str:
    if x is None:
        return "—"
    v = round(x, d)
    return f"{0:.{d}f}" if v == 0 else f"{v:+.{d}f}"


def _unit_short(unit: str) -> str:
    return "pp" if unit.startswith("百分点") else ("%" if unit.startswith("%") else "")


def _steady_state_fixed(b: Bundle) -> list[dict]:
    dd = dict(zip(b.observables, b.DD))
    growth = 4 * dd["obs_gdp"]
    infl = 4 * dd["obs_corepce"]
    nominal = 4 * dd["obs_nominalrate"]
    return [
        {"name": "人均实际增长", "value": round(growth, 3), "unit": "%（年化）"},
        {"name": "通胀（核心 PCE）", "value": round(infl, 3), "unit": "%（年化）"},
        {"name": "名义政策利率", "value": round(nominal, 3), "unit": "%（年化）"},
        {"name": "实际利率", "value": round(nominal - infl, 3), "unit": "%（年化）"},
        {"name": "信用利差", "value": round(4 * dd["obs_spread"], 3), "unit": "百分点（年化）"},
    ]


def _forecast(b: Bundle, s_T: np.ndarray, q: pd.Timestamp, horizon: int = 4) -> dict:
    rows = {k: b.observables.index(k) for k in ("obs_gdp", "obs_corepce", "obs_nominalrate")}
    s = s_T.copy()
    out = {"quarters": [], "gdp_growth": [], "core_pce": [], "policy_rate": [],
           "note": "模型条件均值；GDP 为人均、年化（近似 = 季度值 × 4）。"}
    for h in range(1, horizon + 1):
        s = b.TTT @ s + b.CCC
        qh = q + pd.offsets.QuarterBegin(h, startingMonth=1)
        out["quarters"].append(_quarter_label(qh))
        out["gdp_growth"].append(round(4 * float(b.ZZ[rows["obs_gdp"]] @ s + b.DD[rows["obs_gdp"]]), 3))
        out["core_pce"].append(round(4 * float(b.ZZ[rows["obs_corepce"]] @ s + b.DD[rows["obs_corepce"]]), 3))
        out["policy_rate"].append(round(4 * float(b.ZZ[rows["obs_nominalrate"]] @ s + b.DD[rows["obs_nominalrate"]]), 3))
    return out


def _atomic_write(path: Path, text: str) -> None:
    """Write via a temporary file so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_snapshot(snap: dict, directory: Path = SNAPSHOT_DIR, *, latest: bool = True) -> Path:
    """Write the dated file, and with ``latest`` also ``output/latest.json``."""
    path = directory / f"{snap['as_of']}.json"
    text = json.dumps(snap, ensure_ascii=False, indent=1)
    _atomic_write(path, text)
    if latest:
        _atomic_write(directory.parent / "latest.json", text)
    return path


def write_status(ok: bool, as_of: pd.Timestamp, *, error: str | None = None,
                 fetch_failures: list[dict] | None = None, directory: Path = OUTPUT_DIR) -> Path:
    """Record the outcome of the last run, so a widget can show stale data or failures."""
    try:
        latest = _load(directory / "latest.json")["as_of"]
    except (OSError, ValueError, KeyError):
        latest = None
    status = {
        "schema": STATUS_SCHEMA,
        "last_attempt": datetime.now().isoformat(timespec="seconds"),
        "ok": ok,
        "as_of": as_of.strftime("%Y-%m-%d"),
        "latest_snapshot": latest,
        "error": error,
        "fetch_failures": list(fetch_failures or []),
    }
    path = directory / "status.json"
    _atomic_write(path, json.dumps(status, ensure_ascii=False, indent=1))
    return path


def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _ljust(text: str, n: int) -> str:
    return text + " " * max(n - _width(text), 0)


def _rjust(text: str, n: int) -> str:
    return " " * max(n - _width(text), 0) + text


def _move(changes: dict | None, key: str) -> str:
    c = (changes or {}).get(key)
    return _signed(None if c is None else c["change"])


def _update_text(u: dict) -> str:
    if u["last_observation"] != u["previous_observation"]:
        return f"{u['series']} 到 {u['last_observation'][5:]}"
    return f"{u['series']} {u['previous_value']:.2f}→{u['last_value']:.2f}"


def render_text(snap: dict) -> str:
    """Plain-text morning summary: today's and this week's moves."""
    if "watchlist" not in snap:
        return "这份快照是旧格式，重新运行 macro-dsge update 即可。"
    q = snap["quarter"]
    lines = [f"宏观 DSGE 日报  {snap['as_of']}（当季 {q['current']}，进度 {q['progress']:.0%}）"]
    brief = snap.get("brief")
    if brief and brief.get("headline"):
        lines.append(brief["headline"] + ("。" + brief["detail"] if brief.get("detail") else ""))
    day, week = snap["compare"]["day"], snap["compare"]["week"]
    if day is None:
        lines.append("还没有更早的快照，下次运行起显示变化。")
    else:
        wk = f"较 {week['as_of']}"
        if week["days"] < WEEK_DAYS:
            wk += f"（历史还不满一周，实际 {week['days']} 天）"
        lines.append(f"今日 = 较 {day['as_of']}；本周 = {wk}；变化单位：百分点")
        if week["quarter_changed"]:
            lines.append("注意：对比日在上一季度，变化里含换季的影响。")
    lines.append("")
    lines.append("  " + _ljust("", 20) + _rjust("今日", 8) + _rjust("本周", 8) + _rjust("现值", 10))
    for w in snap["watchlist"]:
        value = f"{w['value']:.2f}{_unit_short(w['unit'])}"
        lines.append("  " + _ljust(w["name"], 20) + _rjust(_move(w["changes"], "day"), 8)
                     + _rjust(_move(w["changes"], "week"), 8) + _rjust(value, 10))
    lines.append("")
    devs = "  ".join(f"{d['name']} {_signed(d['change'])}/{_signed(d['change_week'])}"
                     for d in snap["steady_state"]["deviations"])
    lines.append(f"相对稳态路径（今日/本周）：{devs}")
    lines.append("")
    lines.append("各主体：")
    for ag in snap["agents"]:
        mv = ag.get("moves", {})
        if mv.get("week") is None:
            lines.append(f"  【{ag['name']}】{ag['summary']}")
        else:
            lines.append(f"  【{ag['name']}】本周 {mv['week']}；今日 {mv['day']}")
    updates = snap["data"].get("series_updates", {})
    for key, label in (("day", "今日新数据"), ("week", "本周新数据")):
        rows = updates.get(key) or []
        if rows:
            lines.append(f"{label}：" + "，".join(_update_text(u) for u in rows))
    fails = snap["data"].get("fetch_failures", [])
    if fails:
        lines.append("下载失败、沿用缓存：" + "，".join(f["file"] for f in fails))
    return "\n".join(lines)
