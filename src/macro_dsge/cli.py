"""Command line entry point.

    macro-dsge update   [--as-of YYYY-MM-DD] [--no-fetch] [--quiet]   build today's snapshot
    macro-dsge backfill [--days N] [--rebuild] [--as-of YYYY-MM-DD]  rebuild past days
    macro-dsge show                                                   print the latest snapshot
    macro-dsge keys                                                   which API keys are set (never their values)

The scheduled job runs ``macro-dsge update --quiet``. Before building today's
snapshot it rebuilds any of the last ``FILL_DAYS`` days that are missing (the
Mac was off, or this is the first run) from point-in-time data, so "today"
and "this week" always have a real comparison. Every update, failed or not,
rewrites ``output/status.json``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

from macro_dsge.brief import llm_brief, llm_settings, rule_brief
from macro_dsge.bundle import load_bundle
from macro_dsge.context import gather
from macro_dsge.data.sources import fetch_all, fetch_failures, load_all, load_series_specs, wait_for_network
from macro_dsge.data.vintages import ensure_vintages, raw_as_of
from macro_dsge.paths import OUTPUT_DIR, SNAPSHOT_DIR
from macro_dsge.pipeline import assemble_data, run_smoother
from macro_dsge.secrets import KEYS, api_key, key_source
from macro_dsge.snapshot import (
    build_snapshot, comparison_snapshots, render_text, write_snapshot, write_status,
)

FILL_DAYS = 8          # a week plus one day, so "this week" always has a baseline
BACKFILL_DAYS = 56     # default for `macro-dsge backfill`
WIDGET_APP = Path.home() / "Applications" / "MacroDSGE.app" / "Contents" / "MacOS" / "MacroDSGE"


def _build(bundle, specs, raw, as_of, *, build, failures=()) -> dict:
    data, proxies = assemble_data(bundle, raw, specs, as_of)
    res = run_smoother(bundle, data)
    latest = {k: str(v.index.max().date()) for k, v in raw.items() if len(v)}
    latest_values = {k: float(v.iloc[-1]) for k, v in raw.items() if len(v)}
    comps = comparison_snapshots(as_of)
    return build_snapshot(bundle, data, res, proxies, as_of, latest, comps["day"],
                          week=comps["week"], fetch_failures=list(failures),
                          latest_values=latest_values, build=build)


def _needs_build(day: pd.Timestamp, *, exact_available: bool) -> bool:
    """Missing, or an earlier backfill that could now be made exact."""
    path = SNAPSHOT_DIR / f"{day:%Y-%m-%d}.json"
    if not path.exists():
        return True
    try:
        build = json.loads(path.read_text(encoding="utf-8")).get("build")
    except (OSError, ValueError):
        return True
    if build is None:  # made before builds were recorded, possibly with look-ahead
        return True
    return exact_available and build.get("mode") == "backfill" and not build.get("fred_exact")


def backfill(as_of: pd.Timestamp, days: int, *, rebuild: bool = False, fetch: bool = True,
             bundle=None, specs=None, current=None) -> tuple[list[str], list[dict]]:
    """Rebuild the ``days`` days before ``as_of`` from data as published then.

    Oldest first, so each day compares with the rebuilt days before it.
    Returns the dates written and any failed downloads.
    """
    bundle = bundle or load_bundle()
    specs = specs or load_series_specs()
    current = current or load_all(specs)
    key = api_key("fred")
    targets = [as_of - pd.Timedelta(days=i) for i in range(days, 0, -1)]
    todo = [d for d in targets if rebuild or _needs_build(d, exact_available=key is not None)]
    if not todo:
        return [], []
    failures = ensure_vintages(specs, todo[0], key, through=todo[-1]) if key and fetch else []
    written = []
    for day in todo:
        raw, info = raw_as_of(specs, day, current)
        snap = _build(bundle, specs, raw, day, build=info)
        snap["brief"] = rule_brief(snap)
        write_snapshot(snap, latest=False)
        written.append(snap["as_of"])
    return written, failures


def update(as_of: pd.Timestamp, fetch: bool = True) -> dict:
    bundle = load_bundle()
    specs = load_series_specs()
    failures: list[dict] = []
    if fetch:
        wait_for_network()  # after a wake-up the network can take a moment
        failures = fetch_failures(fetch_all(specs))
    current = load_all(specs)
    filled, vintage_failures = backfill(as_of, FILL_DAYS, fetch=fetch,
                                        bundle=bundle, specs=specs, current=current)
    raw = {k: v[v.index <= as_of] for k, v in current.items()}
    snap = _build(bundle, specs, raw, as_of, build={"mode": "live", "backfilled": filled},
                  failures=failures + vintage_failures)
    descs = {sid: spec.desc for sid, spec in specs.items()}
    if fetch:
        day = snap["compare"]["day"]
        ctx = gather(as_of, pd.Timestamp(day["as_of"]) if day else None)
        snap["markets"] = ctx["markets"]
        snap["brief"] = llm_brief(snap, descs, ctx)
    else:
        snap["brief"] = rule_brief(snap)
    write_snapshot(snap)
    return snap


def reload_widgets() -> None:
    """Ask the widget to redraw now instead of at its next scheduled refresh."""
    if WIDGET_APP.exists():
        try:
            subprocess.run([str(WIDGET_APP), "--reload-widgets"], timeout=15,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _one_line(snap: dict) -> str:
    fails = snap["data"]["fetch_failures"]
    return (f"{datetime.now().isoformat(timespec='seconds')} ok as_of={snap['as_of']} "
            f"compare_day={(snap['compare']['day'] or {}).get('as_of')} "
            f"compare_week={(snap['compare']['week'] or {}).get('as_of')} "
            f"backfilled={len(snap['build'].get('backfilled', []))} "
            f"brief={snap['brief']['source']}{'(error)' if snap['brief'].get('error') else ''} "
            f"series_updated_today={len(snap['data']['series_updates']['day'])} fetch_failures={len(fails)}"
            + ("" if not fails else " (" + ", ".join(f["file"] for f in fails) + ")"))


KEY_USE = {
    "fred": "FRED：实时版本记录（回测必需；回补有它更准）和发布日历",
    "llm": "LLM：每日解读（任意 OpenAI 兼容接口）",
    "deepseek": "DeepSeek：没有 LLM key 时用它做每日解读",
    "alpaca_id": "Alpaca 行情（可选）",
    "alpaca_secret": "Alpaca 行情（可选）",
}


def show_keys() -> int:
    """Key status for people and agents setting the project up. Prints no key values."""
    for name, (env, service) in KEYS.items():
        src = key_source(name)
        state = f"已设置（{'环境变量' if src == 'env' else '钥匙串'}）" if src else "未设置"
        print(f"{state:<14} {env:<20} {service:<32} {KEY_USE.get(name, '')}")
    try:
        cfg = llm_settings()
        models = ", ".join(m for m, _ in cfg["models"])
        print(f"\n每日解读：{cfg['url']}  模型 {models}" + ("" if cfg["key"] else "（没有 key，改用规则生成的一句话）"))
    except Exception as err:   # a bad config/local.toml must not hide the key table
        print(f"\n每日解读的设置有误：{err}")
    return 0


def main(argv: list[str] | None = None) -> int:
    warnings.filterwarnings("ignore", category=UserWarning)  # openpyxl header noise
    parser = argparse.ArgumentParser(prog="macro-dsge")
    sub = parser.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("update", help="fetch data, run the model, write the snapshot")
    up.add_argument("--as-of", help="date to build the snapshot for (default: today)")
    up.add_argument("--no-fetch", action="store_true", help="use cached downloads")
    up.add_argument("--quiet", action="store_true", help="print one status line (for the scheduled job)")
    bf = sub.add_parser("backfill", help="rebuild past days from point-in-time data")
    bf.add_argument("--days", type=int, default=BACKFILL_DAYS)
    bf.add_argument("--rebuild", action="store_true", help="rebuild days that already have a snapshot")
    bf.add_argument("--as-of", help="rebuild the days before this date (default: today)")
    sub.add_parser("show", help="print the latest snapshot")
    sub.add_parser("keys", help="show which API keys are set and where the analysis goes (never prints keys)")
    args = parser.parse_args(argv)
    if args.cmd == "keys":
        return show_keys()

    today = pd.Timestamp.today().normalize()
    if args.cmd == "update":
        as_of = pd.Timestamp(args.as_of) if args.as_of else today
        try:
            snap = update(as_of, fetch=not args.no_fetch)
        except Exception as err:
            write_status(False, as_of, error=f"{type(err).__name__}: {err}")
            print(f"{datetime.now().isoformat(timespec='seconds')} failed as_of={as_of.date()}", file=sys.stderr)
            raise
        write_status(True, as_of, fetch_failures=snap["data"]["fetch_failures"])
        reload_widgets()
        print(_one_line(snap) if args.quiet else render_text(snap))
        return 0
    if args.cmd == "backfill":
        as_of = pd.Timestamp(args.as_of) if args.as_of else today
        written, failures = backfill(as_of, args.days, rebuild=args.rebuild)
        print(f"rebuilt {len(written)} days" + (f": {written[0]} … {written[-1]}" if written else ""))
        for f in failures:
            print(f"  vintage download failed, approximate data used: {f['file']}: {f['error']}")
        print("run `macro-dsge update` to refresh today's comparison")
        return 0
    if args.cmd == "show":
        path = OUTPUT_DIR / "latest.json"
        if not path.exists():
            print("还没有快照，先运行 macro-dsge update", file=sys.stderr)
            return 1
        print(render_text(json.loads(path.read_text(encoding="utf-8"))))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
