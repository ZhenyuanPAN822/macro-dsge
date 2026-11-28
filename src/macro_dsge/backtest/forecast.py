"""Check 1 of config/dsge_value.toml: does the model forecast its own variables in real time?

Reads the forecasts and actuals written by ``origins.py`` and compares the DSGE with the
statistical benchmarks on the same quarterly information set, and the daily-run version
of the model with the Survey of Professional Forecasters.

    uv run --group backtest python -m macro_dsge.backtest.forecast
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd
from scipy import stats

from macro_dsge.backtest.origins import OUT_DIR, config_hash, load_config, quarter_start, shift_quarter

RESULT_FILE = OUT_DIR / "forecast_results.json"


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int) -> dict:
    """Diebold-Mariano test of equal squared-error loss with the Harvey-Leybourne-Newbold
    small-sample correction. ``h`` is the forecast's step count (1 = one step ahead); the
    long-run variance uses a rectangular kernel truncated at h - 1. t > 0: model 1 is worse."""
    d = np.asarray(e1, float) ** 2 - np.asarray(e2, float) ** 2
    n = len(d)
    dc = d - d.mean()
    var = dc @ dc / n
    for k in range(1, h):
        var += 2 * (dc[k:] @ dc[:-k]) / n
    if var <= 0 or n < 8:
        return {"t": float("nan"), "p": float("nan"), "n": n}
    dm = d.mean() / math.sqrt(var / n)
    t = dm * math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return {"t": float(t), "p": float(2 * (1 - stats.t.cdf(abs(t), n - 1))), "n": n}


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values. A test without a valid p-value counts as p = 1."""
    items = sorted(((1.0 if math.isnan(p) else p, k) for k, p in pvalues.items()))
    out, running = {}, 0.0
    for rank, (p, k) in enumerate(items):
        running = max(running, min(1.0, (len(items) - rank) * p))
        out[k] = running
    return out


def load(actual: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    fc = pd.read_csv(OUT_DIR / "forecasts.csv", parse_dates=["origin", "quarter"])
    acts = pd.read_csv(OUT_DIR / "actuals.csv", index_col=0, parse_dates=True)
    a = pd.DataFrame({"gdp": acts[f"gdp.{actual}"], "corepce": acts[f"corepce.{actual}"], "ffr": acts["ffr"]})
    return fc, a


def errors(fc: pd.DataFrame, actual: pd.DataFrame, which: str, target: str, h: int) -> pd.DataFrame:
    """Forecast errors (forecast - actual) of every model, one row per origin with all
    models present and the actual published."""
    sub = fc[(fc["set"] == which) & (fc["target"] == target) & (fc["h"] == h)]
    wide = sub.pivot(index="quarter", columns="model", values="value")
    wide = wide.join(actual[target].rename("actual"), how="inner").dropna()
    return wide.drop(columns="actual").sub(wide["actual"], axis=0)


def covid_mask(index: pd.DatetimeIndex, h: int, window: list[str], lead: int) -> np.ndarray:
    """True for forecasts to keep: neither the target quarter nor the last data quarter
    (``lead`` + h quarters before the target) lies in the pandemic window."""
    lo, hi = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    data_q = pd.DatetimeIndex([shift_quarter(q, -(h + lead)) for q in index])
    return ~(((index >= lo) & (index <= hi)) | ((data_q >= lo) & (data_q <= hi)))


def compare(err: pd.DataFrame, model: str, bench: str, h: int) -> dict:
    a, b = err[model].to_numpy(), err[bench].to_numpy()
    rm, rb = math.sqrt((a ** 2).mean()), math.sqrt((b ** 2).mean())
    return {"rmse": rm, "rmse_bench": rb, "ratio": rm / rb, **diebold_mariano(a, b, h + 1)}


def table(fc: pd.DataFrame, actual: pd.DataFrame, cfg: dict, which: str, model: str, benches: list[str],
          horizons: list[int], targets: list[str]) -> dict:
    ev = cfg["forecast"]["evaluation"]
    lead = 1 if which == "same_info" else 0     # quarters between the last data quarter and h = 0
    out: dict = {}
    for target in targets:
        for h in horizons:
            err = errors(fc, actual, which, target, h)
            if err.empty or model not in err:
                continue
            cell = {"n": int(len(err)), "first": str(err.index[0].date()), "last": str(err.index[-1].date()),
                    "rmse": {m: float(np.sqrt((err[m] ** 2).mean())) for m in err.columns},
                    "bias": {m: float(err[m].mean()) for m in err.columns},
                    "vs": {b: compare(err, model, b, h) for b in benches if b in err}}
            keep = covid_mask(err.index, h, ev["covid_quarters"], lead)
            ex = err[keep]
            cell["ex_covid"] = {"n": int(len(ex)), "rmse": {m: float(np.sqrt((ex[m] ** 2).mean())) for m in ex.columns},
                                "vs": {b: compare(ex, model, b, h) for b in benches if b in ex}}
            cell["subperiods"] = {}
            for lo, hi in ev["subperiods"]:
                part = err.loc[lo:hi]
                if len(part) >= 8:
                    cell["subperiods"][f"{lo[:4]}-{hi[:4]}"] = {
                        "n": int(len(part)),
                        "ratio": {b: float(np.sqrt((part[model] ** 2).mean() / (part[b] ** 2).mean()))
                                  for b in benches if b in part}}
            out[f"{target}.h{h}"] = cell
    return out


def verdict(ratio: float, p_adj: float) -> str:
    if ratio < 0.95 and p_adj < 0.10:
        return "更好"
    if ratio > 1.05 and p_adj < 0.10:
        return "更差"
    return "差不多"


def run() -> dict:
    cfg = load_config()
    f = cfg["forecast"]
    ev = f["evaluation"]
    out: dict = {"config_hash": config_hash()}
    for actual in (ev["actual_primary"], ev["actual_secondary"]):
        key = "first" if actual == "first_release" else actual
        fc, a = load(key)
        benches = [m for m in f["models"]["same_info"] if m != "dsge_q"]
        out[actual] = {
            "same_info": table(fc, a, cfg, "same_info", "dsge_q", benches, f["horizons"], list(a.columns)),
            "spf": table(fc, a, cfg, "spf", "dsge_full", ["spf"], f["models"]["spf_horizons"], ["gdp", "corepce"]),
        }
    prim = out[ev["actual_primary"]]["same_info"]
    raw_p = {f"{t}.h{h}.{b}": prim[f"{t}.h{h}"]["vs"][b]["p"]
             for t in ev["headline_targets"] for h in ev["headline_horizons"] for b in ev["headline_models"]}
    adj = holm(raw_p)
    out["headline"] = {k: {"ratio": prim[k.rsplit(".", 1)[0]]["vs"][k.rsplit(".", 1)[1]]["ratio"], "p": raw_p[k],
                           "p_holm": adj.get(k, float("nan")),
                           "verdict": verdict(prim[k.rsplit(".", 1)[0]]["vs"][k.rsplit(".", 1)[1]]["ratio"],
                                              adj.get(k, 1.0))} for k in raw_p}
    RESULT_FILE.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def main() -> int:
    out = run()
    prim = out["first_release"]["same_info"]
    print("同一信息集，首次公布值：RMSE（DSGE / naive / AR / BVAR）与 DSGE 相对各基准之比")
    for k, c in prim.items():
        r = c["rmse"]
        print(f"  {k:12s} n={c['n']:3d}  {r['dsge_q']:.2f} / {r['naive']:.2f} / {r['ar']:.2f} / {r['bvar']:.2f}   "
              + "  ".join(f"{b}: {v['ratio']:.2f} (p={v['p']:.2f})" for b, v in c["vs"].items()))
    print("与 SPF（首次公布值）：")
    for k, c in out["first_release"]["spf"].items():
        v = c["vs"]["spf"]
        print(f"  {k:12s} n={c['n']:3d}  DSGE {v['rmse']:.2f}  SPF {v['rmse_bench']:.2f}  比 {v['ratio']:.2f} (p={v['p']:.2f})")
    print("主要检验：")
    for k, v in out["headline"].items():
        print(f"  {k:18s} 比 {v['ratio']:.2f}  p={v['p']:.3f}  Holm p={v['p_holm']:.3f}  {v['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
