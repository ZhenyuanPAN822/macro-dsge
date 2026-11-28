"""Checks 2 and 3 of config/dsge_value.toml.

2. Reliability (Orphanides & van Norden 2002): how far the state estimates made in real
   time are from the ones made with today's data and parameters.
3. External validation: the technology series the model infers without ever seeing TFP
   data, against Fernald's measured TFP.

    uv run --group backtest python -m macro_dsge.backtest.states
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from macro_dsge.backtest.origins import OUT_DIR, STATE_SERIES, config_hash, load_config
from macro_dsge.paths import RAW_DIR

RESULT_FILE = OUT_DIR / "states_results.json"
GAPS = {"agg_output_gap", "hh_real_rate_gap", "hp_gap"}     # series whose sign against zero has a meaning


def revision_stats(rt: pd.Series, final: pd.Series, *, sign: bool) -> dict:
    """Real-time against final estimates of the same quarters."""
    both = pd.concat([rt.rename("rt"), final.rename("final")], axis=1).dropna()
    rev = both["final"] - both["rt"]
    out = {"n": int(len(both)), "corr": float(both["rt"].corr(both["final"])),
           "noise_to_signal": float(rev.std(ddof=1) / both["final"].std(ddof=1)),
           "mean_revision": float(rev.mean()), "rms_revision": float(np.sqrt((rev ** 2).mean())),
           "sd_final": float(both["final"].std(ddof=1))}
    if sign:
        out["same_sign"] = float((np.sign(both["rt"]) == np.sign(both["final"])).mean())
    return out


def realtime_series(paths: pd.DataFrame, col: str) -> pd.Series:
    """Each quarter's estimate from the first origin after it (the origin's last quarter)."""
    last = paths.groupby("origin")["quarter"].transform("max")
    rows = paths[paths["quarter"] == last]
    return rows.set_index("quarter")[col].sort_index()


def reliability(cfg: dict) -> dict:
    r = cfg["reliability"]
    paths = pd.read_csv(OUT_DIR / "paths.csv", parse_dates=["quarter", "origin"])
    final = pd.read_csv(OUT_DIR / "final.csv", index_col=0, parse_dates=True)
    hp_rt = pd.read_csv(OUT_DIR / "hp_realtime.csv", parse_dates=["origin", "quarter"])
    hp_rt = hp_rt.drop_duplicates("quarter", keep="first").set_index("quarter")["hp_gap_rt"]
    lo, hi = r["first_quarter"], r["last_quarter"]
    series = {sid: (realtime_series(paths, f"{sid}.f"), final[f"{sid}.f"], final[f"{sid}.s"]) for sid in STATE_SERIES}
    series["hp_gap"] = (hp_rt, None, final["hp_gap_final"])
    # a quarter without a real-time value (GDP not out at its origin) stays a gap, so that
    # the 4-quarter change below is always taken over 4 calendar quarters
    series = {sid: (rt.reindex(final.index), quasi, fin) for sid, (rt, quasi, fin) in series.items()}
    out: dict = {}
    for sid, (rt, quasi, fin) in series.items():
        cell: dict = {}
        for label, f in (("level", lambda s: s), ("change_4q", lambda s: s - s.shift(4))):
            a, c = f(rt).loc[lo:hi], f(fin).loc[lo:hi]
            sign = sid in GAPS or label == "change_4q"
            cell[label] = {"realtime_vs_final": revision_stats(a, c, sign=sign)}
            if quasi is not None:
                b = f(quasi).loc[lo:hi]
                cell[label]["realtime_vs_quasi"] = revision_stats(a, b, sign=sign)   # data + parameters
                cell[label]["quasi_vs_final"] = revision_stats(b, c, sign=sign)       # hindsight (smoothing)
        out[sid] = cell
    keep = pd.DataFrame({f"{sid}.{k}": s.loc[lo:hi] for sid, (rt, quasi, fin) in series.items()
                         for k, s in (("realtime", rt), ("quasi", quasi), ("final", fin)) if s is not None})
    keep.rename_axis("quarter").to_csv(OUT_DIR / "reliability_series.csv")
    return out


# --------------------------------------------------------------------------


def block_bootstrap_corr(x: np.ndarray, y: np.ndarray, *, reps: int, block: int, seed: int = 0) -> tuple[float, float]:
    """90% interval of the correlation from a moving-block bootstrap of the pairs."""
    n = len(x)
    rng = np.random.default_rng(seed)
    nblocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(reps, nblocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n]
    xs, ys = x[idx], y[idx]
    xs = xs - xs.mean(axis=1, keepdims=True)
    ys = ys - ys.mean(axis=1, keepdims=True)
    c = (xs * ys).sum(axis=1) / np.sqrt((xs ** 2).sum(axis=1) * (ys ** 2).sum(axis=1))
    return float(np.quantile(c, 0.05)), float(np.quantile(c, 0.95))


def fernald_observable(column: str) -> pd.Series:
    """A Fernald TFP growth series in the units of the model's obs_tfp."""
    from macro_dsge.data.sources import _parse_fernald

    path = RAW_DIR / "fernald" / "quarterly_tfp.xlsx"
    g, alpha = _parse_fernald(path, column), _parse_fernald(path, "alpha")
    return ((g - g.mean()) / (4 * (1 - alpha))).dropna()


def shocks(cfg: dict) -> dict:
    s = cfg["shocks"]
    final = pd.read_csv(OUT_DIR / "final.csv", index_col=0, parse_dates=True)
    model = final["tfp_model"].loc[s["first_quarter"]:]
    out: dict = {}
    for name, column in (("unadjusted", "dtfp"), ("utilization_adjusted", "dtfp_util")):
        both = pd.concat([model.rename("model"), fernald_observable(column).rename("fernald")], axis=1).dropna()
        ma = both.rolling(4).mean().dropna()
        cell = {"n": int(len(both)), "first": str(both.index[0].date()), "last": str(both.index[-1].date())}
        for label, d in (("quarterly", both), ("ma_4q", ma)):
            lo, hi = block_bootstrap_corr(d["model"].to_numpy(), d["fernald"].to_numpy(),
                                          reps=s["bootstrap_reps"], block=s["bootstrap_block"])
            cell[label] = {"corr": float(d["model"].corr(d["fernald"])), "ci90": [lo, hi]}
        cell["sd_ratio_model_to_fernald"] = float(both["model"].std() / both["fernald"].std())
        out[name] = cell
        both.rename_axis("quarter").to_csv(OUT_DIR / f"tfp_{name}.csv")
    return out


def run() -> dict:
    cfg = load_config()
    out = {"config_hash": config_hash(), "reliability": reliability(cfg), "shocks": shocks(cfg)}
    RESULT_FILE.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def main() -> int:
    out = run()
    print("实时估计对事后估计（水平 / 4 季变化）：相关、噪声信号比、同号占比")
    for sid, cell in out["reliability"].items():
        for label in ("level", "change_4q"):
            v = cell[label]["realtime_vs_final"]
            sign = f"{v['same_sign']:.0%}" if "same_sign" in v else "  –"
            print(f"  {sid:22s} {label:10s} n={v['n']:3d}  corr {v['corr']:+.2f}  N/S {v['noise_to_signal']:.2f}  同号 {sign}")
    print("模型推断的 TFP 对 Fernald：")
    for name, cell in out["shocks"].items():
        q, m = cell["quarterly"], cell["ma_4q"]
        print(f"  {name:22s} n={cell['n']}  季度 corr {q['corr']:+.2f} [{q['ci90'][0]:+.2f}, {q['ci90'][1]:+.2f}]  "
              f"4 季均值 corr {m['corr']:+.2f} [{m['ci90'][0]:+.2f}, {m['ci90'][1]:+.2f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
