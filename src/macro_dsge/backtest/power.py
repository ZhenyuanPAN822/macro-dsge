"""Positive control: could the pre-registered design have found a signal of realistic size?

Adds one synthetic feature whose correlation with next month's market excess return is
``rho`` (true R² ≈ rho²) to the DSGE features, runs the same walk-forward timing model,
and records how often the out-of-sample tests detect it. A one-variable expanding OLS on
the same synthetic feature shows what a simpler learner would have found.

    uv run --group backtest python -m macro_dsge.backtest.power     # about 15 minutes

This is a diagnostic, not a strategy: the synthetic feature uses the realised returns.
"""

from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd

from macro_dsge.backtest import evaluate as ev
from macro_dsge.backtest.config import load_config
from macro_dsge.backtest.returns import load_returns
from macro_dsge.backtest.run import FEATURE_FILE, feature_sets, labels, run_timing
from macro_dsge.paths import PROJECT_ROOT

RHOS = [0.05, 0.10, 0.15, 0.20]
SEEDS = 10
OUT = PROJECT_ROOT / "results" / "backtest" / "power.json"


def _ols(sig: np.ndarray, y: pd.Series, min_train: int) -> pd.Series:
    """Expanding one-variable OLS; the prediction for row i uses rows before i only."""
    days, yv = y.index, y.to_numpy()
    return pd.Series({days[i]: np.polyval(np.polyfit(sig[:i], yv[:i], 1), sig[i])
                      for i in range(min_train, len(days))})


def main() -> int:
    warnings.filterwarnings("ignore")
    cfg = load_config()
    rets = load_returns()
    raw = pd.read_csv(FEATURE_FILE, index_col=0, parse_dates=True)
    raw = raw[raw.index >= cfg["sample"]["first_decision"]]
    lab = labels(raw.index, rets)
    keep = lab["market"].notna()
    raw, lab = raw[keep], {k: v[keep] for k, v in lab.items()}
    X0 = feature_sets(raw, cfg)["dsge"]
    y = lab["market"]
    hist = rets["market_excess"]
    prevailing = pd.Series({d: hist[hist.index <= d.to_period("M").to_timestamp(how="end")].mean() for d in y.index})
    out = []
    for rho in RHOS:
        rows = []
        for seed in range(SEEDS):
            rng = np.random.default_rng(1000 + seed)
            z = (y - y.mean()) / y.std()
            sig = (rho * z + np.sqrt(1 - rho ** 2) * rng.normal(size=len(y))).to_numpy()
            X = X0.copy()
            X["synthetic"] = sig
            res, w, r, _ = run_timing(X, lab, cfg, n_jobs=8)
            active = r - y.reindex(r.index)
            ols = _ols(sig, y, cfg["sample"]["min_train_months"])
            rows.append({
                "seed": seed,
                "design_oos_r2": ev.oos_r2(res.predictions, y, prevailing),
                "design_cw_p": ev.clark_west(res.predictions, y, prevailing)["p_one_sided"],
                "design_info_ratio": float(active.mean() / active.std() * np.sqrt(12)),
                "ols_oos_r2": ev.oos_r2(ols, y, prevailing),
                "ols_cw_p": ev.clark_west(ols, y, prevailing)["p_one_sided"],
            })
        df = pd.DataFrame(rows)
        item = {"rho": rho, "true_r2": rho ** 2, "seeds": SEEDS,
                "design_oos_r2_mean": float(df["design_oos_r2"].mean()),
                "design_detected": int((df["design_cw_p"] < 0.05).sum()),
                "design_info_ratio_mean": float(df["design_info_ratio"].mean()),
                "ols_oos_r2_mean": float(df["ols_oos_r2"].mean()),
                "ols_detected": int((df["ols_cw_p"] < 0.05).sum()),
                "runs": rows}
        out.append(item)
        print(f"rho={rho:.2f} (R²≈{rho ** 2:.2%}): design OOS R² {item['design_oos_r2_mean']:+.3f}, "
              f"detected {item['design_detected']}/{SEEDS}, IR {item['design_info_ratio_mean']:+.2f} | "
              f"OLS OOS R² {item['ols_oos_r2_mean']:+.3f}, detected {item['ols_detected']}/{SEEDS}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"features": str(FEATURE_FILE.name), "results": out}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
