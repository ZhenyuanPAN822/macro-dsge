"""Compare the Python filter/smoother with DSGE.jl on the same data.

    uv run python scripts/crosscheck_julia.py

Builds the official quarterly data, runs both implementations and prints the
largest differences. Run it again after re-exporting the bundle or changing
the model.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)

from macro_dsge.bundle import load_bundle  # noqa: E402
from macro_dsge.data.sources import fetch_all, load_all, load_series_specs  # noqa: E402
from macro_dsge.paths import PROJECT_ROOT  # noqa: E402
from macro_dsge.pipeline import official_data, run_smoother  # noqa: E402


def main() -> int:
    bundle = load_bundle()
    specs = load_series_specs()
    fetch_all(specs)
    data = official_data(bundle, load_all(specs), specs)
    py = run_smoother(bundle, data)

    with tempfile.TemporaryDirectory() as tmp:
        csv = Path(tmp) / "data.csv"
        out = Path(tmp) / "julia.json"
        frame = data.frame.copy()
        frame.index = frame.index.strftime("%Y-%m-%d")
        frame.to_csv(csv, na_rep="")
        cmd = ["julia", "+lts", "--project=model", "model/check_likelihood.jl", str(csv), str(out)]
        proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
        if proc.returncode != 0:
            err = [ln for ln in proc.stderr.splitlines() if not ln.startswith("WARNING: method")]
            print("\n".join(err[-25:]))
            return 2
        jl = json.loads(out.read_text())

    jl_states = np.asarray(jl["smoothed_states"])
    n_endo = jl_states.shape[1]
    print(f"periods: {len(data.dates)}  ({data.dates[0].date()} – {data.dates[-1].date()})")
    print(f"loglik main sample  python={py.loglik:.6f}  julia={jl['loglh_main']:.6f}  "
          f"diff={py.loglik - jl['loglh_main']:.2e}")
    per = np.abs(py.loglik_by_period - np.asarray(jl["loglh"])).max()
    print(f"max per-period loglik diff: {per:.2e}")
    sdiff = np.abs(py.smoothed[:, :n_endo] - jl_states).max()
    print(f"max smoothed-state diff:    {sdiff:.2e}  (over {n_endo} states)")
    shdiff = np.abs(py.smoothed_shocks[-1] - np.asarray(jl["smoothed_shocks_last"])).max()
    print(f"max last-period shock diff: {shdiff:.2e}")
    ok = abs(py.loglik - jl["loglh_main"]) < 1e-6 and sdiff < 1e-6
    print("MATCH" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
