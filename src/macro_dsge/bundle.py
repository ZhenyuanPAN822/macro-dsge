"""Load a model bundle exported by model/export_bundle.jl."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from macro_dsge.kalman import System
from macro_dsge.paths import BUNDLE_DIR


@dataclass
class Bundle:
    raw: dict
    states: list[str]
    shocks: list[str]
    observables: list[str]
    observable_names: dict[str, str]
    pseudo: list[str]
    pseudo_names: dict[str, str]
    TTT: np.ndarray
    RRR: np.ndarray
    CCC: np.ndarray
    ZZ: np.ndarray
    DD: np.ndarray
    EE: np.ndarray
    ZZ_pseudo: np.ndarray
    DD_pseudo: np.ndarray
    regimes: list[tuple[str, pd.Timestamp, np.ndarray]]  # (name, start, QQ)
    parameters: dict[str, float] = field(default_factory=dict)
    steady_state: dict[str, float] = field(default_factory=dict)

    @property
    def presample_start(self) -> pd.Timestamp:
        return quarter_start(self.raw["dates"]["presample_start"])

    @property
    def n_presample(self) -> int:
        return int(self.raw["dates"]["n_presample_periods"])

    def state_index(self, name: str) -> int:
        return self.states.index(name)

    def shock_index(self, name: str) -> int:
        return self.shocks.index(name)

    def regime_for(self, date: pd.Timestamp) -> int:
        idx = 0
        for i, (_, start, _) in enumerate(self.regimes):
            if date >= start:
                idx = i
        return idx

    def system(self, regime: int) -> System:
        return System(self.TTT, self.RRR, self.CCC, self.ZZ, self.DD, self.regimes[regime][2], self.EE)

    def systems_for(self, dates: pd.DatetimeIndex) -> list[System]:
        cache = {i: self.system(i) for i in range(len(self.regimes))}
        return [cache[self.regime_for(d)] for d in dates]


def quarter_start(datestr: str) -> pd.Timestamp:
    """DSGE.jl stores quarters by their last day; we index by the first day."""
    return pd.Timestamp(datestr).to_period("Q").start_time


def load_bundle(path: Path | str | None = None) -> Bundle:
    path = Path(path) if path else BUNDLE_DIR / "m1002_ss10.json"
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    tr, ms, ps = raw["transition"], raw["measurement"], raw["pseudo_measurement"]
    arr = lambda x: np.asarray(x, dtype=float)  # noqa: E731
    return Bundle(
        raw=raw,
        states=raw["states"],
        shocks=raw["shocks"],
        observables=[o["key"] for o in raw["observables"]],
        observable_names={o["key"]: o["name"] for o in raw["observables"]},
        pseudo=[o["key"] for o in raw["pseudo_observables"]],
        pseudo_names={o["key"]: o["name"] for o in raw["pseudo_observables"]},
        TTT=arr(tr["TTT"]),
        RRR=arr(tr["RRR"]),
        CCC=arr(tr["CCC"]),
        ZZ=arr(ms["ZZ"]),
        DD=arr(ms["DD"]),
        EE=arr(ms["EE"]),
        ZZ_pseudo=arr(ps["ZZ"]),
        DD_pseudo=arr(ps["DD"]),
        regimes=[(r["name"], quarter_start(r["start"]), arr(r["QQ"])) for r in raw["regimes"]],
        parameters={p["key"]: p["value"] for p in raw["parameters"]},
        steady_state={p["key"]: p["value"] for p in raw["steady_state"]},
    )
