"""Assemble the model's data matrix and run the smoother."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from macro_dsge.bundle import Bundle
from macro_dsge.data.observables import model_observables, quarterly_levels
from macro_dsge.data.sources import SeriesSpec
from macro_dsge.kalman import SmootherResult, kalman_smoother, stationary_init


@dataclass
class ModelData:
    """Observations in model units, one row per quarter, bundle column order."""

    frame: pd.DataFrame            # official quarterly observations (+ proxies, if added)
    noise: pd.DataFrame            # extra measurement-error variance per cell (0 = none)
    sources: pd.DataFrame          # text label of where each cell came from

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.frame.index


def official_data(bundle: Bundle, raw: dict[str, pd.Series], specs: dict[str, SeriesSpec],
                  *, end: pd.Timestamp | None = None) -> ModelData:
    levels = quarterly_levels(raw, specs)
    start = bundle.presample_start
    last_complete = levels.dropna(how="all").index.max()
    obs = model_observables(
        levels,
        tfp_mean_start=start - pd.offsets.QuarterBegin(1, startingMonth=1),
        tfp_mean_end=last_complete,
    )
    end = end or obs.dropna(how="all").index.max()
    idx = pd.date_range(start, end, freq="QS")
    frame = pd.DataFrame(np.nan, index=idx, columns=bundle.observables)
    for col in bundle.observables:
        if col in obs:
            frame[col] = obs[col].reindex(idx)
    frame.index.name = "date"
    noise = pd.DataFrame(0.0, index=idx, columns=bundle.observables)
    sources = pd.DataFrame("", index=idx, columns=bundle.observables)
    sources[frame.notna()] = "official"
    return ModelData(frame, noise, sources)


def assemble_data(bundle: Bundle, raw: dict[str, pd.Series], specs: dict[str, SeriesSpec],
                  as_of: pd.Timestamp, proxy_config: dict | None = None) -> tuple[ModelData, list]:
    """Official data through the current quarter, plus mixed-frequency proxies."""
    from macro_dsge.data.proxies import build_proxies, quarter_of

    current_q = quarter_of(as_of)
    data = official_data(bundle, raw, specs, end=current_q)
    # Values published after ``as_of`` must not leak into a backdated run.
    proxies = build_proxies(data.frame, {k: v[v.index <= as_of] for k, v in raw.items()},
                            as_of, proxy_config)
    for p in proxies:
        if p.date in data.frame.index and p.observable in data.frame.columns:
            data.frame.at[p.date, p.observable] = p.value
            data.noise.at[p.date, p.observable] = p.noise_var
            data.sources.at[p.date, p.observable] = "proxy"
    return data, proxies


def run_smoother(bundle: Bundle, data: ModelData) -> SmootherResult:
    systems = bundle.systems_for(data.dates)
    if (data.noise.values > 0).any():
        systems = [
            sys if not (row > 0).any() else _with_noise(sys, row)
            for sys, row in zip(systems, data.noise.values)
        ]
    s0, P0 = stationary_init(systems[0])
    return kalman_smoother(data.frame.values, systems, s0, P0, loglik_start=bundle.n_presample)


def _with_noise(sys, extra_var: np.ndarray):
    from macro_dsge.kalman import System

    return System(sys.T, sys.R, sys.C, sys.Z, sys.D, sys.Q, sys.H + np.diag(extra_var))
