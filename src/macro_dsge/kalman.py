"""Kalman filter and Durbin-Koopman smoother for linear state-space models.

Timing follows DSGE.jl:

    s_t = T_t s_{t-1} + R_t eps_t + C_t,   eps_t ~ N(0, Q_t)
    y_t = Z_t s_t + D_t + u_t,              u_t   ~ N(0, H_t)

``y`` may contain NaN for missing observations; each period uses only the
observed rows. System matrices may change over time (regimes), so they are
supplied per period.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import linalg


@dataclass(frozen=True)
class System:
    """One regime of the state-space system."""

    T: np.ndarray
    R: np.ndarray
    C: np.ndarray
    Z: np.ndarray
    D: np.ndarray
    Q: np.ndarray
    H: np.ndarray


@dataclass
class SmootherResult:
    loglik: float
    loglik_by_period: np.ndarray
    filtered: np.ndarray        # E[s_t | y_1..t]
    filtered_cov: np.ndarray
    smoothed: np.ndarray        # E[s_t | y_1..T]
    smoothed_cov: np.ndarray
    smoothed_shocks: np.ndarray  # E[eps_t | y_1..T]
    predicted: np.ndarray       # E[s_t | y_1..t-1]


def stationary_init(sys: System) -> tuple[np.ndarray, np.ndarray]:
    """Unconditional mean and covariance of the state (as DSGE.jl does)."""
    n = sys.T.shape[0]
    s0 = np.linalg.solve(np.eye(n) - sys.T, sys.C)
    rqr = sys.R @ sys.Q @ sys.R.T
    P0 = linalg.solve_discrete_lyapunov(sys.T, rqr)
    return s0, 0.5 * (P0 + P0.T)


def _chol_inverse(F: np.ndarray) -> tuple[np.ndarray, float]:
    c, low = linalg.cho_factor(F, lower=True, check_finite=False)
    Finv = linalg.cho_solve((c, low), np.eye(F.shape[0]), check_finite=False)
    logdet = 2.0 * np.sum(np.log(np.diag(c)))
    return Finv, logdet


def kalman_smoother(
    y: np.ndarray,
    systems: Sequence[System],
    s0: np.ndarray,
    P0: np.ndarray,
    *,
    loglik_start: int = 0,
) -> SmootherResult:
    """Run the filter and the disturbance smoother.

    ``systems[t]`` is the system that applies to period ``t``; its transition
    maps s_{t-1} into s_t. ``loglik_start`` excludes leading periods (a
    presample) from the reported likelihood without dropping their information.
    """
    y = np.asarray(y, dtype=float)
    nT, _ = y.shape
    n = s0.shape[0]
    if len(systems) != nT:
        raise ValueError("need one system per period")

    pred = np.zeros((nT, n))
    pred_cov = np.zeros((nT, n, n))
    filt = np.zeros((nT, n))
    filt_cov = np.zeros((nT, n, n))
    ll = np.zeros(nT)
    stash: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    a_prev, P_prev = np.asarray(s0, float), np.asarray(P0, float)
    for t in range(nT):
        sys = systems[t]
        a = sys.T @ a_prev + sys.C
        P = sys.T @ P_prev @ sys.T.T + sys.R @ sys.Q @ sys.R.T
        P = 0.5 * (P + P.T)
        pred[t], pred_cov[t] = a, P

        mask = ~np.isnan(y[t])
        if mask.any():
            Zs = sys.Z[mask]
            v = y[t, mask] - Zs @ a - sys.D[mask]
            F = Zs @ P @ Zs.T + sys.H[np.ix_(mask, mask)]
            Finv, logdet = _chol_inverse(0.5 * (F + F.T))
            Kf = P @ Zs.T @ Finv
            a_f = a + Kf @ v
            P_f = P - Kf @ Zs @ P
            ll[t] = -0.5 * (mask.sum() * np.log(2 * np.pi) + logdet + v @ Finv @ v)
        else:
            Zs = np.zeros((0, n))
            v = np.zeros(0)
            Finv = np.zeros((0, 0))
            Kf = np.zeros((n, 0))
            a_f, P_f = a, P
        filt[t], filt_cov[t] = a_f, 0.5 * (P_f + P_f.T)
        stash.append((Zs, v, Finv, Kf))
        a_prev, P_prev = a_f, filt_cov[t]

    # Durbin-Koopman backward pass. r holds r_t (information from t+1 on).
    smoothed = np.zeros((nT, n))
    smoothed_cov = np.zeros((nT, n, n))
    n_shocks = systems[0].R.shape[1]
    shocks = np.zeros((nT, n_shocks))
    r = np.zeros(n)
    N = np.zeros((n, n))
    eye = np.eye(n)
    for t in range(nT - 1, -1, -1):
        Zs, v, Finv, Kf = stash[t]
        if t < nT - 1:
            T_next = systems[t + 1].T
            M = (eye - Kf @ Zs).T @ T_next.T
            r_next_term = M @ r
            N_next_term = M @ N @ M.T
        else:
            r_next_term = np.zeros(n)
            N_next_term = np.zeros((n, n))
        r = Zs.T @ Finv @ v + r_next_term          # r_{t-1}
        N = Zs.T @ Finv @ Zs + N_next_term         # N_{t-1}
        smoothed[t] = pred[t] + pred_cov[t] @ r
        V = pred_cov[t] - pred_cov[t] @ N @ pred_cov[t]
        smoothed_cov[t] = 0.5 * (V + V.T)
        sys = systems[t]
        shocks[t] = sys.Q @ sys.R.T @ r

    return SmootherResult(
        loglik=float(ll[loglik_start:].sum()),
        loglik_by_period=ll,
        filtered=filt,
        filtered_cov=filt_cov,
        smoothed=smoothed,
        smoothed_cov=smoothed_cov,
        smoothed_shocks=shocks,
        predicted=pred,
    )
