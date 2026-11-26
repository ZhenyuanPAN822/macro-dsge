"""Check the filter/smoother against exact Gaussian conditioning."""

import numpy as np
from scipy import stats

from macro_dsge.kalman import System, kalman_smoother, stationary_init


def _random_system(rng, n=3, k=2, m=2, scale=0.5):
    A = rng.normal(size=(n, n))
    T = scale * A / np.max(np.abs(np.linalg.eigvals(A)))
    R = rng.normal(size=(n, k))
    C = rng.normal(size=n) * 0.1
    Z = rng.normal(size=(m, n))
    D = rng.normal(size=m)
    Q = np.diag(rng.uniform(0.2, 1.0, size=k))
    H = np.diag(rng.uniform(0.05, 0.3, size=m))
    return System(T, R, C, Z, D, Q, H)


def _exact(y, systems, s0, P0):
    """Stack everything into one Gaussian vector and condition directly."""
    nT, m = y.shape
    n = s0.size
    k = systems[0].R.shape[1]
    nx = n + nT * k + nT * m
    # x = [s_0, eps_1..eps_T, u_1..u_T]
    mean_x = np.concatenate([s0, np.zeros(nT * k + nT * m)])
    cov_x = np.zeros((nx, nx))
    cov_x[:n, :n] = P0
    for t, sys in enumerate(systems):
        i = n + t * k
        cov_x[i:i + k, i:i + k] = sys.Q
        j = n + nT * k + t * m
        cov_x[j:j + m, j:j + m] = sys.H
    A_s = np.zeros((nT, n, nx))
    b_s = np.zeros((nT, n))
    prev_A = np.zeros((n, nx))
    prev_A[:, :n] = np.eye(n)
    prev_b = np.zeros(n)
    A_y = np.zeros((nT, m, nx))
    b_y = np.zeros((nT, m))
    for t, sys in enumerate(systems):
        cur_A = sys.T @ prev_A
        cur_A[:, n + t * k:n + (t + 1) * k] += sys.R
        cur_b = sys.T @ prev_b + sys.C
        A_s[t], b_s[t] = cur_A, cur_b
        A_y[t] = sys.Z @ cur_A
        A_y[t][:, n + nT * k + t * m:n + nT * k + (t + 1) * m] += np.eye(m)
        b_y[t] = sys.Z @ cur_b + sys.D
        prev_A, prev_b = cur_A, cur_b
    obs = ~np.isnan(y)
    Ay = A_y.reshape(nT * m, nx)[obs.ravel()]
    by = b_y.ravel()[obs.ravel()]
    mu_y = Ay @ mean_x + by
    S_yy = Ay @ cov_x @ Ay.T
    y_obs = y.ravel()[obs.ravel()]
    gain = cov_x @ Ay.T @ np.linalg.inv(S_yy)
    x_post = mean_x + gain @ (y_obs - mu_y)
    cov_post = cov_x - gain @ Ay @ cov_x
    states = np.einsum("tij,j->ti", A_s, x_post) + b_s
    state_cov = np.einsum("tij,jk,tlk->til", A_s, cov_post, A_s)
    shocks = x_post[n:n + nT * k].reshape(nT, k)
    loglik = stats.multivariate_normal(mu_y, S_yy).logpdf(y_obs)
    return states, state_cov, shocks, loglik


def test_matches_exact_conditioning_with_regimes_and_missing_data():
    rng = np.random.default_rng(7)
    sys_a = _random_system(rng)
    sys_b = _random_system(rng)
    nT = 9
    systems = [sys_a] * 4 + [sys_b] * 5
    y = rng.normal(size=(nT, 2))
    y[1, 0] = np.nan
    y[3, :] = np.nan
    y[8, 1] = np.nan
    s0, P0 = stationary_init(sys_a)

    res = kalman_smoother(y, systems, s0, P0)
    states, state_cov, shocks, loglik = _exact(y, systems, s0, P0)

    np.testing.assert_allclose(res.smoothed, states, atol=1e-9)
    np.testing.assert_allclose(res.smoothed_cov, state_cov, atol=1e-9)
    np.testing.assert_allclose(res.smoothed_shocks, shocks, atol=1e-9)
    assert abs(res.loglik - loglik) < 1e-9


def test_loglik_start_drops_presample_terms_only():
    rng = np.random.default_rng(3)
    sys = _random_system(rng)
    y = rng.normal(size=(6, 2))
    s0, P0 = stationary_init(sys)
    full = kalman_smoother(y, [sys] * 6, s0, P0)
    part = kalman_smoother(y, [sys] * 6, s0, P0, loglik_start=2)
    assert abs(part.loglik - full.loglik_by_period[2:].sum()) < 1e-12
    np.testing.assert_allclose(part.smoothed, full.smoothed)
