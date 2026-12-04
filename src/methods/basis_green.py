"""Infer a smooth force by fitting its oscillator response to position data."""

from functools import lru_cache
from operator import index

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve

from src.oscillator import homogeneous_basis, simulate


def build_design(t_obs, omega, beta, n_basis=40):
    """Return the position design and spline knots for an observation grid.

    t_obs is a finite, strictly increasing vector of observation times.
    omega and beta define the underdamped oscillator. n_basis is the number
    of cubic force splines, at least four. The first two design columns
    correspond to position and velocity at t_obs[0]. Remaining columns give
    the position response to each spline with zero initial conditions.
    """
    t_obs = np.asarray(t_obs, dtype=float)
    if (t_obs.ndim != 1 or t_obs.size < 2 or not np.all(np.isfinite(t_obs))
            or np.any(np.diff(t_obs) <= 0)):
        raise ValueError("t_obs must be a finite, strictly increasing vector")
    n_basis = index(n_basis)
    if n_basis < 4:
        raise ValueError("n_basis must be at least four")
    if not np.isfinite(omega) or not np.isfinite(beta):
        raise ValueError("omega and beta must be finite")
    design, knots = _cached_design(tuple(t_obs), float(omega), float(beta), n_basis)
    return design.copy(), knots.copy()


@lru_cache(maxsize=8)
def _cached_design(times, omega, beta, n_basis):
    """Build and cache the response for a time tuple and oscillator/basis settings."""
    t_obs = np.asarray(times)
    t0, end = t_obs[[0, -1]]
    breaks = np.linspace(t0, end, n_basis - 2)
    knots = np.r_[np.repeat(t0, 3), breaks, np.repeat(end, 3)]
    basis = BSpline(knots, np.eye(n_basis), 3, extrapolate=False)
    # Visiting each knot span matters even when no observation falls inside it.
    max_step = min(np.median(np.diff(t_obs)), np.min(np.diff(breaks)) / 4)
    columns = list(homogeneous_basis(t_obs, t0, omega, beta))
    for weights in basis.c.T:
        force = BSpline(knots, weights, 3, extrapolate=False)
        # This is the causal convolution of G(t - s) with the basis force.
        # Integrating these responses avoids differentiating measured positions.
        columns.append(simulate(force, 0.0, 0.0, omega, beta, t_obs,
                                t0=t0, max_step=max_step))
    return np.column_stack(columns), knots


def reconstruct(t_obs, y_obs, omega, beta, t_eval, sigma=None, *,
                n_basis=40, lam=None, lam_grid=None):
    """Fit a cubic force and free initial state by penalized position residuals.

    t_obs and y_obs are paired samples of time and position. omega and beta
    define the oscillator. t_eval contains times inside the observed window.
    sigma is the position-noise standard deviation. When omitted it is
    estimated from the fit. n_basis controls the cubic force basis size.
    Supply a positive lam to fix the regularization, or choose it by position
    GCV over lam_grid (a positive, increasing vector).

    Return the force mean, its conditional pointwise standard deviation, and
    diagnostics. The penalty is the squared second difference of successive
    force coefficients. The conditional covariance uses the Bayesian reading
    of that penalty at the selected smoothing parameter.
    """
    t_obs = np.asarray(t_obs, dtype=float)
    y_obs = np.asarray(y_obs, dtype=float)
    t_eval = np.asarray(t_eval, dtype=float)
    if (t_obs.ndim != 1 or t_obs.size < 5 or t_obs.shape != y_obs.shape
            or not np.all(np.isfinite(y_obs))):
        raise ValueError("at least five paired finite time and position samples are required")
    if (t_eval.ndim != 1 or not np.all(np.isfinite(t_eval))
            or np.any((t_eval < t_obs[0]) | (t_eval > t_obs[-1]))):
        raise ValueError("t_eval must be a finite vector inside the observation window")
    if sigma is not None and (not np.isfinite(sigma) or sigma < 0):
        raise ValueError("sigma must be finite and nonnegative")
    grid = np.atleast_1d(np.asarray(
        lam if lam is not None else (np.logspace(-8, 4, 97) if lam_grid is None else lam_grid),
        dtype=float,
    ))
    if (grid.ndim != 1 or not grid.size or not np.all(np.isfinite(grid))
            or np.any(grid <= 0) or np.any(np.diff(grid) <= 0)):
        raise ValueError("regularization strengths must be positive, finite, and increasing")
    design, knots = build_design(t_obs, omega, beta, n_basis)
    penalty = np.pad(np.diff(np.eye(n_basis), n=2, axis=0), ((0, 0), (2, 0)))
    gram = design.T @ design
    penalty_gram = penalty.T @ penalty
    rhs = design.T @ y_obs
    # Constant and linear coefficient sequences share the penalty's null space
    # with the two initial-state columns. The data must identify all four.
    unpenalized = np.column_stack((
        design[:, :2],
        design[:, 2:].sum(axis=1),
        design[:, 2:] @ np.linspace(-1, 1, n_basis),
    ))
    if np.linalg.matrix_rank(unpenalized) < 4:
        raise ValueError("the observation grid cannot identify the unpenalized modes")

    scores = np.full(grid.shape, np.inf)
    best = None
    n = t_obs.size
    for i, strength in enumerate(grid):
        system = gram + strength * penalty_gram
        jitter = 0.0
        try:
            factor = cho_factor(system, lower=True)
        except np.linalg.LinAlgError:
            jitter = 1e-10
            factor = cho_factor(system + jitter * np.eye(system.shape[0]), lower=True)
        theta = cho_solve(factor, rhs)
        fitted = design @ theta
        residual = y_obs - fitted
        rss = residual @ residual
        dof = np.trace(cho_solve(factor, gram))
        if n - dof <= np.sqrt(np.finfo(float).eps) * n:
            continue
        scores[i] = n * rss / (n - dof)**2
        if np.isfinite(scores[i]) and (best is None or scores[i] < scores[best[0]]):
            best = i, factor, theta, fitted, rss, dof, jitter
    if best is None:
        raise ValueError("no smoothing candidate has usable residual degrees of freedom")

    i, factor, theta, fitted, rss, dof, jitter = best
    sigma_hat = np.sqrt(rss / (n - dof))
    noise = sigma_hat if sigma is None else sigma
    phi = BSpline(knots, np.eye(n_basis), 3, extrapolate=False)(t_eval)
    force_design = np.pad(phi, ((0, 0), (2, 0)))
    solved = cho_solve(factor, force_design.T).T
    variance_factor = np.einsum("ij,ij->i", force_design, solved)
    info = {
        "lam": grid[i],
        "lam_grid": grid.copy(),
        "gcv": scores,
        "gcv_boundary": lam is None and i in (0, grid.size - 1),
        "dof": dof,
        "rss": rss,
        "fitted_positions": fitted,
        "x0_hat": theta[0],
        "v0_hat": theta[1],
        "coefficients": theta[2:],
        "singular_values": np.linalg.svd(design, compute_uv=False),
        "sigma_hat": sigma_hat,
        "sigma": noise,
        "jitter": jitter,
    }
    return force_design @ theta, noise * np.sqrt(np.maximum(variance_factor, 0)), info
