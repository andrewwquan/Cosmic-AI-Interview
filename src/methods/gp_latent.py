"""Infer an unknown time-dependent acceleration from position snapshots."""

from operator import index

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

from src.oscillator import greens_function, homogeneous_basis


def forward_map(t_obs, omega, beta, m=400):
    """Return the force grid, free-motion columns H and convolution matrix M.

    t_obs contains increasing observation times. omega and beta describe the
    underdamped oscillator. m is the number of equally spaced force samples.
    H maps the initial position and velocity to positions, and M maps force
    values to positions by trapezoidal integration of the causal response.
    """
    t = np.asarray(t_obs, dtype=float)
    m = index(m)
    if (t.ndim != 1 or t.size < 2 or not np.all(np.isfinite(t))
            or np.any(np.diff(t) <= 0)):
        raise ValueError("t_obs must be a finite, strictly increasing vector")
    if m < 17:
        raise ValueError("at least 17 force samples are needed to resolve a length scale")
    if not (np.isfinite(omega) and np.isfinite(beta) and 0 <= beta < 2 * omega):
        raise ValueError("expected an underdamped oscillator with 0 <= beta < 2 omega")
    grid = np.linspace(t[0], t[-1], m)
    weights = np.full(m, grid[1] - grid[0])
    weights[[0, -1]] *= 0.5
    # Future forces have zero weight because G vanishes at negative lags.
    response = greens_function(t[:, None] - grid, omega, beta) * weights
    return grid, np.column_stack(homogeneous_basis(t, t[0], omega, beta)), response


def reconstruct(t_obs, y_obs, omega, beta, t_eval, sigma=None, *,
                m=400, seed=0, n_restarts=2):
    """Place a smooth prior on force and condition it on measured positions.

    t_obs and y_obs give time-position pairs. omega and beta define the
    known dynamics. t_eval contains in-window times for reporting the force.
    sigma is the position noise SD, estimated by evidence if omitted. m
    controls quadrature resolution. seed controls n_restarts random starts
    after one deterministic start for bounded log marginal likelihood fitting.

    A squared-exponential prior correlates forces at nearby times. The ODE
    maps these forces and independent N(0, 100) initial-state components to
    positions. Conditioning retains force histories consistent with the data.
    Return the mean and conditional pointwise SD interpolated from the grid,
    and fitted parameters, initial state and position predictions in info.
    """
    grid, state, response = forward_map(t_obs, omega, beta, m)
    y = np.asarray(y_obs, dtype=float)
    times = np.asarray(t_eval, dtype=float)
    if y.shape != (state.shape[0],) or not np.all(np.isfinite(y)):
        raise ValueError("y_obs must contain one finite position per time")
    if (times.ndim != 1 or not np.all(np.isfinite(times))
            or np.any((times < grid[0]) | (times > grid[-1]))):
        raise ValueError("t_eval must be a finite vector in the observation window")
    if sigma is not None and (not np.isfinite(sigma) or sigma < 0):
        raise ValueError("sigma must be finite and nonnegative")
    n_restarts = index(n_restarts)
    if n_restarts < 0:
        raise ValueError("n_restarts must be nonnegative")

    ds = grid[1] - grid[0]
    span = grid[-1] - grid[0]
    distances_sq = (grid[:, None] - grid)**2
    state_cov = 100 * state @ state.T
    noise_guess = max(np.std(np.diff(y)) / np.sqrt(2), 1e-6)
    force_scale = max(omega**2 * np.std(y), 1.0)
    # Six spacings per minimum length scale keeps the kernel grid-resolved.
    bounds = [(6 * ds, 2 * span), (1e-7 * force_scale, 100 * force_scale)]
    initial = [np.clip(span / 12, *bounds[0]), force_scale]
    if sigma is None:
        bounds.append((1e-8 * max(1, np.std(y)), 10 * max(1, np.std(y))))
        initial.append(np.clip(noise_guess, *bounds[-1]))
    bounds = np.log(bounds)

    def condition(params):
        """Build the force covariance and factor the data covariance at log params."""
        values = np.exp(params)
        ell, amplitude = values[:2]
        noise = values[2] if sigma is None else sigma
        kernel = amplitude**2 * np.exp(-0.5 * distances_sq / ell**2)
        cross = response @ kernel
        cov = cross @ response.T + state_cov
        cov = (cov + cov.T) * 0.5
        cov.flat[::len(y) + 1] += noise**2
        # Exact data and very smooth priors can leave almost no variance in
        # some directions. Increase the diagonal floor only if Cholesky fails.
        jitter = 64 * np.finfo(float).eps * max(1.0, np.max(np.diag(state_cov)))
        cov.flat[::len(y) + 1] += jitter
        for attempt in range(8):
            try:
                factor = cho_factor(cov, lower=True, check_finite=False)
                break
            except np.linalg.LinAlgError:
                if attempt == 7:
                    raise
                cov.flat[::len(y) + 1] += 9 * jitter
                jitter *= 10
        return kernel, cross, factor, cho_solve(factor, y, check_finite=False), jitter

    def objective(params):
        """Return negative log evidence and its derivatives in log parameters."""
        kernel, cross, factor, alpha, _ = condition(params)
        loss = (0.5 * y @ alpha + np.log(np.diag(factor[0])).sum()
                + 0.5 * y.size * np.log(2 * np.pi))
        # d(loss)/dp = 0.5 trace[(Ky^-1 - alpha alpha.T) dKy/dp].
        # Contract on the observation side without forming an inverse.
        weighted = cho_solve(factor, response, check_finite=False)
        weighted -= alpha[:, None] * (alpha @ response)
        ell = np.exp(params[0])
        length_cross = response @ (kernel * (distances_sq / ell**2))
        gradient = [0.5 * np.sum(weighted * length_cross), np.sum(weighted * cross)]
        if sigma is None:
            inverse_factor = solve_triangular(factor[0], np.eye(y.size), lower=True,
                                              check_finite=False)
            gradient.append(np.exp(2 * params[2]) * (np.sum(inverse_factor**2) - alpha @ alpha))
        return loss, np.array(gradient)

    rng = np.random.default_rng(seed)
    starts = [np.log(initial)]
    for _ in range(n_restarts):
        starts.append(np.clip(starts[0] + rng.normal(0, 1.5, len(initial)), *bounds.T))
    # With very low measurement noise, the evidence has roundoff variation
    # near its optimum. Resolve relative changes to 1e-7 on these dense grids.
    fits = [minimize(objective, start, jac=True, bounds=bounds, method="L-BFGS-B",
                     options={"ftol": 1e-7, "maxls": 50})
            for start in starts]
    usable = [fit for fit in fits if np.isfinite(fit.fun) and fit.success]
    if not usable:
        raise RuntimeError(f"GP evidence optimization failed: {[fit.message for fit in fits]}")
    best = min(usable, key=lambda fit: fit.fun)
    kernel, cross, factor, alpha, jitter = condition(best.x)
    mean = cross.T @ alpha
    projected = solve_triangular(factor[0], cross, lower=True, check_finite=False)
    # Only the diagonal of K - cross.T Ky^-1 cross is needed for pointwise SDs.
    variance = np.diag(kernel) - np.sum(projected**2, axis=0)
    initial_state = 100 * (state.T @ alpha)
    values = np.exp(best.x)
    info = {
        "ell": values[0], "sigma_f": values[1],
        "sigma": values[2] if sigma is None else sigma,
        "x0_hat": initial_state[0], "v0_hat": initial_state[1],
        "fitted_positions": state @ initial_state + response @ mean,
        "log_evidence": -best.fun, "grid_spacing": ds, "jitter": jitter,
        "ell_bounds": np.exp(bounds[0]), "converged_starts": len(usable),
    }
    return (np.interp(times, grid, mean),
            np.interp(times, grid, np.sqrt(np.maximum(variance, 0))), info)
