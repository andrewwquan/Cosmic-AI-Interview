"""Synthetic noisy snapshots of the driven oscillator."""

import numpy as np

from src.forces import zero_force
from src.oscillator import simulate


def make_observations(
    force=zero_force,
    omega=2 * np.pi,
    beta=0.5,
    x0=1.0,
    v0=0.0,
    t_start=0.0,
    t_end=10.0,
    dt=0.05,
    sigma=0.01,
    seed=0,
    n_dense=2001,
    *,
    position_force=None,
):
    """Simulate x'' = -omega^2 x - beta x' + u(t) + f(x) and observe it with noise.

    Observation model:
        t_i = t_start + i * dt,   i = 0, ..., N,   N = round((t_end - t_start) / dt)
        y_i = x(t_i) + eps_i,     eps_i ~ N(0, sigma^2) independent.

    Defaults are the demo setting: omega = 2 pi, beta = 0.5, x0 = 1, v0 = 0,
    window [0, 10], dt = 0.05, sigma = 0.01, seed = 0.

    force:   vectorized time-dependent drive u(t), zero by default.
    position_force: optional vectorized acceleration f(x), e.g. cubic_restoring.
    omega:   natural angular frequency.
    beta:    damping coefficient.
    x0, v0:  position and velocity at t_start.
    t_start: first observation time (also the time of the initial conditions).
    t_end:   last observation time.
    dt:      sampling interval (cadence).
    sigma:   noise standard deviation.
    seed:    seed for np.random.default_rng, so each (setting, seed) is reproducible.
    n_dense: number of points in the dense plotting grid on [t_start, t_end].

    Returns a dict with
        t_obs, y_obs, x_true_obs:          observation times, noisy and true positions,
        t_dense, x_true_dense, u_true_dense: dense grid with true position and
            total additional acceleration u(t) + f(x_true),
        params:                            the arguments above, for labelling and
                                           for passing omega/beta to the methods.
    """
    # Build times from integer multiples of dt rather than np.arange(t_start,
    # t_end, dt): repeated float addition can drop or duplicate the last sample.
    n_steps = int(round((t_end - t_start) / dt))
    t_obs = t_start + dt * np.arange(n_steps + 1)
    t_dense = np.linspace(t_start, t_end, n_dense)

    x_true_obs = simulate(force, x0, v0, omega, beta, t_obs, position_force=position_force)
    x_true_dense = simulate(force, x0, v0, omega, beta, t_dense, position_force=position_force)
    u_true_dense = force(t_dense)
    if position_force is not None:
        u_true_dense = u_true_dense + position_force(x_true_dense)

    rng = np.random.default_rng(seed)
    y_obs = x_true_obs + sigma * rng.standard_normal(t_obs.size)

    return {
        "t_obs": t_obs,
        "y_obs": y_obs,
        "x_true_obs": x_true_obs,
        "t_dense": t_dense,
        "x_true_dense": x_true_dense,
        "u_true_dense": u_true_dense,
        "params": {
            "omega": omega,
            "beta": beta,
            "x0": x0,
            "v0": v0,
            "t_start": t_start,
            "t_end": t_end,
            "dt": dt,
            "sigma": sigma,
            "seed": seed,
        },
    }
