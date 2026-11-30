"""Core correctness checks. Run from the repo root with `pytest`."""

import sys
from pathlib import Path

import numpy as np
import pytest

# Same convention as the notebooks: make the repo root importable so `src` resolves.
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data import make_observations
from src.forces import FORCES, gaussian_pulse
from src.oscillator import (
    analytic_damped,
    analytic_undamped,
    greens_function,
    homogeneous_basis,
    simulate,
)

OMEGA = 2.0 * np.pi
BETA = 0.5


# ---------------------------------------------------------------------------
# Test 1: simulate with u = 0 reproduces the closed-form solutions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("t0", [0.0, 2.5])
def test_simulate_unforced_matches_analytic_undamped(t0):
    """u = 0, beta = 0: simulate must agree with analytic_undamped to 1e-6."""
    t = np.linspace(t0, t0 + 10.0, 1001)
    x_num = simulate(None, 1.0, 1.0, OMEGA, 0.0, t, t0=t0)
    x_exact = analytic_undamped(t, 1.0, 1.0, OMEGA, t0=t0)
    assert np.max(np.abs(x_num - x_exact)) < 1e-6


@pytest.mark.parametrize("t0", [0.0, 2.5])
def test_simulate_unforced_matches_analytic_damped(t0):
    """u = 0, beta = 0.5: simulate must agree with analytic_damped to 1e-6."""
    t = np.linspace(t0, t0 + 10.0, 1001)
    x_num = simulate(None, 1.0, 1.0, OMEGA, 0.5, t, t0=t0)
    x_exact = analytic_damped(t, 1.0, 1.0, OMEGA, 0.5, t0=t0)
    assert np.max(np.abs(x_num - x_exact)) < 1e-6


def test_simulate_zero_force_callable_same_as_none():
    """Passing an explicit vectorized u(t) = 0 must give the same trajectory as None."""
    t = np.linspace(0.0, 10.0, 501)
    x_none = simulate(None, 1.0, 0.0, OMEGA, 0.5, t)
    x_zero = simulate(lambda s: np.zeros_like(s), 1.0, 0.0, OMEGA, 0.5, t)
    assert np.max(np.abs(x_none - x_zero)) < 1e-12


def test_analytic_rejects_non_underdamped():
    """beta/2 >= omega is outside the underdamped formula and must raise."""
    with pytest.raises(ValueError):
        analytic_damped(0.0, 1.0, 0.0, 1.0, 2.0)


def test_homogeneous_basis_initial_conditions_and_reconstruction():
    """h1 starts at (position 1, speed 0), h2 at (position 0, speed 1), and
    x0*h1 + v0*h2 rebuilds the closed form. A nonzero t0 checks the time shift."""
    t0, eps = 2.5, 1e-6

    h1_0, h2_0 = homogeneous_basis(t0, t0, OMEGA, BETA)
    h1_p, h2_p = homogeneous_basis(t0 + eps, t0, OMEGA, BETA)
    h1_m, h2_m = homogeneous_basis(t0 - eps, t0, OMEGA, BETA)
    # Central differences for the starting speed; their error here is ~1e-10.
    assert abs(h1_0 - 1.0) < 1e-12
    assert abs((h1_p - h1_m) / (2 * eps)) < 1e-6
    assert abs(h2_0) < 1e-12
    assert abs((h2_p - h2_m) / (2 * eps) - 1.0) < 1e-6

    t = np.linspace(t0, t0 + 10.0, 1001)
    h1, h2 = homogeneous_basis(t, t0, OMEGA, BETA)
    x_exact = analytic_damped(t, 1.3, -0.7, OMEGA, BETA, t0=t0)
    assert np.max(np.abs(1.3 * h1 - 0.7 * h2 - x_exact)) < 1e-12


# ---------------------------------------------------------------------------
# Test 2: with zero initial conditions, simulate equals the Green's function
# convolution x(t) = integral_0^t G(t - s) u(s) ds
# ---------------------------------------------------------------------------

def test_simulate_matches_greens_convolution():
    """Trapezoid convolution on a fine grid (ds = 1e-4) must match simulate.

    The trapezoid error scales as ds^2; at ds = 1e-4 it is about 2e-8 for this
    pulse, so 1e-6 leaves a wide margin while still catching a wrong G
    (e.g. omega instead of omega_d, or a missing damping factor).
    """
    t_check = np.linspace(0.0, 10.0, 101)
    x_sim = simulate(gaussian_pulse, 0.0, 0.0, OMEGA, BETA, t_check)

    ds = 1e-4
    s = np.arange(0.0, 10.0 + 0.5 * ds, ds)
    u = gaussian_pulse(s)
    # Integrating over the whole window is fine: G(t - s) = 0 for s > t (causality).
    x_conv = np.array([np.trapezoid(greens_function(t - s, OMEGA, BETA) * u, s) for t in t_check])

    assert np.max(np.abs(x_sim - x_conv)) < 1e-6


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

def test_make_observations_reproducible_and_noise_level():
    """Same seed gives identical data; residuals y - x_true have std close to sigma."""
    d1 = make_observations(FORCES["gaussian_pulse"], dt=0.01, sigma=0.01, seed=3)
    d2 = make_observations(FORCES["gaussian_pulse"], dt=0.01, sigma=0.01, seed=3)
    assert np.array_equal(d1["y_obs"], d2["y_obs"])
    assert d1["t_obs"][0] == 0.0 and np.isclose(d1["t_obs"][-1], 10.0) and d1["t_obs"].size == 1001

    resid = d1["y_obs"] - d1["x_true_obs"]
    # With n = 1001 the sample std is within a few percent of sigma; 10% is safe.
    assert abs(np.std(resid) / 0.01 - 1.0) < 0.1
