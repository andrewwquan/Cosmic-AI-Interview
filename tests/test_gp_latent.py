"""Independent forward and inverse checks for the latent-force notebook."""

import numpy as np
import pytest

from src.data import make_observations
from src.forces import gaussian_pulse
from src.methods import basis_green, gp_latent
from src.metrics import interior_mask, rmse
from src.oscillator import simulate


def test_causal_quadrature_matches_independent_solver():
    """A shifted, irregular time grid tests causality and both endpoint weights."""
    times = np.array([3.3, 3.31, 3.7, 4.02, 4.9, 5.18, 5.7, 6.4])
    grid, state, response = gp_latent.forward_map(times, 2*np.pi, 0.5)
    assert np.all(response[times[:, None] <= grid] == 0)
    prediction = state @ [0.3, -0.7] + response @ gaussian_pulse(grid)
    truth = simulate(gaussian_pulse, 0.3, -0.7, 2*np.pi, 0.5, times)
    np.testing.assert_allclose(prediction, truth, atol=2e-4, rtol=0)


@pytest.mark.parametrize("method", [basis_green, gp_latent])
def test_forward_methods_recover_smooth_force(method):
    """Fit a low-noise pulse on a shifted window and validate the shared interface."""
    data = make_observations(gaussian_pulse, t_start=4, t_end=6, dt=0.02, sigma=1e-4)
    t = data["t_dense"]
    mean, sd, info = method.reconstruct(data["t_obs"], data["y_obs"], 2*np.pi, 0.5,
                                        t, sigma=1e-4)
    assert mean.shape == sd.shape == t.shape
    assert np.all(np.isfinite(sd) & (sd >= 0))
    assert rmse(mean, data["u_true_dense"], interior_mask(t)) < 0.5
    assert rmse(info["fitted_positions"], data["y_obs"]) < 3e-4


def test_fit_noise_from_positions():
    """Fit noise jointly with GP scales and check the result against injected noise."""
    data = make_observations(gaussian_pulse)
    _, _, info = gp_latent.reconstruct(data["t_obs"], data["y_obs"], 2*np.pi, 0.5,
                                        data["t_obs"])
    assert 0.007 < info["sigma"] < 0.013
    assert 6 * info["grid_spacing"] <= info["ell"]


def test_posterior_matches_joint_gaussian_conditioning():
    """Compare the returned mean and variance to direct conditioning on a small grid."""
    times = np.array([2.3, 2.36, 2.46, 2.7, 2.9, 3.05, 3.2])
    grid, state, response = gp_latent.forward_map(times, 2*np.pi, 0.5, m=40)
    y = simulate(lambda t: 3.0, 0.5, -0.7, 2*np.pi, 0.5, times)
    mean, sd, info = gp_latent.reconstruct(times, y, 2*np.pi, 0.5, grid,
                                            sigma=0.01, m=40)
    kernel = info["sigma_f"]**2 * np.exp(-0.5*((grid[:, None]-grid)/info["ell"])**2)
    cross = kernel @ response.T
    cov_y = (response @ cross + 100*state @ state.T
             + (0.01**2 + info["jitter"])*np.eye(len(y)))
    np.testing.assert_allclose(mean, cross @ np.linalg.solve(cov_y, y), atol=1e-8)
    expected = kernel - cross @ np.linalg.solve(cov_y, cross.T)
    np.testing.assert_allclose(sd**2, np.diag(expected), atol=1e-8)


def test_noiseless_pulse_with_rank_deficient_prior():
    """Exactly observed positions still admit a finite regularized GP posterior."""
    data = make_observations(gaussian_pulse, sigma=0)
    mean, sd, info = gp_latent.reconstruct(data["t_obs"], data["y_obs"], 2*np.pi, 0.5,
                                            data["t_dense"], sigma=0)
    assert np.isfinite(mean).all() and np.isfinite(sd).all()
    assert rmse(info["fitted_positions"], data["y_obs"]) < 1e-4
