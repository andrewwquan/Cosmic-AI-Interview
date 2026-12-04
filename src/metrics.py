"""Scores for comparing a reconstructed force with the ground truth."""

import numpy as np


def rmse(u_est, u_true, mask=None):
    """Root-mean-square error  sqrt( mean_i (u_est_i - u_true_i)^2 ).

    u_est:  estimated force at a set of times.
    u_true: true force at the same times.
    mask:   optional boolean array; only points where mask is True are scored.
    """
    err = np.asarray(u_est, dtype=float) - np.asarray(u_true, dtype=float)
    if mask is not None:
        err = err[mask]
    return float(np.sqrt(np.mean(err**2)))


def interior_mask(t, frac=0.05):
    """True for times not in the first or last `frac` of the window [t[0], t[-1]].

    Edges are where every method is weakest: finite differences and splines
    lose neighbours on one side, and a force right after t0 is confounded with
    the initial velocity. Scoring the interior separately keeps those edge
    effects from hiding (or dominating) how well a method does elsewhere.

    t:    times, increasing.
    frac: fraction of the window to drop at each end (default 0.05).
    """
    t = np.asarray(t, dtype=float)
    margin = frac * (t[-1] - t[0])
    return (t >= t[0] + margin) & (t <= t[-1] - margin)


def coverage(u_true, u_mean, u_std, z=2.0):
    """Fraction of points where u_true lies inside u_mean +/- z * u_std.

    If the error bars are honest (errors Gaussian with the stated std), z = 2
    should give about 0.95. Much lower means overconfident error bars; much
    higher means overly cautious ones.

    u_true: true force.
    u_mean: estimated force.
    u_std:  estimated standard deviation of the force.
    z:      half-width of the band in standard deviations (default 2).
    """
    u_true = np.asarray(u_true, dtype=float)
    inside = np.abs(u_true - np.asarray(u_mean, dtype=float)) <= z * np.asarray(u_std, dtype=float)
    return float(np.mean(inside))
