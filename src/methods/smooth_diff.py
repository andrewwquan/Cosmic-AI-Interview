"""Approach A (baseline): estimate x', x'' from the data, then read u off the ODE.

Rearranging x'' = -omega^2 x - beta x' + u gives

    u(t) = x''(t) + beta x'(t) + omega^2 x(t),

so if we could differentiate the data twice we would have the force directly.
The catch is that differentiation amplifies noise, and twice-differentiating
amplifies it a lot. Both variants below exist to show that trade-off; the
planned forward-model approaches instead predict positions from a trial force.
"""

import numpy as np
from scipy.interpolate import make_smoothing_spline
from scipy.optimize import minimize_scalar

DEFAULT_LAM_GRID = np.logspace(-10, 2, 61)


def reconstruct(t_obs, y_obs, omega, beta, t_eval, sigma=None, variant="spline", lam=None, lam_grid=None):
    """Recover u(t) = x'' + beta x' + omega^2 x by differentiating the data.

    t_obs:    observation times, increasing (uniformly spaced for "finite_difference").
    y_obs:    noisy positions y_i = x(t_i) + eps_i.
    omega:    natural angular frequency (known).
    beta:     damping coefficient (known).
    t_eval:   times at which to return the force, inside [t_obs[0], t_obs[-1]].
    sigma:    optional position-noise standard deviation for the finite-difference
              diagnostics. Neither force estimate requires it.
    variant:  "spline" (default) or "finite_difference".
    lam:      spline smoothing parameter; None means choose it by GCV.
    lam_grid: lambda values for the GCV search (default 1e-10 .. 1e2).

    Returns (u_mean, None, info): neither variant has an uncertainty estimate.
    """
    t_obs = np.asarray(t_obs, dtype=float)
    y_obs = np.asarray(y_obs, dtype=float)
    t_eval = np.asarray(t_eval, dtype=float)
    if t_obs.ndim != 1 or t_obs.size < 3 or y_obs.shape != t_obs.shape:
        raise ValueError("provide at least three paired position and time samples")
    if not np.all(np.isfinite(t_obs)) or not np.all(np.diff(t_obs) > 0) or not np.all(np.isfinite(y_obs)):
        raise ValueError("observations must be finite and observation times strictly increasing")
    if not np.all(np.isfinite(t_eval) & (t_eval >= t_obs[0]) & (t_eval <= t_obs[-1])):
        raise ValueError("t_eval must lie within the observation interval")
    if variant == "finite_difference":
        return _finite_difference(t_obs, y_obs, omega, beta, t_eval, sigma)
    if variant == "spline":
        return _spline(t_obs, y_obs, omega, beta, t_eval, lam, lam_grid)
    raise ValueError(f"unknown variant {variant!r}; use 'spline' or 'finite_difference'")


def _finite_difference(t_obs, y_obs, omega, beta, t_eval, sigma):
    """Central differences on the raw data, interior points i = 1 .. n-2:

        v_i = (y_{i+1} - y_{i-1}) / (2h)
        a_i = (y_{i+1} - 2 y_i + y_{i-1}) / h^2
        u_i = a_i + beta v_i + omega^2 y_i

    Noise amplification. Write y_i = x_i + eps_i with eps_i ~ N(0, sigma^2)
    independent. The noise part of a_i is (eps_{i+1} - 2 eps_i + eps_{i-1}) / h^2.
    Variances of independent terms add, and the coefficients are 1, -2, 1, so

        Var = (1 + 4 + 1) sigma^2 / h^4 = 6 sigma^2 / h^4,   std(a_i) = sqrt(6) sigma / h^2.

    At the demo setting (sigma = 0.01, h = 0.05) that is about 9.8, half the
    peak of the Gaussian pulse. Halving h makes it four times worse.
    The exact noise std of u_i (a, v and y share the same eps, so their noises
    are correlated) follows from collecting the coefficient of each eps:

        u_i noise = (1/h^2 + beta/(2h)) eps_{i+1} + (omega^2 - 2/h^2) eps_i
                    + (1/h^2 - beta/(2h)) eps_{i-1},

    whose std is sigma times the root-sum-square of those three coefficients.
    Without a supplied sigma, third differences cancel a locally quadratic
    trajectory. Their noise variance is (1 + 9 + 9 + 1) sigma^2. Dividing
    their RMS by sqrt(20) estimates sigma when the signal varies slowly over
    four samples. Faster signal variation can inflate this estimate.

    There is also a bias that does not depend on noise: a_i = x'' + (h^2/12) x'''' + ...
    For an oscillation at omega, x'''' ~ omega^4 x, so the bias is about
    h^2 omega^4 / 12 times |x| (about 0.3 |x| at h = 0.05). Noise grows as h
    shrinks and bias grows as h grows: no step size makes both small.

    The first and last samples have no neighbour on one side, so u exists only
    at interior points; np.interp holds the end values constant beyond them.
    """
    h = t_obs[1] - t_obs[0]
    if not np.allclose(np.diff(t_obs), h):
        raise ValueError("finite_difference needs uniformly spaced t_obs")

    v = (y_obs[2:] - y_obs[:-2]) / (2.0 * h)
    a = (y_obs[2:] - 2.0 * y_obs[1:-1] + y_obs[:-2]) / h**2
    u_interior = a + beta * v + omega**2 * y_obs[1:-1]
    u_mean = np.interp(t_eval, t_obs[1:-1], u_interior)

    info = {"variant": "finite_difference", "h": h}
    if sigma is None and y_obs.size >= 4:
        sigma = np.sqrt(np.mean(np.diff(y_obs, n=3)**2) / 20)
        info["sigma_hat"] = sigma
    if sigma is not None:
        info["accel_noise_std"] = np.sqrt(6.0) * sigma / h**2
        coeffs = np.array([1 / h**2 + beta / (2 * h), omega**2 - 2 / h**2, 1 / h**2 - beta / (2 * h)])
        info["u_noise_std"] = sigma * np.sqrt(np.sum(coeffs**2))
    return u_mean, None, info


def spline_gcv(t_obs, y_obs, lam):
    """GCV score of the smoothing spline at one lambda.

    make_smoothing_spline minimizes  sum_i (y_i - f(t_i))^2 + lam * integral f''(t)^2 dt.
    The fitted values are linear in the data, f(t_obs) = S y, where S (n x n)
    is the smoother matrix. Generalized cross-validation scores a lambda by

        GCV(lam) = n ||y - S y||^2 / (n - tr(S))^2.

    The numerator rewards fitting the data; the denominator punishes using
    many effective parameters (tr S runs from n, interpolation, down to 2, a
    straight line). Because the fit is linear, fitting the n x n identity
    matrix in one call returns S column by column.

    t_obs: observation times.
    y_obs: noisy positions.
    lam:   smoothing parameter (> 0).

    Returns (gcv, tr_S, rss) with rss = ||y - S y||^2.
    """
    n = t_obs.size
    S = make_smoothing_spline(t_obs, np.eye(n), lam=lam)(t_obs)
    rss = np.sum((y_obs - S @ y_obs) ** 2)
    tr_S = np.trace(S)
    if lam == 0 or n - tr_S <= np.finfo(float).eps * n:
        # An interpolating fit has no residual degrees of freedom for GCV.
        return np.nan, tr_S, rss
    return n * rss / (n - tr_S) ** 2, tr_S, rss


def choose_lam_gcv(t_obs, y_obs, lam_grid=None):
    """Pick lambda by minimizing GCV: grid search, then a 1-D refinement.

    The grid gives the whole GCV curve (stored so it can be plotted). The
    refinement searches log10(lam) between the grid neighbours of the best
    grid point, so the chosen value does not depend on the grid spacing.

    We do not use make_smoothing_spline's own lam=None choice: it minimizes
    the same GCV formula but over lam on a linear scale (0, n) with an absolute
    tolerance of about 1e-5, so it cannot resolve the small lambdas that low
    noise calls for. Searching log10(lam) has no such floor.

    At low noise GCV can keep decreasing as lam -> 0 and level off: it is
    asking for an interpolating spline. The minimum then sits at the bottom
    of the grid, where tr(S) is already ~n, so a smaller grid floor would
    give essentially the same fit.

    t_obs:    observation times.
    y_obs:    noisy positions.
    lam_grid: increasing lambda values; default DEFAULT_LAM_GRID (1e-10 .. 1e2).

    Returns (lam_best, curve) where curve has arrays "lam", "gcv", "tr_S".
    """
    lam_grid = DEFAULT_LAM_GRID if lam_grid is None else np.asarray(lam_grid, dtype=float)
    if (lam_grid.ndim != 1 or lam_grid.size < 2 or not np.all(np.isfinite(lam_grid))
            or np.any(lam_grid <= 0) or np.any(np.diff(lam_grid) <= 0)):
        raise ValueError("lam_grid needs at least two increasing positive finite values")
    scores = np.array([spline_gcv(t_obs, y_obs, lam) for lam in lam_grid])
    if not np.any(np.isfinite(scores[:, 0])):
        raise ValueError("GCV is undefined on this grid; include larger smoothing parameters")
    k = int(np.nanargmin(scores[:, 0]))

    lo = np.log10(lam_grid[max(k - 1, 0)])
    hi = np.log10(lam_grid[min(k + 1, lam_grid.size - 1)])
    res = minimize_scalar(lambda q: spline_gcv(t_obs, y_obs, 10.0**q)[0], bounds=(lo, hi), method="bounded")
    lam_best = 10.0**res.x if res.fun <= scores[k, 0] else lam_grid[k]

    curve = {"lam": lam_grid, "gcv": scores[:, 0], "tr_S": scores[:, 1]}
    return lam_best, curve


def _spline(t_obs, y_obs, omega, beta, t_eval, lam, lam_grid):
    """Smoothing spline, differentiated analytically:

        x_hat = make_smoothing_spline(t_obs, y_obs, lam)
        u = x_hat'' + beta x_hat' + omega^2 x_hat

    A cubic smoothing spline has a continuous second derivative, so x_hat'' is
    well defined (piecewise linear). The penalty lam * integral x''^2 says "x
    is smooth", which is a statement about the position, not the force; the
    force inherits whatever noise the second derivative lets through.

    If lam is None it is chosen by GCV (choose_lam_gcv) and the GCV curve is
    stored in info. GCV picks the lambda that best predicts positions, which
    is not necessarily the lambda that best recovers the force.
    """
    curve = None
    if lam is None:
        lam, curve = choose_lam_gcv(t_obs, y_obs, lam_grid)

    x_hat = make_smoothing_spline(t_obs, y_obs, lam=lam)
    dx_hat = x_hat.derivative(1)
    ddx_hat = x_hat.derivative(2)
    u_mean = ddx_hat(t_eval) + beta * dx_hat(t_eval) + omega**2 * x_hat(t_eval)

    gcv, tr_S, rss = spline_gcv(t_obs, y_obs, lam)
    t0 = t_obs[0]
    info = {
        "variant": "spline",
        "lam": lam,
        "lam_source": "gcv" if curve is not None else "user",
        "gcv_curve": curve,
        # True when GCV asked for (near-)interpolation rather than smoothing.
        "gcv_at_grid_floor": curve is not None and lam <= curve["lam"][1],
        "effective_dof": tr_S,
        # Residual variance with the effective number of parameters removed.
        "sigma_hat": np.sqrt(rss / (t_obs.size - tr_S)) if np.isfinite(gcv) else None,
        "x0_hat": float(x_hat(t0)),
        "v0_hat": float(dx_hat(t0)),
    }
    return u_mean, None, info
