"""Forward model for the damped, driven oscillator

    x''(t) = -omega^2 x(t) - beta x'(t) + u(t).

Contents:
- rhs, rk4_step, euler_step, integrate, leapfrog_integrate: the fixed-step
  integrators from Task 1 (moved here unchanged from analysis.ipynb).
- analytic_damped, analytic_undamped: closed-form unforced solutions.
- simulate: tight-tolerance adaptive integration used to generate data and
  build forward maps in Tasks 2 and 3.
- greens_function, homogeneous_basis: the pieces of the solution formula
  x(t) = x0 h1(t) + v0 h2(t) + integral_{t0}^{t} G(t - s) u(s) ds.
"""

import numpy as np
from scipy.integrate import solve_ivp


def _damped_frequency(omega, beta):
    """Return omega_d = sqrt(omega^2 - (beta/2)^2) for an underdamped oscillator.

    omega: natural angular frequency (rad / time).
    beta:  damping coefficient (1 / time).

    Raises ValueError unless beta/2 < omega, because every closed form in this
    module is written with sin and cos of omega_d, which only exist in the
    underdamped regime.
    """
    gamma = 0.5 * beta
    if gamma >= omega:
        raise ValueError("underdamped formula; need beta/2 < omega")
    return np.sqrt(omega**2 - gamma**2)


# ---------------------------------------------------------------------------
# Fixed-step integrators (Task 1)
# ---------------------------------------------------------------------------

def rhs(t, y, omega, beta, u=None, *, position_force=None):
    """First-order form of x'' = -omega**2 x - beta x' + u(t) + f(x).

    With state y = (x, v) and v = x', the system is
        y' = ( v,  -omega^2 x - beta v + u(t) + f(x) ).

    t:     time (scalar).
    y:     state (x, v).
    omega: natural angular frequency.
    beta:  damping coefficient.
    u:     optional time-dependent acceleration u(t).
    position_force: optional additional acceleration f(x) at the current position.
    """
    x, v = y
    forcing = 0.0 if u is None else u(t)
    if position_force is not None:
        forcing = forcing + position_force(x)
    return np.array([v, -(omega**2) * x - beta * v + forcing], dtype=float)


def rk4_step(f, t, y, h):
    """Advance y one step with classical fourth-order Runge-Kutta.

        k1 = f(t, y)
        k2 = f(t + h/2, y + h/2 k1)
        k3 = f(t + h/2, y + h/2 k2)
        k4 = f(t + h, y + h k3)
        y_next = y + h/6 (k1 + 2 k2 + 2 k3 + k4)

    Local error O(h^5), global error O(h^4) on a fixed interval.

    f: right-hand side f(t, y).
    t: current time.
    y: current state.
    h: step size.
    """
    y = np.asarray(y, dtype=float)
    k1 = np.asarray(f(t, y), dtype=float)
    k2 = np.asarray(f(t + 0.5 * h, y + 0.5 * h * k1), dtype=float)
    k3 = np.asarray(f(t + 0.5 * h, y + 0.5 * h * k2), dtype=float)
    k4 = np.asarray(f(t + h, y + h * k3), dtype=float)
    return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def euler_step(f, t, y, h):
    """Advance y one step with forward Euler: y_next = y + h f(t, y).

    First order. Weakly unstable on the undamped oscillator for every h > 0,
    which is why Task 1 uses it only as a comparison.

    f: right-hand side f(t, y).
    t: current time.
    y: current state.
    h: step size.
    """
    y = np.asarray(y, dtype=float)
    return y + h * np.asarray(f(t, y), dtype=float)


def integrate(f, y0, t0, t1, h, step=None):
    """Integrate f from t0 to t1 with a uniform step. Default stepper is RK4.

    Uses N = round((t1 - t0) / h) steps on the nodes t0 + h * {0, 1, ..., N}.

    f:    right-hand side f(t, y).
    y0:   initial state at t0.
    t0:   start time.
    t1:   end time.
    h:    step size.
    step: one-step map step(f, t, y, h); defaults to rk4_step.

    Returns (times, states) with states[n] the state at times[n].
    """
    if step is None:
        step = rk4_step
    y0 = np.asarray(y0, dtype=float)
    n_steps = int(round((t1 - t0) / h))
    times = t0 + h * np.arange(n_steps + 1)
    states = np.empty((n_steps + 1, len(y0)))
    states[0] = y0
    y = y0.copy()
    for n in range(n_steps):
        y = step(f, times[n], y, h)
        states[n + 1] = y
    return times, states


def leapfrog_integrate(y0, t0, t1, h, omega):
    """Velocity Verlet for x'' = -omega**2 x. Undamped and unforced only.

        v_half = v_n + h/2 a(x_n)
        x_next = x_n + h v_half
        v_next = v_half + h/2 a(x_next),    with a(x) = -omega^2 x.

    Second order and symplectic: energy error stays bounded instead of drifting.

    y0:    initial state (x0, v0) at t0.
    t0:    start time.
    t1:    end time.
    h:     step size.
    omega: natural angular frequency.

    Returns (times, states) like `integrate`.
    """
    y0 = np.asarray(y0, dtype=float)
    n_steps = int(round((t1 - t0) / h))
    times = t0 + h * np.arange(n_steps + 1)
    states = np.empty((n_steps + 1, 2))
    x = float(y0[0])
    v = float(y0[1])
    states[0] = (x, v)

    def accel(position):
        return -(omega**2) * position

    for n in range(n_steps):
        v_half = v + 0.5 * h * accel(x)
        x = x + h * v_half
        v = v_half + 0.5 * h * accel(x)
        states[n + 1, 0] = x
        states[n + 1, 1] = v
    return times, states


# ---------------------------------------------------------------------------
# Closed-form unforced solutions
# ---------------------------------------------------------------------------

def analytic_damped(t, x0, v0, omega, beta, t0=0.0):
    """Closed-form solution of x'' + beta x' + omega^2 x = 0 (underdamped).

    With gamma = beta/2, omega_d = sqrt(omega^2 - gamma^2) and tau = t - t0,
        x(t) = exp(-gamma tau) (A cos(omega_d tau) + B sin(omega_d tau)),
        A = x0,   B = (v0 + gamma x0) / omega_d,
    which satisfies x(t0) = x0 and x'(t0) = v0.

    t:     times at which to evaluate x (scalar or array).
    x0:    position at t0.
    v0:    velocity at t0.
    omega: natural angular frequency.
    beta:  damping coefficient; must satisfy beta/2 < omega.
    t0:    time at which the initial conditions are given.
    """
    t = np.asarray(t, dtype=float)
    gamma = 0.5 * beta
    omega_d = _damped_frequency(omega, beta)
    tau = t - t0
    A = x0
    B = (v0 + gamma * x0) / omega_d
    return np.exp(-gamma * tau) * (A * np.cos(omega_d * tau) + B * np.sin(omega_d * tau))


def analytic_undamped(t, x0, v0, omega, t0=0.0):
    """Closed-form solution of x'' + omega^2 x = 0:

        x(t) = x0 cos(omega tau) + (v0 / omega) sin(omega tau),   tau = t - t0.

    This is analytic_damped with beta = 0 (then omega_d = omega and
    B = v0 / omega). Delegating keeps a single formula, so the undamped and
    damped references cannot drift out of agreement.

    t:     times at which to evaluate x.
    x0:    position at t0.
    v0:    velocity at t0.
    omega: natural angular frequency (> 0).
    t0:    time at which the initial conditions are given.
    """
    return analytic_damped(t, x0, v0, omega, 0.0, t0=t0)


# ---------------------------------------------------------------------------
# Forced problem
# ---------------------------------------------------------------------------

def simulate(u_func, x0, v0, omega, beta, t_eval, t0=None, max_step=None, *, position_force=None):
    """Integrate x'' = -omega^2 x - beta x' + u(t) + f(x) and return x at t_eval.

    The ODE is solved as the first-order system y = (x, v) given by `rhs`,
    with scipy's DOP853 (8th-order adaptive Runge-Kutta) at rtol = 1e-10,
    atol = 1e-12. Task 1 showed that solve_ivp at default tolerances is off by
    about 2% of the amplitude, so the tight tolerances are required, not
    cosmetic. The hand-written fixed-step RK4 is not used here because its
    error is not far enough from the noise to generate an accurate "truth" dataset.

    u_func:   vectorized callable u(t); None means u = 0.
    position_force: optional callable f(x) evaluated at each integration stage.
    x0, v0:   position and velocity at t0.
    omega:    natural angular frequency.
    beta:     damping coefficient.
    t_eval:   increasing array of output times.
    t0:       time of the initial conditions; defaults to t_eval[0]. Must be
              <= t_eval[0].
    max_step: largest step the adaptive solver may take. Defaults to the
              smallest spacing in t_eval. Without a cap, a solver started at
              rest with zero force sees a zero error estimate, grows its step
              geometrically, and can jump straight over a localized force
              (e.g. a narrow pulse or a single B-spline) without feeling it.

    Returns x(t_eval) as an array.
    """
    t_eval = np.asarray(t_eval, dtype=float)
    if t0 is None:
        t0 = t_eval[0]
    if t0 > t_eval[0]:
        raise ValueError("t0 must be <= t_eval[0]; simulate only integrates forward")
    if max_step is None:
        max_step = np.min(np.diff(t_eval)) if t_eval.size > 1 else np.inf

    sol = solve_ivp(
        lambda t, y: rhs(t, y, omega, beta, u_func, position_force=position_force),
        (t0, t_eval[-1]),
        [x0, v0],
        method="DOP853",
        t_eval=t_eval,
        rtol=1e-10,
        atol=1e-12,
        max_step=max_step,
    )
    if not sol.success:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")
    return sol.y[0]


def greens_function(tau, omega, beta):
    """Impulse response of the oscillator (causal Green's function).

        G(tau) = exp(-beta tau / 2) sin(omega_d tau) / omega_d   for tau >= 0
        G(tau) = 0                                                for tau < 0

    G is the position response to a unit impulse u(t) = delta(t - s) applied to
    an oscillator at rest, with tau = t - s. With zero initial conditions the
    forced solution is x(t) = integral G(t - s) u(s) ds.

    tau:   time lag(s) t - s.
    omega: natural angular frequency.
    beta:  damping coefficient; must satisfy beta/2 < omega.
    """
    tau = np.asarray(tau, dtype=float)
    omega_d = _damped_frequency(omega, beta)
    # Evaluate on tau clipped at 0 so negative lags never feed exp a growing
    # argument; the causal mask then zeroes them.
    tau_pos = np.maximum(tau, 0.0)
    g = np.exp(-0.5 * beta * tau_pos) * np.sin(omega_d * tau_pos) / omega_d
    return np.where(tau >= 0.0, g, 0.0)


def homogeneous_basis(t, t0, omega, beta):
    """Free-response basis (h1, h2) with initial conditions at t0.

    With tau = t - t0 and gamma = beta/2,
        h1 = exp(-gamma tau) (cos(omega_d tau) + (gamma / omega_d) sin(omega_d tau))
        h2 = exp(-gamma tau) sin(omega_d tau) / omega_d
    so h1(t0) = 1, h1'(t0) = 0, h2(t0) = 0, h2'(t0) = 1, and the unforced
    solution is x_h(t) = x0 h1(t) + v0 h2(t). Note h2 is the Green's function.

    t:     times at which to evaluate the basis.
    t0:    reference time of the initial conditions.
    omega: natural angular frequency.
    beta:  damping coefficient; must satisfy beta/2 < omega.

    Returns (h1, h2), arrays shaped like t.
    """
    tau = np.asarray(t, dtype=float) - t0
    gamma = 0.5 * beta
    omega_d = _damped_frequency(omega, beta)
    decay = np.exp(-gamma * tau)
    h1 = decay * (np.cos(omega_d * tau) + (gamma / omega_d) * np.sin(omega_d * tau))
    h2 = decay * np.sin(omega_d * tau) / omega_d
    return h1, h2
