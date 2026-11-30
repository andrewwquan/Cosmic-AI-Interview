# Context

This repo is my solution to a research interview problem: recover an unknown force u(t) from noisy position snapshots of a 1D damped oscillator:

    x''(t) = -omega^2 x(t) - beta x'(t) + u(t)

omega and beta are known. Observations are D = {(t_i, y_i)} with y_i = x(t_i) + eps_i, eps_i ~ N(0, sigma^2) independent.

Task 1 (analytic vs numerical solutions for the undamped and damped unforced cases) is already done in `analysis.ipynb` at the repo root.

I now need to:
(1) restructure the repo,
(2) implement three force-reconstruction methods (A, B, C below),
(3) build a noise/cadence comparison study.

# Ground rules

- **Read `analysis.ipynb` first.** Tell me which functions and parameters it already has before changing anything. Reuse my existing solver and analytic solutions. Do not change Task 1's results or plots.
- **Dependencies:** Python 3.10+, numpy, scipy, matplotlib, pytest only. No scikit-learn GP, no PyTorch/JAX. Implement the GP by hand with numpy/scipy so I can explain every line.
- **Readability over cleverness:**
  - Every function gets a docstring stating the math in plain text and what each argument means.
  - Comments explain *why*, not just *what*.
  - No unnecessary classes or abstraction layers.
- **Reproducibility:**
  - Use `np.random.default_rng(seed)` everywhere.
  - Relative paths only.
  - Save all figures to `results/figures/` as PNG.
- **Work in stages** (listed at the bottom). After each stage, run its sanity check, show me the result, summarize what you did, and **stop and wait for my go-ahead**.
- **If anything is ambiguous, ask me** rather than guessing. Do not silently change parameter values I specify.

# Target structure

```
Comsic-AI-Interview/
├── README.md
├── requirements.txt          # pinned versions
├── src/
│   ├── __init__.py
│   ├── oscillator.py
│   ├── forces.py
│   ├── data.py
│   ├── methods/
│   │   ├── __init__.py
│   │   ├── smooth_diff.py    # Approach A
│   │   ├── basis_green.py    # Approach B
│   │   └── gp_latent.py      # Approach C
│   ├── metrics.py
│   └── plotting.py
├── notebooks/
│   ├── 01_task1_analytic_vs_numerical.ipynb   # refactored analysis.ipynb
│   ├── 02_task2_reconstruction_demo.ipynb
│   └── 03_task3_noise_and_cadence.ipynb
├── tests/
│   └── test_core.py
└── results/
    └── figures/
```

- Keep a backup of the original notebook as `notebooks/analysis_original.ipynb`.
- Each notebook starts with `import sys; sys.path.append("..")` so it can import `src`.

# Module specs

## src/oscillator.py

- **`analytic_undamped(t, x0, v0, omega, t0=0)`** and **`analytic_damped(t, x0, v0, omega, beta, t0=0)`**
  - Underdamped case only.
  - Use omega_d = sqrt(omega^2 - beta^2/4).
  - Raise ValueError if beta/2 >= omega.
  - Reuse or move these from my notebook.
- **`simulate(u_func, x0, v0, omega, beta, t_eval, t0=None)`**
  - Numerically integrates the ODE as a first-order system [x, v].
  - Use `scipy.integrate.solve_ivp` (RK45 or DOP853) with tight tolerances (rtol=1e-10, atol=1e-12) unless my notebook already uses a solver I should keep.
  - `u_func` is a vectorized callable u(t).
  - Returns x at `t_eval`.
- **`greens_function(tau, omega, beta)`**
  - G(tau) = exp(-beta*tau/2) * sin(omega_d*tau) / omega_d for tau >= 0, and 0 for tau < 0.
- **`homogeneous_basis(t, t0, omega, beta)`**
  - Returns (h1, h2) such that the free solution is x_h(t) = x0*h1(t) + v0*h2(t), with initial conditions at t0.
  - h1 = exp(-beta*tau/2) * (cos(omega_d*tau) + (beta/(2*omega_d)) * sin(omega_d*tau))
  - h2 = exp(-beta*tau/2) * sin(omega_d*tau) / omega_d
  - Here tau = t - t0.

## src/forces.py

Vectorized ground-truth forces, each a function of t with sensible defaults in the docstring:

- **`sine_off_resonance(t, amp=5.0, freq=1.0*np.pi)`**
- **`sine_resonant(t, amp=1.0, freq=2*np.pi)`**
- **`gaussian_pulse(t, amp=20.0, center=5.0, width=0.3)`**
- **`step(t, amp=10.0, t_on=4.0)`**
  - Deliberately breaks the smoothness assumption.

Also provide a dict `FORCES` mapping names to functions.

## src/data.py

**`make_observations(force, omega, beta, x0, v0, t_start, t_end, dt, sigma, seed)`**

- Simulates the true trajectory with `simulate`.
- Samples uniformly every `dt`.
- Adds independent N(0, sigma^2) noise.
- Returns a dict with: `t_obs`, `y_obs`, `x_true_obs`, and a dense grid `t_dense`, `x_true_dense`, `u_true_dense` for plotting.

**Defaults for the demo:** omega=2*pi, beta=0.5, x0=1.0, v0=0.0, t_start=0, t_end=10, dt=0.05, sigma=0.01, seed=0.

## Shared method interface (all three methods)

```python
def reconstruct(t_obs, y_obs, omega, beta, t_eval, sigma=None, **settings):
    """Returns (u_mean, u_std, info).
    u_mean, u_std: arrays at t_eval. u_std is None if the method has no uncertainty.
    info: dict of diagnostics (chosen hyperparameters, estimated x0/v0, etc.)."""
```

- Methods use t0 = t_obs[0] as the reference time, and estimate x(t0) and v(t0) where applicable.
- `t_eval` should lie within [t_obs[0], t_obs[-1]].
- If `sigma` is None, the method estimates it.

## Approach A: src/methods/smooth_diff.py (baseline)

Two variants selected by `settings["variant"]`:

1. **`"finite_difference"`**
   - Central differences on the raw data:
     - v_i = (y_{i+1} - y_{i-1}) / (2h)
     - a_i = (y_{i+1} - 2y_i + y_{i-1}) / h^2
   - Then u = a + beta*v + omega^2*y.
   - Interior points only, interpolated to t_eval.
   - This variant exists to demonstrate noise amplification: the noise std in a_i is sqrt(6)*sigma/h^2. Put that derivation in the docstring.
2. **`"spline"`** (default)
   - Fit `scipy.interpolate.make_smoothing_spline(t_obs, y_obs, lam=lam)`.
   - lam=None means it is chosen by GCV (generalized cross-validation); record the chosen value if accessible.
   - Differentiate the spline analytically for x' and x''.
   - u = x'' + beta*x' + omega^2*x.

`u_std` is None for both variants.

## Approach B: src/methods/basis_green.py (basis functions + forward model)

- **Basis for u.** Represent u(t) = sum_k c_k * phi_k(t), using K cubic B-splines (default K=40) with uniform knots on [t_obs[0], t_obs[-1]], built with `scipy.interpolate.BSpline`.

- **Design matrix A** (shape n x (K+2)):
  - Columns 0 and 1 are h1(t_obs) and h2(t_obs) from `homogeneous_basis`; their coefficients are x0 and v0.
  - Column k+2 is the response at t_obs to force phi_k with zero initial conditions, computed with `simulate`.
  - Explain in comments that this is the Green's function convolution integral of G(t_i - s)*phi_k(s) ds, and that we never differentiate the data.

- **Penalty.** Use a P-spline second-difference penalty on the spline coefficients:
  - Omega = D2^T D2, where D2 is the (K-2) x K second-difference matrix.
  - Embed it in a (K+2)x(K+2) matrix with zeros for the x0 and v0 entries, so initial conditions are not shrunk.
  - Add a tiny jitter (1e-10 * I) only if needed for numerical stability.

- **Solve.** theta_hat = (A^T A + lam * Omega)^(-1) A^T y.
  - Use `np.linalg.solve` or Cholesky, not an explicit inverse.

- **Choose lam by GCV** over a log-spaced grid (e.g. 1e-8 to 1e4):
  - GCV(lam) = n * ||y - S y||^2 / (n - tr(S))^2, where S = A (A^T A + lam*Omega)^(-1) A^T.
  - Store the GCV curve in `info` so I can plot it.

- **Noise estimate.** If sigma is None: sigma_hat^2 = ||y - A theta_hat||^2 / (n - tr(S)).

- **Uncertainty (Bayesian reading of the penalty):**
  - Sigma_theta = sigma^2 * (A^T A + lam*Omega)^(-1)
  - u_std(t) = sqrt(diag(Phi(t) Sigma_c Phi(t)^T))
  - Phi(t) is the basis evaluated at t_eval, and Sigma_c is the block of Sigma_theta for the c coefficients.

- **Diagnostics.** Store the singular values of A in `info` (identifiability: tiny singular values mean force patterns the data barely constrain), plus x0_hat and v0_hat.

## Approach C: src/methods/gp_latent.py (Gaussian process latent force model)

Implement by discretizing u on a grid so every step is plain linear algebra.

- **Grid.** s_j, j=1..m, uniform on [t_obs[0], t_obs[-1]] with spacing ds. Default m=400; make sure ds is much smaller than the length scale.

- **Prior on u.** u ~ N(0, K_u) with the squared exponential kernel:
  - K_u[j,l] = sigma_f^2 * exp(-(s_j - s_l)^2 / (2*ell^2))

- **Prior on initial conditions.** (x0, v0) ~ N(0, diag(10^2, 10^2)), i.e. weak.

- **Forward map.**
  - x(t_obs) = H @ [x0, v0] + M @ u
  - H has columns h1(t_obs) and h2(t_obs).
  - M[i,j] = G(t_i - s_j) * w_j, where w_j are trapezoid quadrature weights. Note M[i,j] = 0 automatically for s_j > t_i because G is causal.
  - Comment that this is the discretized Green's function integral.

- **Marginal covariance of y:** K_y = M K_u M^T + H P0 H^T + sigma^2 I.

- **Posterior for u on the grid:**
  - mean = K_u M^T K_y^(-1) y
  - cov = K_u - K_u M^T K_y^(-1) M K_u
  - Use `scipy.linalg.cho_factor` / `cho_solve`, not explicit inverses.
  - Then interpolate mean and std to t_eval.

- **Hyperparameters.** Choose ell and sigma_f (and sigma, if not given) by maximizing the log marginal likelihood:
  - log p(y) = -0.5 y^T K_y^(-1) y - 0.5 log|K_y| - (n/2) log(2*pi)
  - Optimize log-parameters with `scipy.optimize.minimize` (L-BFGS-B), using a few random restarts seeded from the rng.
  - Store the final values in `info`.

- **Docstring.** Explain the intuition: the prior is placed on the force (what we believe is smooth), the physics maps it to positions, and the posterior keeps forces consistent with the data.

## src/metrics.py

- **`rmse(u_est, u_true, mask=None)`**
- **`interior_mask(t, frac=0.05)`** excludes the first and last 5% of the window. Report interior and full RMSE separately, because edges are where methods fail.
- **`coverage(u_true, u_mean, u_std, z=2.0)`** returns the fraction of points where u_true lies within u_mean ± z*u_std. It should be about 0.95 if the error bars are honest.

## src/plotting.py

- **`plot_observations(ax, data)`** shows true trajectory, noisy snapshots, and legend.
- **`plot_reconstruction(ax, t_eval, u_true, u_mean, u_std=None, label="")`** shows the true force, the estimate, and a shaded ±2 std band when available.
- Consistent style across all figures, with axis labels including units where meaningful.

## tests/test_core.py (pytest)

1. `simulate` with u=0 matches `analytic_damped` and `analytic_undamped` to within 1e-6 max abs error.
2. For a test force (gaussian_pulse), `simulate` with zero ICs matches direct numerical convolution with `greens_function` to within a small tolerance.
3. In `gp_latent`, the quadrature map satisfies M @ u_true_on_grid ≈ simulate(...) with zero ICs. This checks the discretization.
4. Each method's `reconstruct` returns arrays of the right shape, and recovers a smooth force reasonably at sigma=1e-4, dt=0.02. Use a loose tolerance; this is a smoke test.

# Notebooks

**01_task1_analytic_vs_numerical.ipynb**
- Same content and plots as my original `analysis.ipynb`, but importing from `src/oscillator.py`.
- Add a plot of absolute error |numerical - analytic| vs t on a log scale for both cases.

**02_task2_reconstruction_demo.ipynb**
- Generate one dataset with the default parameters and the gaussian_pulse force.
- Plot the observations.
- Run A (both variants), B, and C on the same data.
- One figure per method, plus one combined comparison figure.
- Print a small table of interior RMSE, full RMSE, and coverage (B and C).
- Plot B's GCV curve and the singular values of A.
- Short markdown cells explaining each step (I will rewrite them in my own words).

**03_task3_noise_and_cadence.ipynb**
- **Noise sweep:** sigma in [1e-4, 1e-3, 5e-3, 1e-2, 5e-2] at dt=0.05.
- **Cadence sweep:** dt in [0.01, 0.02, 0.05, 0.1, 0.2] at sigma=0.01.
- 5 seeds each, all methods on identical data per (setting, seed). Plot mean interior RMSE ± std across seeds vs sigma and vs dt (log axes), one line per method. Also tabulate coverage for B and C.
- Repeat the noise sweep for at least gaussian_pulse, sine_resonant, and step, to show how resonance helps and how the step breaks smoothness assumptions.
- **Misspecification experiment:** generate data with omega but reconstruct with omega' = 1.02*omega, using method B. Plot the inferred force against u_true + (omega'^2 - omega^2)*x_true to show that a wrong model parameter produces a spurious force proportional to x.
- If any setting is too slow (likely GP at small dt), tell me and suggest a fix rather than silently subsampling.

# Stages (stop after each)

1. Read `analysis.ipynb` and report its functions and parameters. Create the folder structure, `requirements.txt`, and `src/oscillator.py`. Refactor notebook 01. Pass test 1.
2. `forces.py`, `data.py`, test 2. Plot one synthetic dataset for each force.
3. Approach A (both variants), `metrics.py`, `plotting.py`. Show that finite differences blow up as sigma grows while the spline degrades more gracefully.
4. Approach B. Show the reconstruction, GCV curve, and singular values on the demo dataset.
5. Approach C, test 3. Show the reconstruction with uncertainty band and the fitted hyperparameters.
6. Test 4, notebook 02, notebook 03, README (install steps, which notebook makes which figure, seeds used).
