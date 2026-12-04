"""Shared figure style and the two standard panels (data, reconstruction).

The problem is non-dimensional (omega = 2 pi makes the natural period one
time unit), so axis labels name the quantity rather than SI units; u is an
acceleration, i.e. force per unit mass.
"""

import matplotlib.pyplot as plt

# Same settings as the Task 1 notebook, so every figure in the project matches.
STYLE = {
    "figure.dpi": 120,
    "savefig.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "font.size": 11,
    "axes.labelsize": 12,
    "legend.frameon": False,
}

# One fixed colour per method, so a method looks the same in every figure.
COLORS = {
    "truth": "black",
    "data": "C0",
    "finite_difference": "C3",
    "spline": "C1",
    "basis_green": "C2",
    "gp_latent": "C4",
}

T_LABEL = "time t"
X_LABEL = "position x(t)"
U_LABEL = "force u(t)  [per unit mass]"


def apply_style():
    """Apply the project-wide matplotlib settings (call once per notebook)."""
    plt.rcParams.update(STYLE)


def plot_observations(ax, data):
    """Draw the true trajectory and the noisy snapshots on one axis.

    ax:   matplotlib axis to draw on.
    data: dict from src.data.make_observations (uses t_dense, x_true_dense,
          t_obs, y_obs).
    """
    ax.plot(data["t_dense"], data["x_true_dense"], color=COLORS["truth"], lw=1.2, label="true x(t)")
    ax.plot(data["t_obs"], data["y_obs"], ".", color=COLORS["data"], ms=3, label=r"noisy snapshots $y_i$")
    ax.set_xlabel(T_LABEL)
    ax.set_ylabel(X_LABEL)
    ax.legend(loc="upper right")


def plot_reconstruction(ax, t_eval, u_true, u_mean, u_std=None, label="", color=None):
    """Draw the true force, an estimate, and a +/- 2 std band if available.

    ax:     matplotlib axis to draw on.
    t_eval: times of the estimate.
    u_true: true force at t_eval.
    u_mean: estimated force at t_eval.
    u_std:  estimated standard deviation at t_eval, or None for no band.
    label:  legend name of the method.
    color:  line colour; defaults to COLORS[label] if label is a method key.
    """
    if color is None:
        color = COLORS.get(label, "C1")
    ax.plot(t_eval, u_true, color=COLORS["truth"], lw=1.5, label="true u(t)")
    ax.plot(t_eval, u_mean, color=color, lw=1.2, label=label or "estimate")
    if u_std is not None:
        # +/- 2 std is about a 95% band if the errors are Gaussian.
        ax.fill_between(t_eval, u_mean - 2 * u_std, u_mean + 2 * u_std, color=color, alpha=0.25, lw=0,
                        label=r"$\pm 2$ std")
    ax.set_xlabel(T_LABEL)
    ax.set_ylabel(U_LABEL)
    ax.legend(loc="upper right")
