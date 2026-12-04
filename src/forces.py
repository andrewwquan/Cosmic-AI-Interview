"""Ground-truth forces for synthetic oscillator experiments.

FORCES contains time-dependent inputs u(t). The additional restoring force
cubic_restoring(x) uses the particle's position and is passed to the solver
as position_force. Both kinds can be evaluated on scalars or arrays.
Frequencies are angular (rad per unit time), matching omega in the ODE: with
the default omega = 2 pi, `sine_resonant` drives the oscillator exactly at its
natural frequency.
"""

from functools import partial

import numpy as np


def zero_force(t):
    """Return zero external acceleration at every time in scalar or array t."""
    return np.zeros_like(t, dtype=float)


def sine_off_resonance(t, amp=5.0, freq=1.0 * np.pi):
    """u(t) = amp * sin(freq * t), driven well below resonance.

    t:    times.
    amp:  force amplitude (default 5.0).
    freq: angular driving frequency (default pi, half of omega = 2 pi). Far from
          omega the steady-state response is small, about amp / |omega^2 - freq^2|,
          so the force is only weakly imprinted on x.
    """
    t = np.asarray(t, dtype=float)
    return amp * np.sin(freq * t)


def sine_resonant(t, amp=1.0, freq=2 * np.pi):
    """u(t) = amp * sin(freq * t), driven at resonance.

    t:    times.
    amp:  force amplitude (default 1.0).
    freq: angular driving frequency (default 2 pi = omega). At resonance the
          steady-state amplitude is about amp / (beta * omega), so even a weak
          force produces a large, easily observed response.
    """
    t = np.asarray(t, dtype=float)
    return amp * np.sin(freq * t)


def matched_sine_forces(amp=1.0):
    """Return the two sinusoidal time drives with a common peak amplitude amp.

    Frequencies are pi and 2*pi for comparison with the default omega = 2*pi.
    """
    return {
        "sine_off_resonance": partial(sine_off_resonance, amp=amp),
        "sine_resonant": partial(sine_resonant, amp=amp),
    }


def gaussian_pulse(t, amp=20.0, center=5.0, width=0.3):
    """u(t) = amp * exp(-(t - center)^2 / (2 width^2)), a localized kick.

    t:      times.
    amp:    peak force (default 20.0).
    center: time of the peak (default 5.0).
    width:  standard deviation of the pulse in time (default 0.3), about a third
            of the natural period, so the pulse is smooth but short.
    """
    t = np.asarray(t, dtype=float)
    return amp * np.exp(-((t - center) ** 2) / (2.0 * width**2))


def step(t, amp=10.0, t_on=4.0):
    """u(t) = amp for t >= t_on, and 0 before.

    Deliberately breaks the smoothness assumption that every reconstruction
    method makes about u, so it shows how each method fails at a jump.

    t:    times.
    amp:  force after the switch-on (default 10.0).
    t_on: switch-on time (default 4.0).
    """
    t = np.asarray(t, dtype=float)
    return np.where(t >= t_on, amp, 0.0)


def cubic_restoring(x, alpha=1.0):
    """Return the additional acceleration -alpha*x^3 at position(s) x.

    A positive alpha strengthens the restoring force away from the origin.
    At |x| = 1 and omega = 2*pi, the default contributes about 2.5% of
    the harmonic acceleration magnitude.
    """
    return -alpha * np.asarray(x, dtype=float)**3


FORCES = {
    "zero": zero_force,
    "sine_off_resonance": sine_off_resonance,
    "sine_resonant": sine_resonant,
    "gaussian_pulse": gaussian_pulse,
    "step": step,
}
