"""Ground-truth forces u(t) for synthetic experiments.

Every function takes an array of times and returns u at those times, so it can
be passed directly to `simulate` and evaluated on dense grids for plotting.
Frequencies are angular (rad per unit time), matching omega in the ODE: with
the default omega = 2 pi, `sine_resonant` drives the oscillator exactly at its
natural frequency.
"""

import numpy as np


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


FORCES = {
    "sine_off_resonance": sine_off_resonance,
    "sine_resonant": sine_resonant,
    "gaussian_pulse": gaussian_pulse,
    "step": step,
}
