"""Translate bench quantities into the model's normalized parameters.

These are calculations from stated assumptions, not measurements. They show which
``K``, noise correlation and transient tail a set-up would have *if* the lock-in
filter were the only source of settling and the drift were as specified.
"""

from __future__ import annotations

import math

import numpy as np

ZERO_FIELD_SHIFT_HZ_PER_K = 74e3  # magnitude near room temperature (Clevenson et al. 2018)
GYROMAGNETIC_HZ_PER_NT = 28.0  # same source
_LAG_POLYNOMIALS = {  # autocorrelation of white noise after p equal RC stages, times exp(x)
    1: (1.0,),
    2: (1.0, 1.0),
    3: (1.0, 1.0, 1.0 / 3.0),
    4: (1.0, 1.0, 2.0 / 5.0, 1.0 / 15.0),
}


def lock_in_scenario(dwell: float, time_constant: float, poles: int) -> tuple[float, float, float]:
    """``(noise correlation, transient tail, first residual)`` for a lock-in filter.

    Assumes ``poles`` equal RC stages (6 dB/octave each), white noise at the input,
    and one reading of the output at the end of each dwell. The first residual is
    the fraction of a channel step still missing from the first reading after it;
    the tail is the second residual relative to the first.
    """
    if poles not in _LAG_POLYNOMIALS:
        raise ValueError("poles must be 1, 2, 3 or 4")
    if not (dwell > 0 and time_constant > 0):
        raise ValueError("dwell and time_constant must be positive")
    x = dwell / time_constant

    def log_residual(y: float) -> float:
        return -y + math.log(sum(y**k / math.factorial(k) for k in range(poles)))

    correlation = math.exp(-x) * sum(c * x**k for k, c in enumerate(_LAG_POLYNOMIALS[poles]))
    tail = math.exp(log_residual(2 * x) - log_residual(x))
    return correlation, tail, math.exp(log_residual(x))


def temperature_drift_kappa(
    amplitude_k: float, period_s: float, reading_s: float, noise_nt_per_rt_hz: float
) -> float:
    """``K`` from a sinusoidal temperature swing, for one resonance at a time.

    ``K`` bounds the second difference of the baseline in units of the noise per
    reading. A swing ``a sin(2 pi t / T)`` has second differences of at most
    ``4 a sin(pi dt / T)**2``. The noise is an amplitude spectral density.
    """
    if min(amplitude_k, period_s, reading_s, noise_nt_per_rt_hz) <= 0:
        raise ValueError("all arguments must be positive")
    swing_nt = amplitude_k * ZERO_FIELD_SHIFT_HZ_PER_K / GYROMAGNETIC_HZ_PER_NT
    curvature = 4.0 * swing_nt * np.sin(np.pi * reading_s / period_s) ** 2
    return float(curvature / (noise_nt_per_rt_hz * np.sqrt(0.5 / reading_s)))
