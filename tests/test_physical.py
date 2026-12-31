"""Bench conversions and the 1/f noise model, checked against independent formulas."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("clarabel")
pytest.importorskip("scipy")
from scipy.integrate import quad, trapezoid  # noqa: E402
from scipy.special import gammaincc  # noqa: E402

from quantumlens.estimators import contrast_weights  # noqa: E402
from quantumlens.physical import lock_in_scenario, temperature_drift_kappa  # noqa: E402
from quantumlens.robust_weights import flicker_covariance, noise_covariance  # noqa: E402
from quantumlens.schedules import string_to_schedule  # noqa: E402


@pytest.mark.parametrize("text", ["ABBAABBAABBA", "AABBBAAABBBA", "ABABABABABAB"])
def test_flicker_covariance_matches_the_spectrum(text: str) -> None:
    """Integrate a 1/f spectrum through block averaging and the weights."""
    w = contrast_weights(string_to_schedule(text))
    level = 1.0 / (2.0 * np.log(2.0))  # unit Allan variance
    f = np.geomspace(1e-7, 1e3, 2_000_001)
    response = sum(x * np.exp(-2j * np.pi * k * f) for k, x in enumerate(w))
    expected = trapezoid(level * np.abs(response) ** 2 * np.sinc(f) ** 2, np.log(f))
    assert w @ flicker_covariance(12) @ w == pytest.approx(expected, rel=1e-5)


def test_noise_covariance_mixes_and_validates() -> None:
    for n in (4, 12, 20):
        F = flicker_covariance(n)
        assert np.linalg.eigvalsh(F).min() > 0
        assert F[0, 0] - F[0, 1] == pytest.approx(1.0)  # Allan variance
    np.testing.assert_allclose(
        noise_covariance(6, 0.3, 0.25), 0.75 * noise_covariance(6, 0.3) + 0.25 * flicker_covariance(6)
    )
    for bad in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            noise_covariance(6, 0.0, bad)


@pytest.mark.parametrize("poles", [1, 2, 3, 4])
def test_lock_in_scenario(poles: int) -> None:
    x = 3.0
    correlation, tail, first = lock_in_scenario(3e-3, 1e-3, poles)
    assert first == pytest.approx(gammaincc(poles, x))
    assert tail == pytest.approx(gammaincc(poles, 2 * x) / gammaincc(poles, x))

    def spectrum(u: float) -> float:
        return (1.0 + u * u) ** -poles

    at_lag = quad(spectrum, 0, np.inf, weight="cos", wvar=x)[0]
    assert correlation == pytest.approx(at_lag / quad(spectrum, 0, np.inf)[0], rel=1e-6)


def test_lock_in_scenario_limits() -> None:
    assert lock_in_scenario(1e4, 1.0, 4) == (0.0, 0.0, 0.0)  # no overflow or 0/0
    for args in ((1.0, 1.0, 5), (0.0, 1.0, 2), (1.0, -1.0, 2)):
        with pytest.raises(ValueError):
            lock_in_scenario(*args)


def test_temperature_drift_kappa_matches_second_differences() -> None:
    dt, period, amplitude, asd = 0.5, 30.0, 0.2, 2.0
    t = np.arange(0, 3000) * dt + 0.123
    baseline = amplitude * 74e3 / 28.0 * np.sin(2 * np.pi * t / period)
    per_reading = asd * np.sqrt(1 / (2 * dt))
    worst = np.abs(np.diff(baseline, 2)).max() / per_reading
    assert temperature_drift_kappa(amplitude, period, dt, asd) == pytest.approx(worst, rel=0.01)
    with pytest.raises(ValueError):
        temperature_drift_kappa(0.0, period, dt, asd)
