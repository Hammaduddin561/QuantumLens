"""The batched solver against Clarabel. CuPy is not needed: NumPy runs the same code."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("clarabel")
pytest.importorskip("scipy")

from quantumlens import batch  # noqa: E402
from quantumlens.batch import array_module, solve_batch, solve_envelope, solve_linear_oracle  # noqa: E402
from quantumlens.cli import main  # noqa: E402
from quantumlens.design import design_envelope, oracle_costs, scenario_corners  # noqa: E402
from quantumlens.estimators import centered_time  # noqa: E402
from quantumlens.schedules import enumerate_balanced_schedules  # noqa: E402

N, H = 8, 0.2
KAPPA, RHO = (0.0, 0.05, 0.5), (0.0, 0.1, 0.8)  # zeros drop a bias term entirely


@pytest.mark.parametrize("scenarios", [((0.0, 0.0),), scenario_corners(0.6, 0.5, 1.0)])
@pytest.mark.parametrize("radius", [0, 1])
def test_envelope_matches_clarabel(scenarios, radius: int) -> None:
    oracle = oracle_costs(N, KAPPA, RHO, H, "v2", scenarios=scenarios)
    expected = design_envelope(N, KAPPA, RHO, radius, H, oracle, scenarios=scenarios)
    actual = solve_envelope(N, KAPPA, RHO, radius, H, oracle, scenarios, batch_size=100)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_linear_oracle_matches_clarabel() -> None:
    scenarios = scenario_corners(0.4, 0.0)
    expected = oracle_costs(N, KAPPA, RHO, H, "linear", scenarios=scenarios)
    actual = solve_linear_oracle(N, KAPPA, RHO, H, scenarios)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_weights_are_unbiased_and_fallback_works(monkeypatch) -> None:
    schedules = enumerate_balanced_schedules(12)[::97]
    k = np.tile([0.1, 0.5], (len(schedules), 1))
    r = np.tile([0.2, 0.0], (len(schedules), 1))
    problem = (schedules, k, r, np.ones((len(schedules), 1, 2)), H)
    w, regret, gap = solve_batch(*problem)
    assert (gap < 1e-6).all()
    np.testing.assert_allclose(w.sum(axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(w @ centered_time(12), 0.0, atol=1e-12)
    np.testing.assert_allclose((w * schedules).sum(axis=1), 1.0, atol=1e-12)
    # With no iterations allowed, every problem goes to Clarabel.
    _, fallback, _ = solve_batch(*problem, max_iter=0)
    np.testing.assert_allclose(fallback, regret, atol=1e-6)


def test_cuda_without_cupy_is_reported(monkeypatch, tmp_path) -> None:
    monkeypatch.setitem(__import__("sys").modules, "cupy", None)
    with pytest.raises(RuntimeError, match="gpu"):
        array_module("cuda")
    with pytest.raises(SystemExit, match="gpu"):
        main(["design", "--device", "cuda", "--out", str(tmp_path)])
    with pytest.raises(ValueError):
        batch.array_module("tpu")
