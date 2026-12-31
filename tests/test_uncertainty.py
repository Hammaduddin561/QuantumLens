"""CVaR envelopes and off-grid regret bounds."""

from __future__ import annotations

import numpy as np
import pytest

from quantumlens.cli import _prepare_model
from quantumlens.neighborhood import all_neighborhoods
from quantumlens.risk import menu_selector_regret, robust_envelope
from quantumlens.schedules import find_schedule_index
from quantumlens.uncertainty import (
    continuous_menu_regret,
    continuous_regret_bounds,
    cost_at,
    cvar_envelope,
)


@pytest.fixture(scope="module")
def model(cfg):
    return _prepare_model(cfg, 0.2)


def test_cvar_limits_and_monotonicity(model) -> None:
    L, neigh = model["regret"], all_neighborhoods(1, 6, 7)
    mean = np.stack([L[:, c].mean(axis=1) for c in neigh], axis=1)
    np.testing.assert_allclose(cvar_envelope(L, neigh, 0.0), mean, atol=1e-13)
    np.testing.assert_array_equal(cvar_envelope(L, neigh, 1.0), robust_envelope(L, neigh))
    levels = [cvar_envelope(L, neigh, a) for a in (0.0, 0.3, 0.6, 0.9, 1.0)]
    assert all((b >= a - 1e-13).all() for a, b in zip(levels, levels[1:]))


def test_cvar_hand_value() -> None:
    # Worst 60% of four equal atoms: all of 4 and 3, and 0.4 of an atom of 2.
    L = np.array([[1.0, 4.0, 2.0, 3.0]])
    value = cvar_envelope(L, [[0, 1, 2, 3]], 0.4)[0, 0]
    assert value == pytest.approx((0.25 * 4 + 0.25 * 3 + 0.10 * 2) / 0.6)
    with pytest.raises(ValueError, match="alpha"):
        cvar_envelope(L, [[0]], 1.5)


def test_cost_at_matches_cost_matrix(model) -> None:
    kappa, rho = np.repeat(model["kappa"], 7), np.tile(model["rho"], 6)
    np.testing.assert_allclose(
        cost_at(model["gains"], kappa, rho, 0.2, 12), model["cost"], rtol=1e-13
    )


def test_bounds_match_dense_sampling(model) -> None:
    rng = np.random.default_rng(1)
    gains = model["gains"]
    for index in rng.integers(0, len(gains), 15):
        box_k, box_r = np.sort(rng.random((2, 2)), axis=1)
        lower, upper = continuous_regret_bounds(gains, index, box_k, box_r, 0.2, 12)
        k, r = (x.ravel() for x in np.meshgrid(np.linspace(*box_k, 50), np.linspace(*box_r, 50)))
        C = cost_at(gains, k, r, 0.2, 12)
        sampled = (C[index] / C.min(axis=0) - 1).max()
        assert sampled <= upper
        assert 0 <= upper - lower <= 1.0001e-4
        # The grid includes the corners, so it should come close to the maximum.
        assert sampled >= lower - 0.05


def test_v2_guarantee_holds_between_grid_nodes(cfg, model) -> None:
    E = robust_envelope(model["regret"], all_neighborhoods(1, 6, 7))
    menu = [find_schedule_index(model["schedules"], s) for s in cfg.menus.bounded_pair]
    grid_value, chosen = menu_selector_regret(E, E, menu)
    lower, upper = continuous_menu_regret(
        model["gains"], chosen, cfg.grid.kappa, cfg.grid.rho, 1, 0.2, 12
    )
    assert lower <= grid_value + 1e-12
    assert upper <= grid_value + 1e-4
