"""Exact m-preset menus against brute force and the V2 objectives."""

from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np
import pytest

from quantumlens.cli import _envelope_at, _prepare_model
from quantumlens.menus import best_menu, menu_size_curve, menu_value
from quantumlens.optimization import evaluate_objectives
from quantumlens.schedules import profile_representatives


@pytest.fixture(scope="module")
def model(cfg):
    return _prepare_model(cfg, 0.2)


def test_matches_full_enumeration_on_random_envelopes() -> None:
    rng = np.random.default_rng(0)
    for trial in range(60):
        E = rng.random((9, 7))
        if trial % 2:
            E = np.round(E, 1)  # many ties
        for size in (1, 2, 3, 4):
            expected = min(
                menu_value(E, menu) for menu in combinations_with_replacement(range(9), size)
            )
            result = best_menu(E, size)
            assert result.value == expected
            assert 1 <= len(result.indices) <= size
            assert menu_value(E, result.indices) == result.value


@pytest.mark.parametrize("radius", [0, 1, 2, 6])
def test_agrees_with_v2_objectives(model, radius: int) -> None:
    E = _envelope_at(model, radius)
    v2 = evaluate_objectives(E)
    assert abs(best_menu(E, 1).value - v2.fixed) < 1e-11
    assert abs(best_menu(E, 2).value - v2.pair.value) < 1e-11
    curve = menu_size_curve(E)
    assert abs(curve[-1].value - v2.unrestricted) < 1e-11
    values = [m.value for m in curve]
    assert all(a > b for a, b in zip(values, values[1:]))


def test_three_presets_match_brute_force_n12(model) -> None:
    E = _envelope_at(model, 1)
    R = E[profile_representatives(E)]
    best = np.inf
    for i in range(len(R)):
        for j in range(i, len(R)):
            pair = np.minimum(R[i], R[j])
            best = min(best, float(np.minimum(pair, R[j:]).max(axis=1).min()))
    assert abs(best_menu(E, 3).value - best) < 1e-10


def test_sufficient_menu_sizes(model) -> None:
    sizes = {r: len(menu_size_curve(_envelope_at(model, r))) for r in (0, 1, 2, 6)}
    assert sizes == {0: 8, 1: 5, 2: 2, 6: 1}


def test_max_size_caps_curve(model) -> None:
    assert len(menu_size_curve(_envelope_at(model, 1), max_size=3)) == 3


def test_invalid_inputs_rejected() -> None:
    E = np.ones((2, 2))
    with pytest.raises(ValueError, match="menu size"):
        best_menu(E, 0)
    with pytest.raises(ValueError, match="max_size"):
        menu_size_curve(E, max_size=0)
    with pytest.raises(ValueError, match="finite"):
        best_menu(np.array([[1.0, np.nan]]), 1)
