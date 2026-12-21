"""Brute-force menu comparison, duplicated-preset invariance, small-n V2."""

from __future__ import annotations

import numpy as np

from quantumlens.estimators import batch_gains, cost_matrix
from quantumlens.neighborhood import all_neighborhoods
from quantumlens.optimization import best_two_preset, evaluate_objectives, unordered_pair_count
from quantumlens.risk import menu_selector_regret, relative_regret, robust_envelope
from quantumlens.schedules import enumerate_balanced_schedules
from quantumlens._verify_independent import ind_envelope, ind_neighborhoods, ind_pair, ind_relative_regret


def _n4_model(h: float = 0.2):
    schedules = enumerate_balanced_schedules(4)
    gains = batch_gains(schedules)
    kappa = np.array([0.01, 0.1, 1.0], dtype=np.float64)
    rho = np.array([0.0, 0.1, 0.8], dtype=np.float64)
    C = cost_matrix(gains, kappa, rho, h, 4)
    L = relative_regret(C)
    return schedules, L, len(kappa), len(rho)


def test_unordered_pair_count_includes_repeats() -> None:
    assert unordered_pair_count(6) == 21  # 6*7/2
    assert unordered_pair_count(924) == 427350


def test_small_bruteforce_pair_matches_optimizer() -> None:
    """Naive double loop over i<=j agrees with streaming best_two_preset."""
    _, L, nK, nR = _n4_model()
    E = robust_envelope(L, all_neighborhoods(1, nK, nR))
    S = E.shape[0]
    best = np.inf
    for i in range(S):
        for j in range(i, S):
            score = float(np.minimum(E[i], E[j]).max())
            best = min(best, score)
    result = best_two_preset(E)
    assert abs(result.value - best) < 1e-15
    # Independent verifier path
    assert abs(ind_pair(E) - best) < 1e-15


def test_duplicated_preset_invariance() -> None:
    """Duplicating a preset in the menu must not change robust selector regret."""
    schedules, L, nK, nR = _n4_model()
    E = robust_envelope(L, all_neighborhoods(1, nK, nR))
    s0 = 0
    regret_single, _ = menu_selector_regret(E, E, [s0])
    regret_dup, chosen = menu_selector_regret(E, E, [s0, s0])
    assert abs(regret_single - regret_dup) < 1e-15
    assert set(int(x) for x in chosen) <= {s0}


def test_self_pairs_included_in_v2() -> None:
    """Singleton optimum equals V2 when the best pair is a repeated schedule."""
    _, L, nK, nR = _n4_model()
    E = robust_envelope(L, all_neighborhoods(0, nK, nR))
    # At r=0, V_inf = 0 and an optimal pair can be (oracle_s, oracle_s) per cell
    # aggregation; V2 <= V1 always. Check self-pair scores are considered:
    search = evaluate_objectives(E)
    # Explicitly score the diagonal self-pair of the fixed schedule
    i = search.fixed_index
    self_score = float(E[i].max())
    assert search.pair.value <= self_score + 1e-15
    assert search.pair.value <= search.fixed + 1e-15


def test_relative_regret_uses_per_cell_oracle() -> None:
    """Guard against global-denominator swap."""
    C = np.array(
        [
            [1.0, 10.0],
            [2.0, 11.0],
            [3.0, 9.0],
        ],
        dtype=np.float64,
    )
    L = relative_regret(C)
    # Cell 0 oracle is 1.0 → L[:,0] = [0, 1, 2]
    assert abs(L[0, 0] - 0.0) < 1e-15
    assert abs(L[1, 0] - 1.0) < 1e-15
    assert abs(L[2, 0] - 2.0) < 1e-15
    # Cell 1 oracle is 9.0 → not min over entire matrix (1.0)
    assert abs(L[2, 1] - 0.0) < 1e-15
    assert abs(L[0, 1] - (10.0 / 9.0 - 1.0)) < 1e-15
    L_ind = ind_relative_regret(C)
    assert np.allclose(L, L_ind)
