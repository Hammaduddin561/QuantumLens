"""n=12 combinatorial counts, reference targets, monotonicity, independent cross-check."""

from __future__ import annotations

import numpy as np
import pytest

from quantumlens.config import load_config, default_config_path
from quantumlens.estimators import batch_gains, cost_matrix
from quantumlens.neighborhood import all_neighborhoods, n_cells
from quantumlens.optimization import evaluate_objectives, unordered_pair_count
from quantumlens.risk import menu_selector_regret, relative_regret, robust_envelope
from quantumlens.schedules import (
    enumerate_balanced_schedules,
    find_schedule_index,
    n_balanced,
    schedule_to_string,
)
from quantumlens._verify_independent import (
    REFERENCE_H02_BOUNDED_PAIR,
    REFERENCE_H02_EXACT_PAIR,
    REFERENCE_H02_FIXED,
    REFERENCE_H02_NAIVE_P_POINT_R1,
    OBJECTIVE_TOL,
    compute_reference_objectives,
    ind_cost_matrix,
    ind_enumerate_balanced,
    ind_envelope,
    ind_fixed,
    ind_neighborhoods,
    ind_pair,
    ind_relative_regret,
    ind_unrestricted,
)


@pytest.fixture(scope="module")
def primary_h02():
    cfg = load_config(default_config_path())
    schedules = enumerate_balanced_schedules(cfg.model.n)
    gains = batch_gains(schedules)
    kappa = np.asarray(cfg.grid.kappa, dtype=np.float64)
    rho = np.asarray(cfg.grid.rho, dtype=np.float64)
    C = cost_matrix(gains, kappa, rho, 0.2, cfg.model.n)
    L = relative_regret(C)
    nK, nR = len(kappa), len(rho)
    E0 = robust_envelope(L, all_neighborhoods(0, nK, nR))
    E1 = robust_envelope(L, all_neighborhoods(1, nK, nR))
    return {
        "cfg": cfg,
        "schedules": schedules,
        "L": L,
        "E0": E0,
        "E1": E1,
        "nK": nK,
        "nR": nR,
    }


def test_n12_counts(cfg) -> None:
    assert n_balanced(12) == 924
    assert enumerate_balanced_schedules(12).shape[0] == 924
    assert n_cells(cfg.grid.kappa, cfg.grid.rho) == 42
    assert unordered_pair_count(924) == 427350


def test_primary_reference_targets(primary_h02) -> None:
    E0, E1 = primary_h02["E0"], primary_h02["E1"]
    schedules = primary_h02["schedules"]
    cfg = primary_h02["cfg"]
    tie = cfg.search.tie_tolerance

    s1 = evaluate_objectives(E1, max_unordered_pairs=cfg.search.max_unordered_pairs)
    s0 = evaluate_objectives(E0, max_unordered_pairs=cfg.search.max_unordered_pairs)

    assert abs(s1.fixed - REFERENCE_H02_FIXED) <= OBJECTIVE_TOL
    assert abs(s0.pair.value - REFERENCE_H02_EXACT_PAIR) <= OBJECTIVE_TOL
    assert abs(s1.pair.value - REFERENCE_H02_BOUNDED_PAIR) <= OBJECTIVE_TOL

    menu_p = [find_schedule_index(schedules, s) for s in cfg.menus.point_pair]
    naive, _ = menu_selector_regret(E0, E1, menu_p, tie_tolerance=tie)
    assert abs(naive - REFERENCE_H02_NAIVE_P_POINT_R1) <= OBJECTIVE_TOL

    # Structural inequalities
    assert s1.unrestricted <= s1.pair.value + 1e-14
    assert s1.pair.value <= s1.fixed + 1e-14


def test_independent_verifier_matches_reference_and_primary(primary_h02) -> None:
    """Independent tail-sum path must hit reference targets and agree with primary."""
    ind = compute_reference_objectives(0.2)
    assert abs(ind.fixed - REFERENCE_H02_FIXED) <= OBJECTIVE_TOL
    assert abs(ind.exact_pair - REFERENCE_H02_EXACT_PAIR) <= OBJECTIVE_TOL
    assert abs(ind.bounded_pair - REFERENCE_H02_BOUNDED_PAIR) <= OBJECTIVE_TOL
    assert abs(ind.naive_p_point_r1 - REFERENCE_H02_NAIVE_P_POINT_R1) <= OBJECTIVE_TOL

    E0, E1 = primary_h02["E0"], primary_h02["E1"]
    cfg = primary_h02["cfg"]
    s1 = evaluate_objectives(E1, max_unordered_pairs=cfg.search.max_unordered_pairs)
    s0 = evaluate_objectives(E0, max_unordered_pairs=cfg.search.max_unordered_pairs)
    assert abs(ind.fixed - s1.fixed) <= OBJECTIVE_TOL
    assert abs(ind.exact_pair - s0.pair.value) <= OBJECTIVE_TOL
    assert abs(ind.bounded_pair - s1.pair.value) <= OBJECTIVE_TOL


def test_monotonic_regret_vs_radius(primary_h02) -> None:
    """At fixed h, V1/V2/V∞ are nondecreasing in radius."""
    L = primary_h02["L"]
    nK, nR = primary_h02["nK"], primary_h02["nR"]
    cfg = primary_h02["cfg"]
    prev = (-np.inf, -np.inf, -np.inf)
    for radius in (0, 1, 2, 6):
        E = robust_envelope(L, all_neighborhoods(radius, nK, nR))
        res = evaluate_objectives(E, max_unordered_pairs=cfg.search.max_unordered_pairs)
        cur = (res.fixed, res.pair.value, res.unrestricted)
        assert cur[0] + 1e-14 >= prev[0]
        assert cur[1] + 1e-14 >= prev[1]
        assert cur[2] + 1e-14 >= prev[2]
        prev = cur
    # At full-grid radius, V1 = V2 = V∞
    E6 = robust_envelope(L, all_neighborhoods(6, nK, nR))
    r6 = evaluate_objectives(E6, max_unordered_pairs=cfg.search.max_unordered_pairs)
    assert abs(r6.fixed - r6.pair.value) < 1e-14
    assert abs(r6.fixed - r6.unrestricted) < 1e-14


def test_paper_menus_are_optimal_pairs(primary_h02) -> None:
    """PAPER menu strings achieve the optimal V2 values (identity may not be unique)."""
    schedules = primary_h02["schedules"]
    cfg = primary_h02["cfg"]
    E0, E1 = primary_h02["E0"], primary_h02["E1"]
    s0 = evaluate_objectives(E0, max_unordered_pairs=cfg.search.max_unordered_pairs)
    s1 = evaluate_objectives(E1, max_unordered_pairs=cfg.search.max_unordered_pairs)

    def menu_score(E, strings):
        idx = [find_schedule_index(schedules, s) for s in strings]
        # max_q min(E[i], E[j]) for the two-entry menu
        return float(np.minimum(E[idx[0]], E[idx[1]]).max())

    assert abs(menu_score(E0, cfg.menus.point_pair) - s0.pair.value) <= OBJECTIVE_TOL
    assert abs(menu_score(E1, cfg.menus.bounded_pair) - s1.pair.value) <= OBJECTIVE_TOL


def test_enumeration_matches_independent() -> None:
    a = enumerate_balanced_schedules(8)
    b = ind_enumerate_balanced(8)
    assert a.shape == b.shape
    assert np.array_equal(a, b)
