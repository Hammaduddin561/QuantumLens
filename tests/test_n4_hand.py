"""n=4 hand checks, affine rejection, sign symmetry, drift witness."""

from __future__ import annotations

import numpy as np
import pytest

from quantumlens.estimators import (
    centered_time,
    contrast_weights,
    integration_matrix,
    schedule_cost,
    schedule_gains,
    switch_mask,
)
from quantumlens.schedules import enumerate_balanced_schedules, n_balanced, validate_binary_schedule
from quantumlens._verify_independent import (
    GAIN_CROSSCHECK_TOL,
    IDENTITY_TOL,
    ind_attaining_bias,
    ind_curvature_coeffs,
    ind_dense_G,
    ind_enumerate_balanced,
    ind_gains,
    ind_weights,
)


def test_n4_schedule_count() -> None:
    assert n_balanced(4) == 6
    assert enumerate_balanced_schedules(4).shape == (6, 4)
    assert ind_enumerate_balanced(4).shape == (6, 4)


def test_n4_weight_identities() -> None:
    t = centered_time(4)
    for s in enumerate_balanced_schedules(4):
        w = contrast_weights(s)
        assert abs(float(w.sum())) < IDENTITY_TOL
        assert abs(float(t @ w)) < IDENTITY_TOL
        assert abs(float(s @ w) - 1.0) < IDENTITY_TOL
        # Independent path agrees
        w2 = ind_weights(s)
        assert np.allclose(w, w2, atol=1e-14)


def test_n4_hand_cost_matches_independent() -> None:
    """Hand-check a single cell: primary cost vs independent tail-sum cost."""
    s = enumerate_balanced_schedules(4)[0]
    G, A, M, ww, w = schedule_gains(s)
    Gi, Ai, Mi, wwi, wi, c = ind_gains(s)
    assert abs(G - Gi) < GAIN_CROSSCHECK_TOL
    assert abs(A - Ai) < 1e-14
    assert abs(M - Mi) < 1e-14
    assert abs(ww - wwi) < 1e-14
    assert abs(ind_dense_G(w) - Gi) < GAIN_CROSSCHECK_TOL
    K, R, h = 0.1, 0.05, 0.2
    c_pri = schedule_cost(G, A, M, ww, K, R, h, 4)
    from quantumlens._verify_independent import ind_cost

    c_ind = ind_cost(Gi, Ai, Mi, wwi, K, R, h, 4)
    assert abs(c_pri - c_ind) < 1e-14


def test_affine_rejection() -> None:
    """Non-identifiable (affine-in-index) vectors must raise."""
    # Exactly proportional to centered time after scaling into ± pattern fails
    # balance; use a pure affine float vector of length 4.
    affine = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float64)
    with pytest.raises(ValueError, match="affine|non-identifiable"):
        contrast_weights(affine)
    with pytest.raises(ValueError, match="affine|non-identifiable"):
        ind_weights(affine)


def test_sign_symmetry_complement() -> None:
    """Complementary schedules s and -s share gains/cost (same risk profile)."""
    for s in enumerate_balanced_schedules(4):
        G1, A1, M1, ww1, _ = schedule_gains(s)
        G2, A2, M2, ww2, _ = schedule_gains(-s)
        assert abs(G1 - G2) < 1e-14
        assert abs(A1 - A2) < 1e-14
        assert abs(M1 - M2) < 1e-14
        assert abs(ww1 - ww2) < 1e-14
        c1 = schedule_cost(G1, A1, M1, ww1, 0.2, 0.1, 0.2, 4)
        c2 = schedule_cost(G2, A2, M2, ww2, 0.2, 0.1, 0.2, 4)
        assert abs(c1 - c2) < 1e-14


def test_admissible_drift_witness_attains_bias() -> None:
    """Sign witness attains B = KG + RA under independent box constraints."""
    for s in enumerate_balanced_schedules(6):
        G, A, M, ww, w = schedule_gains(s)
        m = switch_mask(s)
        c = ind_curvature_coeffs(w)
        assert abs(float(np.abs(c).sum()) - G) < GAIN_CROSSCHECK_TOL
        for K in (0.0, 0.05, 1.0):
            for R in (0.0, 0.1, 0.8):
                B = K * G + R * A
                attained = ind_attaining_bias(w, c, m, K, R)
                assert abs(attained - B) < 1e-12


def test_unbalanced_schedule_rejected() -> None:
    with pytest.raises(ValueError):
        validate_binary_schedule(np.array([1.0, 1.0, 1.0, -1.0]))
