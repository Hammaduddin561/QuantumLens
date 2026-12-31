"""Minimax linear weights (needs the ``robust`` extra)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("clarabel")
pytest.importorskip("scipy")

from quantumlens.estimators import (
    batch_gains,
    centered_time,
    contrast_weights,
    cost_matrix,
    integration_matrix,
    switch_mask,
)
from quantumlens.menus import best_menu, menu_size_curve
from quantumlens.neighborhood import all_neighborhoods
from quantumlens.risk import robust_envelope
from quantumlens.robust_weights import (
    minimax_weights,
    reweighted_cost_table,
    reweighted_envelope,
    weighted_costs,
)
from quantumlens.schedules import enumerate_balanced_schedules, string_to_schedule


def _cost(s, w, k, r):
    return weighted_costs(s, w, np.array([k]), np.array([r]), 0.2)[:, 0]


def test_weights_are_feasible_and_locally_optimal() -> None:
    rng = np.random.default_rng(2)
    t = centered_time(12)
    for text in ("ABBAABBAABBA", "AABBBAAABBBA", "ABABABABABAB"):
        s = string_to_schedule(text)
        constraints = np.stack([np.ones(12), t, s])
        null = np.linalg.svd(constraints)[2][3:]
        for k, r in ((0.01, 0.0), (0.2, 0.4), (1.0, 0.8)):
            w, gap = minimax_weights(s, k, r, 0.2)
            np.testing.assert_allclose(constraints @ w, [0, 0, 1], atol=1e-7)
            assert gap < 1e-6
            best = _cost(s, w, k, r)[0]
            assert best <= _cost(s, contrast_weights(s), k, r)[0] + 1e-8
            # The problem is convex, so local optimality is global.
            for scale in (1e-3, 1e-2, 1e-1):
                nearby = w + scale * rng.normal(size=(200, 9)) @ null
                assert _cost(s, nearby, k, r).min() >= best - 1e-8


def test_no_disturbance_recovers_ols() -> None:
    s = string_to_schedule("AABBBAAABBBA")
    w, _ = minimax_weights(s, 0.0, 0.0, 0.2)
    np.testing.assert_allclose(w, contrast_weights(s), atol=1e-6)


def test_cost_table_small_instance() -> None:
    schedules = enumerate_balanced_schedules(6)
    kappa, rho = (0.1, 1.0), (0.0, 0.2, 0.8)
    C, gap = reweighted_cost_table(schedules, kappa, rho, 0.2)
    assert gap < 1e-6
    ols = cost_matrix(batch_gains(schedules), kappa, rho, 0.2, 6)
    np.testing.assert_allclose(C[:, -1], ols, rtol=1e-12)
    own = C[:, np.arange(6), np.arange(6)]
    np.testing.assert_allclose(own, C.min(axis=1), atol=1e-7)
    # The A/B symmetry used to halve the work: solve one mirrored schedule directly.
    w, _ = minimax_weights(schedules[-3], 1.0, 0.8, 0.2)
    assert _cost(schedules[-3], w, 1.0, 0.8)[0] == pytest.approx(C[-3, 5, 5], abs=1e-7)

    L = C / C.min(axis=(0, 1)) - 1
    neigh = all_neighborhoods(1, 2, 3)
    assert (reweighted_envelope(L, neigh) <= robust_envelope(L[:, -1], neigh)).all()
    with pytest.raises(ValueError, match="enumeration"):
        reweighted_cost_table(schedules[1:], kappa, rho, 0.2)


def test_reweighting_against_v2_yardstick(cfg) -> None:
    """At h=0.2, r=1 on the V2 oracle, one reweighted schedule beats the best
    OLS pair, but not the full OLS menu."""
    schedules = enumerate_balanced_schedules(12)
    kappa, rho = cfg.grid.kappa, cfg.grid.rho
    K, R = np.repeat(kappa, len(rho)), np.tile(rho, len(kappa))
    ols = cost_matrix(batch_gains(schedules), kappa, rho, 0.2, 12)
    oracle = ols.min(axis=0)
    s = string_to_schedule("ABBABBAAABBA")
    W = np.stack([minimax_weights(s, k, r, 0.2)[0] for k, r in zip(K, R)])
    L = weighted_costs(s, W, K, R, 0.2)[None] / oracle - 1
    neigh = all_neighborhoods(1, len(kappa), len(rho))
    one = best_menu(reweighted_envelope(L, neigh), 1).value
    curve = menu_size_curve(robust_envelope(ols / oracle - 1, neigh))
    assert one == pytest.approx(0.2038, abs=1e-4)
    assert curve[-1].value < one < curve[1].value


def test_cost_matches_simulated_rmse() -> None:
    """Simulate readings with worst-case drift and transients, then estimate."""
    rng = np.random.default_rng(3)
    s, k, r, h, n = string_to_schedule("ABBAABABBAAB"), 0.2, 0.4, 0.2, 12
    m = switch_mask(s)
    H = integration_matrix(n)
    noise_sd = 1.0 / np.sqrt(1.0 - h * m.sum() / n)
    truth, offset, slope = 0.7, 5.0, -3.0
    for w in (contrast_weights(s), minimax_weights(s, k, r, h)[0]):
        drift = offset + slope * centered_time(n) + H @ (k * np.sign(H.T @ w))
        clean = truth * s + drift + r * m * np.sign(w)
        readings = clean + noise_sd * rng.normal(size=(200_000, n))
        rmse = np.sqrt(np.mean((readings @ w - truth) ** 2))
        assert rmse == pytest.approx(_cost(s, w, k, r)[0], rel=0.01)
