"""Joint schedule and weight design (needs the ``robust`` extra)."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

pytest.importorskip("clarabel")
pytest.importorskip("scipy")

from quantumlens.cli import main
from quantumlens.design import build_policy, design_envelope, oracle_costs, scenario_corners
from quantumlens.estimators import centered_time
from quantumlens.menus import menu_value
from quantumlens.neighborhood import all_neighborhoods
from quantumlens.robust_weights import (
    minimax_weights,
    neighborhood_weights,
    reweighted_cost_table,
    reweighted_envelope,
    weighted_costs,
)
from quantumlens.schedules import enumerate_balanced_schedules, string_to_schedule

KAPPA, RHO, H, N = (0.1, 0.4, 1.0), (0.0, 0.2, 0.8), 0.2, 6
NEIGH = all_neighborhoods(1, 3, 3)


@pytest.fixture(scope="module")
def table():
    return reweighted_cost_table(enumerate_balanced_schedules(N), KAPPA, RHO, H)[0]


def test_single_point_matches_minimax_weights() -> None:
    s = string_to_schedule("AABBBAAABBBA")
    k, r = np.array([0.2]), np.array([0.4])
    direct = weighted_costs(s, minimax_weights(s, 0.2, 0.4, H)[0], k, r, H)[0]
    _, regret, gap = neighborhood_weights(s, k, r, direct, H)
    assert abs(regret) < 1e-6
    assert gap < 1e-6


def test_oracles_match_table(table) -> None:
    linear = oracle_costs(N, KAPPA, RHO, H, "linear")
    v2 = oracle_costs(N, KAPPA, RHO, H, "v2")
    np.testing.assert_allclose(linear[0], table.min(axis=(0, 1)), rtol=1e-7)
    np.testing.assert_allclose(v2[0], table[:, -1].min(axis=0), rtol=1e-12)
    with pytest.raises(ValueError, match="oracle"):
        oracle_costs(N, KAPPA, RHO, H, "other")


def test_envelope_is_optimal_and_mirrored(table) -> None:
    schedules = enumerate_balanced_schedules(N)
    oracle = table.min(axis=(0, 1))
    E = design_envelope(N, KAPPA, RHO, 1, H, oracle[None])
    # Freely optimized weights can only improve on the tabulated candidates.
    assert (E <= reweighted_envelope(table / oracle - 1, NEIGH) + 1e-6).all()
    # The mirrored half is copied; solve one of its entries directly.
    cells = NEIGH[4]
    K, R = np.repeat(KAPPA, 3), np.tile(RHO, 3)
    direct = neighborhood_weights(schedules[-2], K[cells], R[cells], oracle[cells], H)[1]
    assert E[-2, 4] == pytest.approx(direct, abs=1e-6)


def test_neighborhood_weights_locally_optimal() -> None:
    rng = np.random.default_rng(4)
    s = string_to_schedule("ABBAABBAABBA")
    k, r, oracle = np.array([0.1, 0.5, 1.0]), np.array([0.1, 0.8, 0.0]), np.array([0.5, 1.0, 0.8])
    w, regret, _ = neighborhood_weights(s, k, r, oracle, H)
    null = np.linalg.svd(np.stack([np.ones(12), centered_time(12), s]))[2][3:]
    for scale in (1e-3, 1e-2, 1e-1):
        nearby = w + scale * rng.normal(size=(300, 9)) @ null
        ratios = (weighted_costs(s, nearby, k, r, H) / oracle).max(axis=1) - 1
        assert ratios.min() >= regret - 1e-7


def test_policy_attains_reported_regret(table) -> None:
    schedules = enumerate_balanced_schedules(N)
    oracle = table.min(axis=(0, 1))
    E = design_envelope(N, KAPPA, RHO, 1, H, oracle[None])
    policy = build_policy(E, 2, N, KAPPA, RHO, 1, H, oracle[None])
    assert policy.regret == pytest.approx(menu_value(E, policy.menu), abs=1e-6)
    assert set(policy.chosen) <= set(policy.menu)
    K, R = np.repeat(KAPPA, 3), np.tile(RHO, 3)
    for q, s in enumerate(policy.chosen):
        cost = weighted_costs(schedules[s], policy.weights[q], K, R, H)[0]
        assert (cost / oracle - 1)[NEIGH[q]].max() <= policy.regret + 1e-12


def test_design_cli(tmp_path, cfg) -> None:
    text = cfg.source_path.read_text(encoding="utf-8")
    for old, new in (
        ("n = 12", "n = 6"),
        ('"ABBAABBAABBA"', '"ABBAAB"'),
        ('["AABBBBAAAABB", "ABAABBAABBAB"]', '["ABBAAB", "AABBAB"]'),
        ('["AABBBAAABBBA", "ABBAABABBAAB"]', '["ABBAAB", "AABBAB"]'),
    ):
        assert old in text
        text = text.replace(old, new, 1)
    config = tmp_path / "small.toml"
    config.write_text(text, encoding="utf-8")
    assert main(["design", "--config", str(config), "--out", str(tmp_path / "o")]) == 0
    summary = json.loads((tmp_path / "o" / "summary.json").read_text(encoding="utf-8"))
    with (tmp_path / "o" / "design_policy.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 42
    assert {r["schedule"] for r in rows} <= set(summary["menu"])
    worst = max(float(r["worst_relative_regret"]) for r in rows)
    assert worst == pytest.approx(summary["worst_relative_regret"])
    for r in rows:
        w = np.array([float(r[f"w{i}"]) for i in range(6)])
        assert w @ string_to_schedule(r["schedule"]) == pytest.approx(1.0, abs=1e-6)
        assert abs(w.sum()) < 1e-6


def test_hardened_policy_covers_scenarios() -> None:
    schedules = enumerate_balanced_schedules(N)
    corners = scenario_corners(0.6, 0.5, 1.0)
    assert corners[0] == (0.0, 0.0, 0.0) and len(corners) == 6
    assert scenario_corners(0.0, 0.0) == ((0.0, 0.0),)
    oracle = oracle_costs(N, KAPPA, RHO, H, "v2", scenarios=corners)
    E = design_envelope(N, KAPPA, RHO, 1, H, oracle, scenarios=corners)
    policy = build_policy(E, 2, N, KAPPA, RHO, 1, H, oracle, corners)
    # Protecting against more can never lower the guaranteed regret.
    assert (E >= design_envelope(N, KAPPA, RHO, 1, H, oracle[:1]) - 1e-6).all()
    K, R = np.repeat(KAPPA, 3), np.tile(RHO, 3)
    for (phi, tail, flicker), best in zip(corners, oracle):
        for q, s in enumerate(policy.chosen):
            cost = weighted_costs(
                schedules[s], policy.weights[q], K, R, H, phi=phi, tail=tail, flicker=flicker
            )[0]
            assert (cost / best - 1)[NEIGH[q]].max() <= policy.regret + 1e-12


def test_scenario_cost_matches_simulation() -> None:
    """Correlated noise and a two-sample transient, simulated directly."""
    rng = np.random.default_rng(5)
    s, phi, tail, r = string_to_schedule("ABBAABABBAAB"), 0.6, 0.5, 0.4
    one = np.ones(1)
    w, _, _ = neighborhood_weights(s, 0 * one, r * one, one, H, phi * one, tail * one)
    noise = np.empty((200_000, 12))
    noise[:, 0] = rng.normal(size=len(noise))
    for i in range(1, 12):
        noise[:, i] = phi * noise[:, i - 1] + np.sqrt(1 - phi**2) * rng.normal(size=len(noise))
    switched = np.r_[0.0, s[1:] != s[:-1]]
    transient = r * (switched + tail * np.r_[0.0, switched[:-1]]) * np.sign(w)
    sd = 1 / np.sqrt(1 - H * switched.sum() / 12)
    rmse = np.sqrt(np.mean(((transient + sd * noise) @ w) ** 2))
    cost = weighted_costs(s, w, 0 * one, r * one, H, phi=phi, tail=tail)[0, 0]
    assert rmse == pytest.approx(cost, rel=0.01)
