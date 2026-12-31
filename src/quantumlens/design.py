"""Joint design of stored schedules and estimator weights.

For every schedule and estimate cell, solve for the weights with the smallest
worst-case regret over the calibration neighbourhood. The resulting envelope has
the same shape as the V2 envelope, so the exact menu search applies unchanged.

A scenario ``(phi, tail, flicker)`` adds noise correlation, a second-sample
transient and a 1/f noise share. The last entry may be omitted when it is zero.
Passing several scenarios protects against all of them at once; the default is
the single V2 scenario. Oracles have one row per scenario.

Requires the ``robust`` extra.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Literal, Sequence

import numpy as np
from numpy.typing import NDArray

from quantumlens.estimators import contrast_weights
from quantumlens.menus import best_menu
from quantumlens.neighborhood import all_neighborhoods
from quantumlens.robust_weights import neighborhood_weights, weighted_costs
from quantumlens.schedules import enumerate_balanced_schedules

Float64Array = NDArray[np.float64]
Oracle = Literal["linear", "v2"]
Scenarios = Sequence[tuple[float, ...]]
V2_SCENARIO: Scenarios = ((0.0, 0.0),)


def scenario_corners(max_phi: float, max_tail: float, max_flicker: float = 0.0) -> Scenarios:
    """The V2 scenario plus the extremes of each departure from it.

    Correlated and 1/f noise are treated as alternatives, not combined.
    """
    noises = {(0.0, 0.0), (max_phi, 0.0), (0.0, max_flicker)}
    corners = sorted({(f, b, c) for f, c in noises for b in (0.0, max_tail)})
    return tuple(x if max_flicker else x[:2] for x in corners)


def _noise(scenario: tuple[float, ...]) -> dict[str, float]:
    return dict(zip(("phi", "tail", "flicker"), scenario))


@dataclass(frozen=True)
class Policy:
    """What to run and how to analyse it at each estimate cell."""

    regret: float
    menu: tuple[int, ...]
    chosen: tuple[int, ...]
    weights: Float64Array  # (cells, n)
    cell_regret: Float64Array


def _grid(kappa: Sequence[float], rho: Sequence[float]) -> tuple[Float64Array, Float64Array]:
    return (
        np.repeat(np.asarray(kappa, dtype=np.float64), len(rho)),
        np.tile(np.asarray(rho, dtype=np.float64), len(kappa)),
    )


def _oracle_costs(
    schedule: Float64Array, K: Float64Array, R: Float64Array, h: float, scenarios: Scenarios, kind: str
) -> Float64Array:
    """Cost of one schedule in every scenario and cell, with OLS or optimal weights."""
    if kind == "v2":
        w = contrast_weights(schedule)
        return np.stack(
            [weighted_costs(schedule, w, K, R, h, **_noise(x))[0] for x in scenarios]
        )
    one = np.ones(1)
    return np.array(
        [
            [
                1.0 + neighborhood_weights(schedule, one * k, one * r, one, h, *(one * v for v in x))[1]
                for k, r in zip(K, R)
            ]
            for x in scenarios
        ]
    )


def _solve(
    schedule: Float64Array,
    cells: list[int],
    K: Float64Array,
    R: Float64Array,
    oracle: Float64Array,
    h: float,
    scenarios: Scenarios,
) -> tuple[Float64Array, float, float]:
    count = len(scenarios)
    noise = np.repeat(np.array(scenarios, dtype=np.float64), len(cells), axis=0).T
    return neighborhood_weights(
        schedule,
        np.tile(K[cells], count),
        np.tile(R[cells], count),
        oracle[:, cells].ravel(),
        h,
        *noise,
    )


def _regrets(schedule: Float64Array, neighborhoods: list[list[int]], **kwargs) -> list[float]:
    return [_solve(schedule, cells, **kwargs)[1] for cells in neighborhoods]


def _map(pool: ProcessPoolExecutor | None, func, items) -> list:
    return list(map(func, items) if pool is None else pool.map(func, items, chunksize=8))


def oracle_costs(
    n: int,
    kappa: Sequence[float],
    rho: Sequence[float],
    dead_time: float,
    kind: Oracle = "linear",
    pool: ProcessPoolExecutor | None = None,
    scenarios: Scenarios = V2_SCENARIO,
) -> Float64Array:
    """Best cost per ``(scenario, cell)``: over OLS schedules (``v2``) or all linear estimators."""
    if kind not in ("linear", "v2"):
        raise ValueError(f"unknown oracle: {kind}")
    schedules = enumerate_balanced_schedules(n)
    K, R = _grid(kappa, rho)
    half = schedules[: len(schedules) // 2]  # swapping A and B leaves costs unchanged
    func = partial(_oracle_costs, K=K, R=R, h=dead_time, scenarios=scenarios, kind=kind)
    return np.array(_map(pool, func, half)).min(axis=0)


def design_envelope(
    n: int,
    kappa: Sequence[float],
    rho: Sequence[float],
    radius: int,
    dead_time: float,
    oracle: Float64Array,
    pool: ProcessPoolExecutor | None = None,
    scenarios: Scenarios = V2_SCENARIO,
) -> Float64Array:
    """``E[s, q]``: optimal worst-case regret of schedule ``s`` at estimate ``q``."""
    schedules = enumerate_balanced_schedules(n)
    K, R = _grid(kappa, rho)
    func = partial(
        _regrets,
        neighborhoods=all_neighborhoods(radius, len(kappa), len(rho)),
        K=K,
        R=R,
        oracle=oracle,
        h=dead_time,
        scenarios=scenarios,
    )
    half = np.array(_map(pool, func, schedules[: len(schedules) // 2]))
    return np.concatenate([half, half[::-1]])


def build_policy(
    envelope: Float64Array,
    menu_size: int,
    n: int,
    kappa: Sequence[float],
    rho: Sequence[float],
    radius: int,
    dead_time: float,
    oracle: Float64Array,
    scenarios: Scenarios = V2_SCENARIO,
) -> Policy:
    """Pick the optimal menu and the weights to use at every estimate cell."""
    schedules = enumerate_balanced_schedules(n)
    K, R = _grid(kappa, rho)
    menu = best_menu(envelope, menu_size).indices
    chosen = [menu[int(i)] for i in envelope[list(menu)].argmin(axis=0)]
    solved = [
        _solve(schedules[s], cells, K, R, oracle, dead_time, scenarios)
        for s, cells in zip(chosen, all_neighborhoods(radius, len(kappa), len(rho)))
    ]
    cell_regret = np.array([regret for _, regret, _ in solved])
    return Policy(
        regret=float(cell_regret.max()),
        menu=menu,
        chosen=tuple(chosen),
        weights=np.stack([w for w, _, _ in solved]),
        cell_regret=cell_regret,
    )
