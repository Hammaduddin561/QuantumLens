"""Calibration-uncertainty models beyond the V2 worst case over grid cells.

``cvar_envelope`` replaces the neighbourhood maximum with a tail average.
``continuous_menu_regret`` lets the true ``(kappa, rho)`` lie anywhere in the
box spanned by the neighbourhood, not only on grid nodes.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from quantumlens.neighborhood import cell_coords

Float64Array = NDArray[np.float64]


def cvar_envelope(
    regret: Float64Array, neighborhoods: list[list[int]], alpha: float
) -> Float64Array:
    """CVaR of regret when the true cell is uniform on each neighbourhood.

    ``alpha=0`` is the mean and ``alpha=1`` the V2 maximum. In between, the value
    is the worst expected regret over all distributions whose density relative to
    uniform is at most ``1/(1-alpha)``, so it is distributionally robust.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must lie in [0, 1]; got {alpha}")
    L = np.asarray(regret, dtype=np.float64)
    E = np.empty((L.shape[0], len(neighborhoods)), dtype=np.float64)
    for q, cells in enumerate(neighborhoods):
        worst_first = -np.sort(-L[:, cells], axis=1)
        size = len(cells)
        # Largest probability the adversary may place on a single cell.
        cap = 1.0 / max(size * (1.0 - alpha), 1.0)
        mass = np.clip(1.0 - cap * np.arange(size), 0.0, cap)
        E[:, q] = worst_first @ mass
    return E


def cost_at(
    gains: Float64Array, kappa: Float64Array, rho: Float64Array, dead_time: float, n: int
) -> Float64Array:
    """Cost of every schedule at paired points ``(kappa[i], rho[i])``: shape ``(S, len)``."""
    G, A, M, ww = np.asarray(gains, dtype=np.float64).T[:, :, None]
    return np.sqrt((kappa * G + rho * A) ** 2 + ww / (1.0 - dead_time * M / n))


def continuous_regret_bounds(
    gains: Float64Array,
    index: int,
    kappa_box: tuple[float, float],
    rho_box: tuple[float, float],
    dead_time: float,
    n: int,
    *,
    tol: float = 1e-4,
    max_tiles: int = 200_000,
) -> tuple[float, float]:
    """Certified ``(lower, upper)`` bounds on one schedule's regret over a box.

    Every cost is nondecreasing in ``kappa`` and ``rho``. On a tile, regret is
    therefore at most (cost at the upper corner) / (oracle at the lower corner) - 1.
    Tiles that could still beat the best evaluated point are split until the
    bounds agree to ``tol``.
    """
    lo = np.array([[kappa_box[0], rho_box[0]]], dtype=np.float64)
    hi = np.array([[kappa_box[1], rho_box[1]]], dtype=np.float64)
    if np.any(hi < lo) or np.any(lo < 0.0):
        raise ValueError("boxes must be nonnegative and ordered")

    def costs(points: Float64Array) -> tuple[Float64Array, Float64Array]:
        C = cost_at(gains, points[:, 0], points[:, 1], dead_time, n)
        return C[index], C.min(axis=0)

    lower = -np.inf
    while True:
        at_lo, oracle_lo = costs(lo)
        at_hi, oracle_hi = costs(hi)
        lower = max(lower, float((at_lo / oracle_lo).max()), float((at_hi / oracle_hi).max()))
        bound = at_hi / oracle_lo
        active = bound > lower + tol
        if not active.any():
            return lower - 1.0, max(lower + tol, lower) - 1.0
        lo, hi = lo[active], hi[active]
        if 4 * len(lo) > max_tiles:
            return lower - 1.0, float(bound.max()) - 1.0
        mid = (lo + hi) / 2.0
        corners = [
            (np.where(upper, mid, lo), np.where(upper, hi, mid))
            for upper in ([False, False], [False, True], [True, False], [True, True])
        ]
        lo = np.concatenate([c[0] for c in corners])
        hi = np.concatenate([c[1] for c in corners])


def continuous_menu_regret(
    gains: Float64Array,
    chosen: Sequence[int],
    kappa: Sequence[float],
    rho: Sequence[float],
    radius: int,
    dead_time: float,
    n: int,
    *,
    tol: float = 1e-4,
) -> tuple[float, float]:
    """Bounds on worst-case regret when ``chosen[q]`` runs at each estimate cell ``q``."""
    bounds = []
    for q, schedule in enumerate(chosen):
        ik, ir = cell_coords(q, len(rho))
        k_box = kappa[max(0, ik - radius)], kappa[min(len(kappa) - 1, ik + radius)]
        r_box = rho[max(0, ir - radius)], rho[min(len(rho) - 1, ir + radius)]
        bounds.append(
            continuous_regret_bounds(gains, int(schedule), k_box, r_box, dead_time, n, tol=tol)
        )
    return max(b[0] for b in bounds), max(b[1] for b in bounds)
