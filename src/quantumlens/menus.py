"""Exact optimal menus of any size: ``V_m = min_{|M|<=m} max_q min_{s in M} E[s,q]``.

``V_1`` is the best fixed schedule, ``V_2`` the two-preset objective, and
``V_m`` falls to the unrestricted floor ``V_inf`` once the menu is large enough.

A menu achieves regret ``t`` iff every estimate cell ``q`` is covered by some
member with ``E[s,q] <= t``. The optimum is therefore one of the entries of
``E``, found by bisection, with an exact set-cover search at each threshold.
No menus are enumerated, so cost does not grow like ``S**m``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Float64Array = NDArray[np.float64]

# Absorbs roundoff between schedules that are equal by symmetry (~1e-16).
COVER_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class MenuResult:
    """An optimal menu; ``indices`` may hold fewer than the allowed presets."""

    value: float
    indices: tuple[int, ...]


def menu_value(envelope: Float64Array, indices: tuple[int, ...]) -> float:
    """Worst-case regret of a menu under the robust selector."""
    return float(envelope[list(indices)].min(axis=0).max())


def _maximal_coverage(covered: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """``(cell bitmask, schedule index)`` for each inclusion-maximal coverage set."""
    first: dict[int, int] = {}
    for s, row in enumerate(np.packbits(covered, axis=1, bitorder="little")):
        first.setdefault(int.from_bytes(row.tobytes(), "little"), s)
    kept: list[tuple[int, int]] = []
    for mask, s in sorted(first.items(), key=lambda kv: (-kv[0].bit_count(), kv[1])):
        if mask and not any(mask & ~big == 0 for big, _ in kept):
            kept.append((mask, s))
    return kept


def _find_cover(envelope: Float64Array, threshold: float, size: int) -> tuple[int, ...] | None:
    """A menu of at most ``size`` schedules with regret <= threshold, or ``None``."""
    covered = envelope <= threshold + COVER_TOLERANCE
    if not covered.any(axis=0).all():
        return None
    sets = _maximal_coverage(covered)
    n_cells = envelope.shape[1]
    by_cell = [[item for item in sets if item[0] >> q & 1] for q in range(n_cells)]
    # Branching on the hardest cells first keeps the tree small.
    cells = sorted(range(n_cells), key=lambda q: len(by_cell[q]))
    failed: dict[int, int] = {}  # uncovered cells -> largest budget known to fail

    def search(uncovered: int, budget: int) -> tuple[int, ...] | None:
        if not uncovered:
            return ()
        if failed.get(uncovered, 0) >= budget:
            return None
        cell = next(q for q in cells if uncovered >> q & 1)
        for mask, s in by_cell[cell]:
            rest = search(uncovered & ~mask, budget - 1)
            if rest is not None:
                return (s, *rest)
        failed[uncovered] = budget
        return None

    found = search((1 << n_cells) - 1, size)
    return None if found is None else tuple(sorted(found))


def best_menu(envelope: Float64Array, size: int) -> MenuResult:
    """Exact optimal menu with at most ``size`` presets.

    The value is optimal to within ``COVER_TOLERANCE``. The result is
    deterministic, but other menus may attain the same value.
    """
    E = np.asarray(envelope, dtype=np.float64)
    if E.ndim != 2 or 0 in E.shape:
        raise ValueError("envelope must be non-empty with shape (S, Q)")
    if not np.isfinite(E).all():
        raise ValueError("envelope entries must be finite")
    if size < 1:
        raise ValueError(f"menu size must be at least 1; got {size}")

    floor = E.min(axis=0).max()
    fixed = E.max(axis=1).min()
    thresholds = np.unique(E[(E >= floor) & (E <= fixed)])
    lo, hi = 0, len(thresholds) - 1
    best = (int(E.max(axis=1).argmin()),)  # always feasible at ``fixed``
    while lo < hi:
        mid = (lo + hi) // 2
        found = _find_cover(E, float(thresholds[mid]), size)
        if found is None:
            lo = mid + 1
        else:
            best, hi = found, mid
    return MenuResult(value=menu_value(E, best), indices=best)


def menu_size_curve(envelope: Float64Array, max_size: int | None = None) -> list[MenuResult]:
    """Optimal menus for sizes 1, 2, ... until the floor or ``max_size``.

    If the curve ends at the floor, its length is the smallest menu size that
    matches storing every schedule.
    """
    if max_size is not None and max_size < 1:
        raise ValueError(f"max_size must be at least 1; got {max_size}")
    floor = float(np.asarray(envelope).min(axis=0).max())
    curve: list[MenuResult] = []
    while max_size is None or len(curve) < max_size:
        curve.append(best_menu(envelope, len(curve) + 1))
        if curve[-1].value <= floor + COVER_TOLERANCE:
            break
    return curve
