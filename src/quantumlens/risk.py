"""Relative regret envelopes and selector evaluation ."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray

Float64Array = NDArray[np.float64]


def relative_regret(cost: Float64Array) -> Float64Array:
    """Per-cell relative regret ``L[s,p] = C[s,p]/min_{s'} C[s',p] - 1``.

    The minimum is taken independently for each operating cell (column).
    Do not swap the per-cell min with a later max over neighborhoods.
    """
    C = np.asarray(cost, dtype=np.float64)
    if C.ndim != 2:
        raise ValueError("cost must be a 2-D array of shape (S, P)")
    oracle = C.min(axis=0)
    if np.any(oracle <= 0.0):
        raise ValueError("oracle costs must be strictly positive")
    return C / oracle - 1.0


def robust_envelope(regret: Float64Array, neighborhoods: list[list[int]]) -> Float64Array:
    """``E[s,q] = max_{p ∈ N(q)} L[s,p]`` for each estimate cell ``q``."""
    L = np.asarray(regret, dtype=np.float64)
    S, P = L.shape
    if len(neighborhoods) != P:
        raise ValueError(
            f"expected {P} neighborhoods (one per estimate cell); got {len(neighborhoods)}"
        )
    E = np.empty((S, P), dtype=np.float64)
    for q, neigh in enumerate(neighborhoods):
        if not neigh:
            raise ValueError(f"neighborhood for cell {q} is empty")
        E[:, q] = L[:, neigh].max(axis=1)
    return E


def fixed_schedule_objective(envelope: Float64Array) -> tuple[float, int]:
    """``min_s max_q E[s,q]`` with left-first (lowest index) ties."""
    E = np.asarray(envelope, dtype=np.float64)
    worst = E.max(axis=1)
    idx = int(np.argmin(worst))
    return float(worst[idx]), idx


def unrestricted_objective(envelope: Float64Array) -> float:
    """``max_q min_s E[s,q]`` lower bound with a full menu."""
    E = np.asarray(envelope, dtype=np.float64)
    return float(E.min(axis=0).max())


def menu_selector_regret(
    envelope_select: Float64Array,
    envelope_eval: Float64Array,
    menu_indices: Sequence[int],
    *,
    tie_tolerance: float = 1e-15,
) -> tuple[float, Float64Array]:
    """Cross menu/selector control: select on one envelope, evaluate on another.

    For each estimate ``q``, choose the left-most menu member minimizing
    ``envelope_select[:, q]`` (ties within ``tie_tolerance`` keep the earlier
    menu listing). Return the maximum evaluated envelope value and the
    per-cell selected schedule indices.
    """
    Es = np.asarray(envelope_select, dtype=np.float64)
    Ee = np.asarray(envelope_eval, dtype=np.float64)
    menu = list(int(i) for i in menu_indices)
    if not menu:
        raise ValueError("menu_indices must be non-empty")
    P = Es.shape[1]
    chosen = np.empty(P, dtype=np.int64)
    worst = -np.inf
    for q in range(P):
        scores = Es[menu, q]
        best = float(np.min(scores))
        pick = 0
        for k, sc in enumerate(scores):
            if float(sc) <= best + tie_tolerance:
                pick = k
                break
        s = menu[pick]
        chosen[q] = s
        val = float(Ee[s, q])
        if val > worst:
            worst = val
    return float(worst), chosen
