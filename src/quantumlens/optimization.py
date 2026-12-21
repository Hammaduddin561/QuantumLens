"""Preset search objectives V1 / V2 / V∞.

Never allocates an S×S×P cube. Includes self-pairs. Deterministic left-first /
lexicographically-first ties. Optional profile grouping + Pareto pruning
accelerate the pair search without changing regret quantifier order
(per-cell oracle min → max over neighborhood — envelopes are inputs here).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from quantumlens.risk import fixed_schedule_objective, unrestricted_objective
from quantumlens.schedules import profile_representatives

Float64Array = NDArray[np.float64]

SearchMode = Literal["exact", "grouped", "grouped_pareto"]


@dataclass(frozen=True, slots=True)
class PairResult:
    value: float
    i: int
    j: int


@dataclass(frozen=True, slots=True)
class SearchResult:
    fixed: float
    fixed_index: int
    pair: PairResult
    unrestricted: float
    mode: str = "exact"
    candidates_searched: int = 0


class SearchLimitError(RuntimeError):
    """Raised when an exhaustive pair search would exceed the configured limit."""


def unordered_pair_count(n_schedules: int) -> int:
    """Number of unordered pairs including repeats: S(S+1)/2."""
    S = int(n_schedules)
    return S * (S + 1) // 2


def _stream_best_pair(
    envelope: Float64Array,
    *,
    original_indices: Float64Array | None = None,
    tie_tolerance: float = 1e-15,
) -> PairResult:
    """Exact ``min_{i<=j} max_q min(E[i,q], E[j,q])`` over the given rows.

    When ``original_indices`` is provided, returned ``(i,j)`` are mapped back to
    those global schedule indices, and ties prefer the lexicographically
    smallest original pair.
    """
    E = np.asarray(envelope, dtype=np.float64)
    if E.ndim != 2:
        raise ValueError("envelope must have shape (S, Q)")
    S = int(E.shape[0])
    if S == 0:
        raise ValueError("envelope has no schedules")

    if original_indices is None:
        orig = np.arange(S, dtype=np.int64)
    else:
        orig = np.asarray(original_indices, dtype=np.int64)
        if orig.shape != (S,):
            raise ValueError("original_indices must have shape (S,)")

    best = np.inf
    best_i, best_j = int(orig[0]), int(orig[0])
    for a in range(S):
        # score[b_rel] = max_q min(E[a,q], E[a+b_rel,q]); includes self-pair at 0.
        scores = np.minimum(E[a], E[a:]).max(axis=1)
        b_rel = int(np.argmin(scores))  # left-first within the row slice
        val = float(scores[b_rel])
        i = int(orig[a])
        j = int(orig[a + b_rel])
        if i > j:
            i, j = j, i
        if val < best - tie_tolerance or (
            abs(val - best) <= tie_tolerance and (i, j) < (best_i, best_j)
        ):
            best = val
            best_i, best_j = i, j
    return PairResult(value=float(best), i=best_i, j=best_j)


def pareto_front_indices(
    envelope: Float64Array,
    *,
    original_indices: Float64Array | None = None,
    tie_tolerance: float = 1e-15,
) -> Float64Array:
    """Indices of schedules not strictly dominated in envelope space.

    Schedule ``a`` dominates ``b`` if ``E[a] <= E[b]`` coordinate-wise and
    ``E[a] < E[b]`` somewhere. Dominated schedules are never required for
    optimal V1 / V2 / V∞ values. Among equal profiles, the left-most original
    index is retained by construction of the input order.
    """
    E = np.asarray(envelope, dtype=np.float64)
    S = int(E.shape[0])
    if original_indices is None:
        orig = np.arange(S, dtype=np.int64)
    else:
        orig = np.asarray(original_indices, dtype=np.int64)

    # Sort by sum so a candidate can only dominate later (larger-sum) rows.
    sums = E.sum(axis=1)
    order = np.argsort(sums, kind="mergesort")  # stable
    keep = np.ones(S, dtype=bool)
    for pos, a in enumerate(order):
        if not keep[a]:
            continue
        Ea = E[a]
        for b in order[pos + 1 :]:
            if not keep[b]:
                continue
            Eb = E[b]
            if np.all(Ea <= Eb + tie_tolerance) and np.any(Ea < Eb - tie_tolerance):
                keep[b] = False
    return orig[np.where(keep)[0]]


def reduce_envelope_candidates(
    envelope: Float64Array,
    *,
    mode: SearchMode = "grouped_pareto",
    profile_decimals: int = 11,
    tie_tolerance: float = 1e-15,
) -> tuple[Float64Array, Float64Array]:
    """Return ``(reduced_envelope, original_indices)`` for accelerated search."""
    E = np.asarray(envelope, dtype=np.float64)
    S = int(E.shape[0])
    idx = np.arange(S, dtype=np.int64)

    if mode == "exact":
        return E, idx

    reps = profile_representatives(E, decimals=profile_decimals)
    E_r = E[reps]
    if mode == "grouped":
        return E_r, reps

    if mode != "grouped_pareto":
        raise ValueError(f"unknown search mode: {mode}")

    # Pareto on grouped profiles; map survivors back through ``reps``.
    local_keep = pareto_front_indices(
        E_r,
        original_indices=np.arange(len(reps), dtype=np.int64),
        tie_tolerance=tie_tolerance,
    )
    kept_reps = reps[local_keep]
    return E[kept_reps], kept_reps


def best_two_preset(
    envelope: Float64Array,
    *,
    max_unordered_pairs: int | None = None,
    tie_tolerance: float = 1e-15,
    mode: SearchMode = "grouped",
    profile_decimals: int = 11,
) -> PairResult:
    """``V2 = min_{i<=j} max_q min(E[i,q], E[j,q])``.

    Default ``mode='grouped'``: round envelope rows (11 decimals), keep
    left-most profile representatives, then stream pairs. This matches the
    exact objective value and, on the V2 instance, the lexicographically first
    optimal pair. ``grouped_pareto`` further drops strictly dominated profiles
    (faster; value-safe; pair *identity* among optima may change).
    Use ``mode='exact'`` to force the full stream.
    """
    E = np.asarray(envelope, dtype=np.float64)
    if E.ndim != 2:
        raise ValueError("envelope must have shape (S, Q)")
    S_full = int(E.shape[0])
    n_pairs_full = unordered_pair_count(S_full)
    if max_unordered_pairs is not None and n_pairs_full > max_unordered_pairs:
        raise SearchLimitError(
            f"exhaustive pair search would evaluate {n_pairs_full} unordered pairs "
            f"(including self-pairs), exceeding max_unordered_pairs="
            f"{max_unordered_pairs}. Raise the limit knowingly or reduce n."
        )

    E_red, orig = reduce_envelope_candidates(
        E,
        mode=mode,
        profile_decimals=profile_decimals,
        tie_tolerance=tie_tolerance,
    )
    # Cap still applies to the *conceptual* full search; reduced search is a
    # correctness-preserving filter when mode != exact.
    return _stream_best_pair(
        E_red,
        original_indices=orig,
        tie_tolerance=tie_tolerance,
    )


def evaluate_objectives(
    envelope: Float64Array,
    *,
    max_unordered_pairs: int | None = None,
    tie_tolerance: float = 1e-15,
    mode: SearchMode = "grouped",
    profile_decimals: int = 11,
) -> SearchResult:
    """Compute fixed, two-preset, and unrestricted objectives on one envelope.

    V1 and V∞ are evaluated on the full envelope (quantifier order unchanged).
    V2 uses the selected acceleration ``mode`` (default ``grouped``).
    """
    E = np.asarray(envelope, dtype=np.float64)
    fixed_val, fixed_idx = fixed_schedule_objective(E)
    unrest = unrestricted_objective(E)
    E_red, orig = reduce_envelope_candidates(
        E,
        mode=mode,
        profile_decimals=profile_decimals,
        tie_tolerance=tie_tolerance,
    )
    if max_unordered_pairs is not None:
        n_pairs_full = unordered_pair_count(int(E.shape[0]))
        if n_pairs_full > max_unordered_pairs:
            raise SearchLimitError(
                f"exhaustive pair search would evaluate {n_pairs_full} unordered pairs "
                f"(including self-pairs), exceeding max_unordered_pairs="
                f"{max_unordered_pairs}. Raise the limit knowingly or reduce n."
            )
    pair = _stream_best_pair(
        E_red,
        original_indices=orig,
        tie_tolerance=tie_tolerance,
    )
    return SearchResult(
        fixed=fixed_val,
        fixed_index=fixed_idx,
        pair=pair,
        unrestricted=unrest,
        mode=mode,
        candidates_searched=int(E_red.shape[0]),
    )
