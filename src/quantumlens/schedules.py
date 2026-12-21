"""Balanced schedule enumeration and encoding.

Normative contracts: interface-contracts.md §2.
Lexicographic unique balanced ±1 schedules for even ``n >= 4``.
"""

from __future__ import annotations

import itertools
from typing import Iterable, Mapping

import numpy as np
from numpy.typing import NDArray

Float64Array = NDArray[np.float64]


def validate_binary_schedule(
    schedule: Float64Array | Iterable[float],
    *,
    n: int | None = None,
) -> Float64Array:
    """Validate a ±1 balanced schedule; return a float64 contiguous copy."""
    s = np.asarray(
        list(schedule) if not isinstance(schedule, np.ndarray) else schedule,
        dtype=np.float64,
    )
    if s.ndim != 1:
        raise ValueError("schedule must be 1-D")
    length = int(s.shape[0])
    if n is not None and length != n:
        raise ValueError(f"schedule length {length} != n={n}")
    if length < 4 or length % 2 != 0:
        raise ValueError(f"schedule length must be even and >= 4; got {length}")
    uniq = set(np.unique(s).tolist())
    if uniq != {1.0, -1.0}:
        raise ValueError(f"schedule must take values in {{+1,-1}}; got {sorted(uniq)}")
    if int(np.sum(s == 1.0)) != length // 2:
        raise ValueError("schedule must be balanced (equal +1 and -1 counts)")
    return np.ascontiguousarray(s)


def schedule_to_string(schedule: Float64Array) -> str:
    """Encode ``+1 → A``, ``-1 → B``."""
    s = validate_binary_schedule(schedule)
    return "".join("A" if x > 0 else "B" for x in s)


def string_to_schedule(text: str) -> Float64Array:
    """Decode ``A → +1``, ``B → -1`` with balance validation."""
    if not text or set(text) - {"A", "B"}:
        raise ValueError("schedule string must contain only A and B")
    if set(text) != {"A", "B"}:
        raise ValueError("schedule string must contain both A and B")
    s = np.array([1.0 if c == "A" else -1.0 for c in text], dtype=np.float64)
    return validate_binary_schedule(s)


def switch_mask(schedule: Float64Array) -> Float64Array:
    """Channel-change indicator ``m`` with ``m[0]=0`` ."""
    s = validate_binary_schedule(schedule)
    m = np.zeros(s.shape[0], dtype=np.float64)
    m[1:] = (s[1:] != s[:-1]).astype(np.float64)
    return m


def n_balanced(n: int) -> int:
    """``C(n, n/2)`` schedule count."""
    if n < 4 or n % 2 != 0:
        raise ValueError(f"n must be even and >= 4; got {n}")
    half = n // 2
    num = 1
    for k in range(half):
        num = num * (n - k) // (k + 1)
    return int(num)


def enumerate_balanced_schedules(n: int) -> Float64Array:
    """Enumerate all balanced ±1 schedules of even length ``n`` in lex order.

    Order matches lexicographic A/B strings with ``A=+1`` before ``B=-1``:
    ``itertools.combinations`` places ``+1`` at increasing index tuples, which
    is equivalent to lex order of the ±1 tuples under ``+1 > -1`` when writing
    A before B. Count is ``C(n, n/2)`` (924 for ``n=12``). Preallocates the
    output array — no per-row Python list growth.
    """
    if n < 4 or n % 2 != 0:
        raise ValueError(f"n must be even and >= 4; got {n}")
    half = n // 2
    count = n_balanced(n)
    out = np.empty((count, n), dtype=np.float64)
    for row, idxs in enumerate(itertools.combinations(range(n), half)):
        out[row] = -1.0
        out[row, list(idxs)] = 1.0
    return out


def schedule_index_map(schedules: Float64Array) -> dict[bytes, int]:
    """Map contiguous float64 row bytes → first (lex) index for O(1) lookup."""
    S = int(schedules.shape[0])
    mapping: dict[bytes, int] = {}
    for i in range(S):
        key = np.ascontiguousarray(schedules[i], dtype=np.float64).tobytes()
        # First occurrence wins (enumeration is already lex-unique).
        mapping.setdefault(key, i)
    return mapping


def find_schedule_index(
    schedules: Float64Array,
    target: Float64Array | str,
    *,
    index_map: Mapping[bytes, int] | None = None,
) -> int:
    """Return the index of ``target`` in ``schedules`` or raise ``ValueError``."""
    if isinstance(target, str):
        needle = string_to_schedule(target)
    else:
        needle = validate_binary_schedule(target)
    key = np.ascontiguousarray(needle, dtype=np.float64).tobytes()
    if index_map is not None:
        if key not in index_map:
            raise ValueError(f"schedule not found: {schedule_to_string(needle)}")
        return int(index_map[key])
    for i, row in enumerate(schedules):
        if np.array_equal(row, needle):
            return i
    raise ValueError(f"schedule not found: {schedule_to_string(needle)}")


def profile_representatives(
    profiles: Float64Array,
    *,
    decimals: int = 11,
) -> Float64Array:
    """First-index representatives of rows after rounding to ``decimals``.

    Used to accelerate pair search without changing objectives beyond the
    interface-contracts.md profile-rounding tolerance (1e-8 on V1/V2).
    Left-most original index is kept for each rounded profile key.
    """
    P = np.asarray(profiles, dtype=np.float64)
    if P.ndim != 2:
        raise ValueError("profiles must be 2-D (S, Q)")
    if decimals < 0:
        raise ValueError("decimals must be nonnegative")
    rounded = np.round(P, decimals=decimals)
    seen: dict[bytes, int] = {}
    reps: list[int] = []
    for i in range(P.shape[0]):
        key = rounded[i].tobytes()
        if key not in seen:
            seen[key] = i
            reps.append(i)
    return np.asarray(reps, dtype=np.int64)
