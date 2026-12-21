"""Contrast weights, curvature/transient gains, and schedule cost ."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Float64Array = NDArray[np.float64]


def centered_time(n: int) -> Float64Array:
    """Centered sample index vector ``t`` of length ``n``."""
    if n < 4 or n % 2 != 0:
        raise ValueError(f"n must be even and >= 4; got {n}")
    return np.arange(n, dtype=np.float64) - (n - 1) / 2.0


def switch_mask(schedule: Float64Array) -> Float64Array:
    """Indicator ``m`` with ``m[0]=0`` and ``m[i]=1`` on a channel change."""
    s = np.asarray(schedule, dtype=np.float64)
    m = np.zeros(s.shape[0], dtype=np.float64)
    m[1:] = (s[1:] != s[:-1]).astype(np.float64)
    return m


def integration_matrix(n: int) -> Float64Array:
    """Discrete double-integration matrix ``H`` of shape ``(n, n-2)``.

    Contract (interface-contracts.md §4): ``H[i,j] = max(i-(j+1), 0)`` for
    ``j = 0, …, n-3`` (equivalently ``H[i,k] = max(i-k, 0)`` on sites
    ``k = 1, …, n-2``). Then ``G = ||wᵀ H||_1``.
    """
    if n < 4 or n % 2 != 0:
        raise ValueError(f"n must be even and >= 4; got {n}")
    cols = [
        np.array([max(i - (j + 1), 0) for i in range(n)], dtype=np.float64)
        for j in range(n - 2)
    ]
    return np.stack(cols, axis=1)


def contrast_weights(schedule: Float64Array) -> Float64Array:
    """OLS contrast weights ``w`` for a balanced binary schedule.

    With centered time ``t``::

        z = s - t (tᵀs)/(tᵀt)
        w = z / (sᵀz)

    Properties: ``1ᵀw = 0``, ``tᵀw = 0``, ``sᵀw = 1``.
    A balanced binary sequence of length ≥ 4 is never affine in the index,
    so ``z`` is nonzero.
    """
    s = np.asarray(schedule, dtype=np.float64)
    n = int(s.shape[0])
    t = centered_time(n)
    tt = float(t @ t)
    if tt <= 0.0:
        raise ValueError("degenerate centered time vector")
    z = s - t * (float(t @ s) / tt)
    denom = float(s @ z)
    if abs(denom) < 1e-15:
        raise ValueError(
            "schedule is affine in the sample index (non-identifiable contrast)"
        )
    return z / denom


def schedule_gains(schedule: Float64Array) -> tuple[float, float, float, float, Float64Array]:
    """Return ``(G, A, M, ||w||², w)`` for one schedule.

    - ``G = Σ |wᵀH|`` curvature gain
    - ``A = Σ m[i] |w[i]|`` transient gain
    - ``M = Σ m`` switch count
    """
    s = np.asarray(schedule, dtype=np.float64)
    n = int(s.shape[0])
    w = contrast_weights(s)
    m = switch_mask(s)
    H = integration_matrix(n)
    G = float(np.abs(H.T @ w).sum())
    A = float((m * np.abs(w)).sum())
    M = float(m.sum())
    ww = float(w @ w)
    return G, A, M, ww, w


def schedule_cost(
    G: float,
    A: float,
    M: float,
    ww: float,
    kappa: float,
    rho: float,
    dead_time: float,
    n: int,
) -> float:
    """Worst-case RMSE cost ``C(s,K,R) = sqrt(B² + (wᵀw)/(1 - hM/n))``."""
    if n <= 0:
        raise ValueError("n must be positive")
    if dead_time * M >= n:
        raise ValueError(
            f"noise denominator non-positive: dead_time*M={dead_time * M} >= n={n}"
        )
    if kappa < 0.0 or rho < 0.0 or dead_time < 0.0:
        raise ValueError("kappa, rho, and dead_time must be nonnegative")
    bias = kappa * G + rho * A
    return float(np.sqrt(bias * bias + ww / (1.0 - dead_time * M / n)))


def cost_from_schedule(
    schedule: Float64Array,
    kappa: float,
    rho: float,
    dead_time: float,
) -> float:
    """Convenience: gains then cost for a single ``(schedule, K, R, h)``."""
    G, A, M, ww, _ = schedule_gains(schedule)
    return schedule_cost(G, A, M, ww, kappa, rho, dead_time, int(schedule.shape[0]))


def batch_gains(schedules: Float64Array) -> Float64Array:
    """Compute gain table of shape ``(S, 4)`` with columns ``G, A, M, ||w||²``."""
    S = int(schedules.shape[0])
    out = np.empty((S, 4), dtype=np.float64)
    for i in range(S):
        G, A, M, ww, _ = schedule_gains(schedules[i])
        out[i] = (G, A, M, ww)
    return out


def cost_matrix(
    gains: Float64Array,
    kappa: Float64Array,
    rho: Float64Array,
    dead_time: float,
    n: int,
) -> Float64Array:
    """Build ``C[s, p]`` over the Cartesian ``kappa × rho`` grid (row-major in rho).

    Never materializes an ``S × S × P`` cube.
    """
    K = np.asarray(kappa, dtype=np.float64)
    R = np.asarray(rho, dtype=np.float64)
    S = int(gains.shape[0])
    P = int(K.shape[0] * R.shape[0])
    C = np.empty((S, P), dtype=np.float64)
    p = 0
    for k in K:
        for r in R:
            for i in range(S):
                G, A, M, ww = gains[i]
                C[i, p] = schedule_cost(float(G), float(A), float(M), float(ww), float(k), float(r), dead_time, n)
            p += 1
    return C
