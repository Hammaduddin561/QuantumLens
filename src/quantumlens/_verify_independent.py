"""Independent numerical verifier for QuantumLens V2.

Re-implements the study equations from scratch for
cross-checks. Does **not** import ``quantumlens.risk`` (or production envelope
helpers). Uses a tail-sum curvature gain that is algebraically equivalent to
the dense ``H`` form, providing an independent computational path.

Intended for tests and offline audits only — not used by the CLI path.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Float64Array = NDArray[np.float64]

# Acceptance reference values (raw ratios at h=0.2). Tests compare computed
# values to these constants; production code must not hardcode them as outputs.
REFERENCE_H02_FIXED = 0.4785762968434992
REFERENCE_H02_EXACT_PAIR = 0.12057316124540662
REFERENCE_H02_BOUNDED_PAIR = 0.2650237532303543
REFERENCE_H02_NAIVE_P_POINT_R1 = 0.905898465155844
OBJECTIVE_TOL = 1e-8
IDENTITY_TOL = 1e-12
GAIN_CROSSCHECK_TOL = 1e-14

DEFAULT_KAPPA = (0.01, 0.05, 0.1, 0.2, 0.5, 1.0)
DEFAULT_RHO = (0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8)


def ind_centered_time(n: int) -> Float64Array:
    return np.arange(n, dtype=np.float64) - (n - 1) / 2.0


def ind_enumerate_balanced(n: int) -> Float64Array:
    """Lexicographic balanced ±1 schedules (A=+1 placed via combinations)."""
    if n < 4 or n % 2 != 0:
        raise ValueError(f"n must be even and >= 4; got {n}")
    half = n // 2
    rows = []
    for idxs in itertools.combinations(range(n), half):
        s = -np.ones(n, dtype=np.float64)
        s[list(idxs)] = 1.0
        rows.append(s)
    return np.stack(rows, axis=0)


def ind_string_to_schedule(text: str) -> Float64Array:
    if set(text) - {"A", "B"} or set(text) != {"A", "B"}:
        raise ValueError("schedule must use both A and B only")
    s = np.array([1.0 if c == "A" else -1.0 for c in text], dtype=np.float64)
    if int(np.sum(s == 1.0)) != len(text) // 2:
        raise ValueError("unbalanced schedule string")
    return s


def ind_schedule_to_string(schedule: Float64Array) -> str:
    return "".join("A" if x > 0 else "B" for x in schedule)


def ind_switch_mask(s: Float64Array) -> Float64Array:
    m = np.zeros(s.shape[0], dtype=np.float64)
    m[1:] = (s[1:] != s[:-1]).astype(np.float64)
    return m


def ind_weights(s: Float64Array) -> Float64Array:
    s = np.asarray(s, dtype=np.float64)
    n = int(s.shape[0])
    t = ind_centered_time(n)
    tt = float(t @ t)
    if tt <= 0.0:
        raise ValueError("degenerate time")
    z = s - t * (float(t @ s) / tt)
    denom = float(s @ z)
    if abs(denom) < 1e-15:
        raise ValueError("affine / non-identifiable schedule")
    return z / denom


def ind_curvature_coeffs(w: Float64Array) -> Float64Array:
    """``c_k = sum_{i=k+1}^{n-1} (i-k) w[i]`` for ``k = 1..n-2`` (1-based)."""
    w = np.asarray(w, dtype=np.float64)
    n = int(w.shape[0])
    coeffs = np.empty(n - 2, dtype=np.float64)
    for j, k in enumerate(range(1, n - 1)):
        coeffs[j] = float(sum((i - k) * w[i] for i in range(k + 1, n)))
    return coeffs


def ind_gains(s: Float64Array) -> tuple[float, float, float, float, Float64Array, Float64Array]:
    """Return ``(G, A, M, ||w||², w, c)`` using the tail-sum form of ``G``."""
    s = np.asarray(s, dtype=np.float64)
    w = ind_weights(s)
    m = ind_switch_mask(s)
    c = ind_curvature_coeffs(w)
    G = float(np.abs(c).sum())
    A = float((m * np.abs(w)).sum())
    M = float(m.sum())
    ww = float(w @ w)
    return G, A, M, ww, w, c


def ind_dense_G(w: Float64Array) -> float:
    """Dense ``H`` path for cross-check only."""
    w = np.asarray(w, dtype=np.float64)
    n = int(w.shape[0])
    H = np.stack(
        [
            np.array([max(i - (j + 1), 0) for i in range(n)], dtype=np.float64)
            for j in range(n - 2)
        ],
        axis=1,
    )
    return float(np.abs(H.T @ w).sum())


def ind_cost(G: float, A: float, M: float, ww: float, K: float, R: float, h: float, n: int) -> float:
    if h * M >= n:
        raise ValueError("non-positive noise denominator")
    B = K * G + R * A
    return float(np.sqrt(B * B + ww / (1.0 - h * M / n)))


def ind_attaining_bias(
    w: Float64Array,
    c: Float64Array,
    m: Float64Array,
    K: float,
    R: float,
) -> float:
    """Witness bias ``|wᵀ H u + wᵀ e|`` with box-constraint attaining signs."""
    # u_j = K * sign(c_{j+1}); e_i = R * m[i] * sign(w[i])
    u = K * np.sign(c)
    # Reconstruct Hu via second-difference integration: (Hu)[i] = sum_j H[i,j] u[j]
    n = int(w.shape[0])
    Hu = np.zeros(n, dtype=np.float64)
    for j in range(n - 2):
        k = j + 1
        for i in range(n):
            Hu[i] += max(i - k, 0) * u[j]
    e = R * m * np.sign(w)
    return float(abs(w @ Hu + w @ e))


def ind_cost_matrix(
    schedules: Float64Array,
    kappa: Float64Array,
    rho: Float64Array,
    h: float,
) -> Float64Array:
    S = int(schedules.shape[0])
    n = int(schedules.shape[1])
    K = np.asarray(kappa, dtype=np.float64)
    R = np.asarray(rho, dtype=np.float64)
    P = int(K.shape[0] * R.shape[0])
    gains = []
    for i in range(S):
        G, A, M, ww, _, _ = ind_gains(schedules[i])
        gains.append((G, A, M, ww))
    C = np.empty((S, P), dtype=np.float64)
    p = 0
    for k in K:
        for r in R:
            for i in range(S):
                G, A, M, ww = gains[i]
                C[i, p] = ind_cost(G, A, M, ww, float(k), float(r), h, n)
            p += 1
    return C


def ind_relative_regret(C: Float64Array) -> Float64Array:
    """Per-cell oracle then relative regret — must not use a global denominator."""
    oracle = C.min(axis=0)
    return C / oracle - 1.0


def ind_neighborhoods(radius: int, n_kappa: int, n_rho: int) -> list[list[int]]:
    out: list[list[int]] = []
    for q in range(n_kappa * n_rho):
        ik, ir = divmod(q, n_rho)
        neigh: list[int] = []
        for dk in range(-radius, radius + 1):
            for dr in range(-radius, radius + 1):
                jk, jr = ik + dk, ir + dr
                if 0 <= jk < n_kappa and 0 <= jr < n_rho:
                    neigh.append(jk * n_rho + jr)
        out.append(neigh)
    return out


def ind_envelope(L: Float64Array, neighborhoods: list[list[int]]) -> Float64Array:
    S, P = L.shape
    E = np.empty((S, P), dtype=np.float64)
    for q, neigh in enumerate(neighborhoods):
        E[:, q] = L[:, neigh].max(axis=1)
    return E


def ind_fixed(E: Float64Array) -> float:
    return float(E.max(axis=1).min())


def ind_unrestricted(E: Float64Array) -> float:
    return float(E.min(axis=0).max())


def ind_pair(E: Float64Array) -> float:
    """``V2 = min_{i<=j} max_q min(E[i,q], E[j,q])`` including self-pairs."""
    S = int(E.shape[0])
    best = np.inf
    for i in range(S):
        scores = np.minimum(E[i], E[i:]).max(axis=1)
        best = min(best, float(scores.min()))
    return float(best)


@dataclass(frozen=True, slots=True)
class IndependentObjectives:
    fixed: float
    exact_pair: float
    bounded_pair: float
    unrestricted_r1: float
    naive_p_point_r1: float


def ind_menu_selector_max(
    L: Float64Array,
    menu: list[int],
    select_radius: int,
    eval_radius: int,
    n_kappa: int,
    n_rho: int,
) -> float:
    Es = ind_envelope(L, ind_neighborhoods(select_radius, n_kappa, n_rho))
    Ee = ind_envelope(L, ind_neighborhoods(eval_radius, n_kappa, n_rho))
    P = Es.shape[1]
    worst = -np.inf
    for q in range(P):
        scores = Es[menu, q]
        k = int(np.argmin(scores))  # left-first
        val = float(Ee[menu[k], q])
        if val > worst:
            worst = val
    return float(worst)


def compute_reference_objectives(h: float = 0.2) -> IndependentObjectives:
    """Full n=12 independent compute of reference primary objectives."""
    n = 12
    schedules = ind_enumerate_balanced(n)
    kappa = np.asarray(DEFAULT_KAPPA, dtype=np.float64)
    rho = np.asarray(DEFAULT_RHO, dtype=np.float64)
    C = ind_cost_matrix(schedules, kappa, rho, h)
    L = ind_relative_regret(C)
    nK, nR = len(kappa), len(rho)

    E0 = ind_envelope(L, ind_neighborhoods(0, nK, nR))
    E1 = ind_envelope(L, ind_neighborhoods(1, nK, nR))

    def find(text: str) -> int:
        target = ind_string_to_schedule(text)
        for i, s in enumerate(schedules):
            if np.array_equal(s, target):
                return i
        raise ValueError(text)

    menu_p = [find("AABBBBAAAABB"), find("ABAABBAABBAB")]
    naive = ind_menu_selector_max(L, menu_p, 0, 1, nK, nR)

    return IndependentObjectives(
        fixed=ind_fixed(E1),
        exact_pair=ind_pair(E0),
        bounded_pair=ind_pair(E1),
        unrestricted_r1=ind_unrestricted(E1),
        naive_p_point_r1=naive,
    )
