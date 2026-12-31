"""Minimax linear estimator weights as an alternative to the V2 OLS contrast.

V2 fixes ordinary least-squares weights for every schedule. Any weights with
``sum(w) = 0``, ``t @ w = 0`` and ``s @ w = 1`` also cancel the unknown offset
and slope and are unbiased for the contrast. For known ``(K, R)`` the weights
with the smallest worst-case RMSE solve a convex quadratic program.

Weights are applied after acquisition, so changing them needs no extra stored
schedule. Requires the ``robust`` extra (clarabel and scipy).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from quantumlens.estimators import centered_time, contrast_weights, integration_matrix, switch_mask

Float64Array = NDArray[np.float64]


def flicker_covariance(n: int) -> Float64Array:
    """Covariance of block-averaged 1/f noise, with unit Allan variance.

    Flicker noise has no finite variance, but any weights that sum to zero have a
    finite error, which this matrix gives. The added constant makes the matrix
    positive definite and cancels for such weights.
    """
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n))).astype(np.float64)

    def x2logx(x: Float64Array) -> Float64Array:
        return x**2 * np.log(np.where(x > 0, x, 1.0))

    second_difference = x2logx(lag + 1) - 2 * x2logx(lag) + x2logx(np.abs(lag - 1))
    return (np.log(n) + 2.0) - second_difference / 2.0 / (2.0 * np.log(2.0))


def noise_covariance(n: int, phi: float, flicker: float = 0.0) -> Float64Array:
    """Noise covariance with lag-one correlation ``phi`` and a 1/f share.

    ``flicker`` is the fraction of the one-reading Allan variance due to 1/f noise.
    The rest is AR(1) noise, and white noise when ``phi`` is zero.
    """
    if not 0.0 <= phi < 1.0:
        raise ValueError(f"noise correlation must lie in [0, 1); got {phi}")
    if not 0.0 <= flicker <= 1.0:
        raise ValueError(f"flicker share must lie in [0, 1]; got {flicker}")
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    short = np.where(lag == 0, 1.0, phi ** np.maximum(lag, 1))
    return short if flicker == 0.0 else (1.0 - flicker) * short + flicker * flicker_covariance(n)


def transient_bounds(schedule: Float64Array, tail: float) -> Float64Array:
    """Transient bound per sample, in units of ``rho``.

    One on the first sample after a switch, plus ``tail`` on the sample after that.
    """
    if tail < 0.0:
        raise ValueError(f"transient tail must be nonnegative; got {tail}")
    m = switch_mask(schedule)
    bounds = m.copy()
    bounds[1:] += tail * m[:-1]
    return bounds


def minimax_weights(
    schedule: Float64Array, kappa: float, rho: float, dead_time: float
) -> tuple[Float64Array, float]:
    """Return ``(weights, duality_gap)`` minimizing worst-case RMSE at ``(kappa, rho)``.

    The gap is on the squared cost and certifies optimality.
    """
    import clarabel
    from scipy import sparse

    s = np.asarray(schedule, dtype=np.float64)
    n = s.shape[0]
    m = switch_mask(s)
    if dead_time * m.sum() >= n:
        raise ValueError("noise denominator non-positive")
    noise = 1.0 / (1.0 - dead_time * m.sum() / n)
    Ht = integration_matrix(n).T
    c = n - 2
    # Variables: w (n), u >= |H'w| (n-2), v >= |w| (n), B >= K sum(u) + R sum(m v).
    P = sparse.diags(np.r_[np.full(n, 2.0 * noise), np.zeros(c + n), 2.0], format="csc")
    eye, zeros = np.eye, np.zeros
    A = np.vstack(
        [
            np.hstack([np.vstack([np.ones(n), centered_time(n), s]), zeros((3, c + n + 1))]),
            np.r_[zeros(n), np.full(c, kappa), rho * m, -1.0],
            np.hstack([Ht, -eye(c), zeros((c, n + 1))]),
            np.hstack([-Ht, -eye(c), zeros((c, n + 1))]),
            np.hstack([eye(n), zeros((n, c)), -eye(n), zeros((n, 1))]),
            np.hstack([-eye(n), zeros((n, c)), -eye(n), zeros((n, 1))]),
        ]
    )
    b = np.r_[0.0, 0.0, 1.0, np.zeros(A.shape[0] - 3)]
    cones = [clarabel.ZeroConeT(3), clarabel.NonnegativeConeT(A.shape[0] - 3)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    solution = clarabel.DefaultSolver(
        P, np.zeros(A.shape[1]), sparse.csc_matrix(A), b, cones, settings
    ).solve()
    if str(solution.status) != "Solved":
        raise RuntimeError(f"weight optimization failed: {solution.status}")
    return np.array(solution.x[:n]), abs(solution.obj_val - solution.obj_val_dual)


def neighborhood_weights(
    schedule: Float64Array,
    kappa: Float64Array,
    rho: Float64Array,
    oracle: Float64Array,
    dead_time: float,
    phi: Float64Array | None = None,
    tail: Float64Array | None = None,
    flicker: Float64Array | None = None,
) -> tuple[Float64Array, float, float]:
    """Weights minimizing the largest ``cost / oracle`` over paired points.

    Returns ``(weights, regret, duality_gap)``. Unlike ``minimax_weights``, which
    targets one ``(kappa, rho)``, this protects a whole neighbourhood at once. It
    is a second-order cone program, so the regret is optimal for the schedule.
    ``phi``, ``tail`` and ``flicker`` optionally give the noise correlation,
    transient tail and 1/f share at each point; all default to zero, as in V2.
    """
    import clarabel
    from scipy import sparse

    s = np.asarray(schedule, dtype=np.float64)
    n = s.shape[0]
    m = switch_mask(s)
    if dead_time * m.sum() >= n:
        raise ValueError("noise denominator non-positive")
    noise_sd = 1.0 / np.sqrt(1.0 - dead_time * m.sum() / n)
    phi = np.zeros(len(kappa)) if phi is None else np.asarray(phi)
    tail = np.zeros(len(kappa)) if tail is None else np.asarray(tail)
    flicker = np.zeros(len(kappa)) if flicker is None else np.asarray(flicker)
    noises = list(zip(phi.tolist(), flicker.tolist()))
    roots = {f: noise_sd * np.linalg.cholesky(noise_covariance(n, *f)).T for f in set(noises)}
    transients = {b: transient_bounds(s, b) for b in set(tail.tolist())}
    Ht = integration_matrix(n).T
    c = n - 2
    size = 2 * n + c + 2
    eye, zeros = np.eye, np.zeros
    # Variables: w (n), u >= |H'w| (n-2), v >= |w| (n), g >= sum(u), ratio.
    rows = [
        np.hstack([np.vstack([np.ones(n), centered_time(n), s]), zeros((3, size - n))]),
        np.r_[zeros(n), np.ones(c), zeros(n), -1.0, 0.0],
        np.hstack([Ht, -eye(c), zeros((c, n + 2))]),
        np.hstack([-Ht, -eye(c), zeros((c, n + 2))]),
        np.hstack([eye(n), zeros((n, c)), -eye(n), zeros((n, 2))]),
        np.hstack([-eye(n), zeros((n, c)), -eye(n), zeros((n, 2))]),
    ]
    cones = [clarabel.ZeroConeT(3), clarabel.NonnegativeConeT(1 + 2 * c + 2 * n)]
    # One cone per point: || (kappa g + rho * bounds @ v, root w) || / oracle <= ratio.
    for k, r, best, f, b in zip(kappa, rho, oracle, noises, tail.tolist()):
        rows += [
            np.r_[zeros(size - 1), -1.0],
            np.r_[zeros(n + c), -r / best * transients[b], -k / best, 0.0],
            np.hstack([-roots[f] / best, zeros((n, size - n))]),
        ]
        cones.append(clarabel.SecondOrderConeT(n + 2))
    A = np.vstack(rows)
    b = zeros(A.shape[0])
    b[2] = 1.0
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    solution = clarabel.DefaultSolver(
        sparse.csc_matrix((size, size)),
        np.r_[zeros(size - 1), 1.0],
        sparse.csc_matrix(A),
        b,
        cones,
        settings,
    ).solve()
    gap = abs(solution.obj_val - solution.obj_val_dual)
    # "AlmostSolved" only means the solver's own tighter tolerance was missed.
    if str(solution.status) not in ("Solved", "AlmostSolved") or not gap < 1e-6:
        raise RuntimeError(f"weight optimization failed: {solution.status}, gap {gap:.1e}")
    # Remove solver error from the unbiasedness constraints before scoring.
    constraints = np.stack([np.ones(n), centered_time(n), s])
    weights = np.array(solution.x[:n])
    weights -= np.linalg.pinv(constraints) @ (constraints @ weights - [0.0, 0.0, 1.0])
    ratios = np.empty(len(kappa))
    for f, b, c in set(zip(phi.tolist(), tail.tolist(), flicker.tolist())):
        at = (phi == f) & (tail == b) & (flicker == c)
        costs = weighted_costs(
            s, weights, kappa[at], rho[at], dead_time, phi=f, tail=b, flicker=c
        )[0]
        ratios[at] = costs / oracle[at]
    return weights, float(ratios.max()) - 1.0, gap


def weighted_costs(
    schedule: Float64Array,
    weights: Float64Array,
    kappa: Float64Array,
    rho: Float64Array,
    dead_time: float,
    *,
    phi: float = 0.0,
    tail: float = 0.0,
    flicker: float = 0.0,
) -> Float64Array:
    """Cost of each weight vector (rows) at each paired point: shape ``(W, P)``."""
    W = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    n = W.shape[1]
    m = switch_mask(schedule)
    G = np.abs(W @ integration_matrix(n)).sum(axis=1)[:, None]
    A = (np.abs(W) @ transient_bounds(schedule, tail))[:, None]
    variance = np.einsum("ij,jk,ik->i", W, noise_covariance(n, phi, flicker), W)
    noise = variance[:, None] / (1.0 - dead_time * m.sum() / n)
    return np.sqrt((G * kappa + A * rho) ** 2 + noise)


def reweighted_cost_table(
    schedules: Float64Array, kappa: Sequence[float], rho: Sequence[float], dead_time: float
) -> tuple[Float64Array, float]:
    """``(C, worst_gap)`` with ``C[s, a, p]`` for ``P + 1`` candidate estimators ``a``.

    Estimator ``a < P`` uses the minimax weights for cell ``a``; the last is OLS.
    ``schedules`` must be the full lexicographic enumeration: swapping A and B
    negates the weights and leaves costs unchanged, so half are solved.
    """
    S = len(schedules)
    if not np.array_equal(schedules, -schedules[::-1]):
        raise ValueError("schedules must be the full lexicographic enumeration")
    K = np.repeat(np.asarray(kappa, dtype=np.float64), len(rho))
    R = np.tile(np.asarray(rho, dtype=np.float64), len(kappa))
    C = np.empty((S, len(K) + 1, len(K)), dtype=np.float64)
    worst_gap = 0.0
    for i in range(S // 2):
        solved = [minimax_weights(schedules[i], k, r, dead_time) for k, r in zip(K, R)]
        worst_gap = max(worst_gap, max(gap for _, gap in solved))
        W = np.stack([w for w, _ in solved] + [contrast_weights(schedules[i])])
        C[i] = C[S - 1 - i] = weighted_costs(schedules[i], W, K, R, dead_time)
    return C, worst_gap


def reweighted_envelope(
    regret: Float64Array, neighborhoods: list[list[int]]
) -> Float64Array:
    """``E[s, q] = min_a max_{p in N(q)} L[s, a, p]``: weights chosen after calibration.

    Only the tabulated estimators are considered, so this is an upper bound on
    what freely optimized weights could achieve.
    """
    return np.stack([regret[:, :, cells].max(axis=2).min(axis=1) for cells in neighborhoods], axis=1)
