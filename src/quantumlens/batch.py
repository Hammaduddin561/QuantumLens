"""Solve many weight-design problems at once, on a CUDA GPU or with NumPy.

``robust_weights.neighborhood_weights`` solves one cone program per call. This
module solves the same problem for thousands of schedules and neighbourhoods
together, with a log-barrier interior-point method written only in batched array
operations. Every result carries a bound on its distance from the optimum;
problems that miss the accuracy target are solved again with Clarabel.

The CUDA path needs CuPy (``gpu`` extra). The NumPy path runs the same code.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from quantumlens.estimators import centered_time, integration_matrix
from quantumlens.neighborhood import all_neighborhoods
from quantumlens.robust_weights import neighborhood_weights, noise_covariance
from quantumlens.schedules import enumerate_balanced_schedules

Float64Array = NDArray[np.float64]
GROWTH = 5.0  # barrier weight multiplier after each centring; larger values can stall
ACCEPT = 1e-6  # largest gap returned, as in ``neighborhood_weights``
CENTRED = 0.3  # Newton decrement below which the gap bound is used
# Steps beyond 1 matter: plain Newton crawls when a slack is far too small.
STEPS = np.r_[np.geomspace(30.0, 1e-3, 40), 0.0]  # last entry becomes the safe damped step


def array_module(device: str) -> Any:
    """Return NumPy for ``cpu`` or CuPy for ``cuda``."""
    if device == "cpu":
        return np
    if device != "cuda":
        raise ValueError(f"unknown device: {device}")
    try:
        import cupy
    except ImportError as exc:
        raise RuntimeError("the cuda device needs CuPy; install the 'gpu' extra") from exc
    try:
        count = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError as exc:
        raise RuntimeError(f"no usable CUDA device: {exc}") from exc
    if count < 1:
        raise RuntimeError("no usable CUDA device")
    return cupy


def _abs_block(xp: Any, x: Any, u: Any, on: Any) -> tuple[Any, ...]:
    """Derivatives of ``-log(u - x) - log(u + x)`` with ``u`` ready to be eliminated."""
    p = on / xp.where(on, u - x, 1.0)
    q = on / xp.where(on, u + x, 1.0)
    p2, q2 = p * p, q * q
    e = on / xp.where(on, p2 + q2, 1.0)
    return p - q, -(p + q), q2 - p2, e, 4.0 * p2 * q2 * e


def solve_batch(
    schedules: Float64Array,
    kappa: Float64Array,
    rho: Float64Array,
    oracle: Float64Array,
    dead_time: float,
    scenarios: Sequence[tuple[float, ...]] = ((0.0, 0.0),),
    *,
    xp: Any = np,
    tol: float = 1e-7,
    max_iter: int = 150,
) -> tuple[Float64Array, Float64Array, Float64Array]:
    """Return ``(weights, regret, gap)`` for a batch of problems.

    Problem ``i`` uses ``schedules[i]`` and minimizes the largest ``cost / oracle``
    over scenarios ``f`` and points ``l``. ``kappa`` and ``rho`` have shape
    ``(P, L)`` and ``oracle`` has shape ``(P, F, L)``. Repeating a point is harmless.
    """
    s = np.asarray(schedules, dtype=np.float64)
    P, n = s.shape
    F = len(scenarios)
    tails = sorted({x[1] for x in scenarios})
    tail_of = np.array([tails.index(x[1]) for x in scenarios])
    first = np.zeros_like(s)
    first[:, 1:] = s[:, 1:] != s[:, :-1]
    denominator = 1.0 - dead_time * first.sum(axis=1) / n
    if (denominator <= 0).any():
        raise ValueError("noise denominator non-positive")
    # w = w0 + Z y satisfies the three unbiasedness constraints for every y.
    constraints = np.stack([np.ones_like(s), np.tile(centered_time(n), (P, 1)), s], axis=2)
    basis, tri = np.linalg.qr(constraints, mode="complete")
    target = np.tile([[0.0], [0.0], [1.0]], (P, 1, 1))
    w0 = (basis[:, :, :3] @ np.linalg.solve(tri[:, :3].transpose(0, 2, 1), target))[:, :, 0]

    second = np.zeros_like(first)
    second[:, 1:] = first[:, :-1]
    data = {
        "Z": basis[:, :, 3:],
        "w": w0,
        "bounds": np.stack([first + b * second for b in tails], axis=2),
        "k": kappa[:, None, :] / oracle,
        "r": rho[:, None, :] / oracle,
        "q": 1.0 / denominator[:, None, None] / oracle**2,
    }
    data = {name: xp.asarray(value) for name, value in data.items()}
    cov = xp.asarray(np.stack([noise_covariance(n, x[0], *x[2:]) for x in scenarios]))
    Ht = xp.asarray(integration_matrix(n).T)
    pick = xp.asarray(np.eye(len(tails))[tail_of])  # (F, B)
    steps = xp.asarray(STEPS)
    B, free = len(tails), n - 3
    dim = free + 2 + B  # y, g = sum(u), alpha = bounds' v, ratio
    eye_b = xp.eye(B)

    d = data
    d["on_u"] = xp.broadcast_to((d["k"] > 0).any(axis=(1, 2))[:, None], (P, n - 2)) * 1.0
    d["on_v"] = (d["bounds"].max(axis=2) > 0) * (d["r"] > 0).any(axis=(1, 2))[:, None] * 1.0
    pad = xp.abs(d["w"]).mean(axis=1)[:, None]
    d["u"] = (xp.abs(d["w"] @ Ht.T) + pad) * d["on_u"]
    d["v"] = (xp.abs(d["w"]) + pad) * d["on_v"]

    def spread(d: dict, w: Any, u: Any, v: Any) -> tuple[Any, Any, Any]:
        """Bias bound and noise variance over oracle squared, and ``cov @ w``."""
        alpha = (v[:, None, :] @ d["bounds"])[:, 0]
        bias = d["k"] * u.sum(axis=1)[:, None, None] + d["r"] * (alpha @ pick.T)[:, :, None]
        cw = xp.einsum("fij,pj->pfi", cov, w)
        return bias, d["q"] * (cw * w[:, None, :]).sum(axis=2)[:, :, None], cw

    bias, noise, _ = spread(d, d["w"], d["u"], d["v"])
    d["ratio"] = 1.5 * xp.sqrt((bias**2 + noise).max(axis=(1, 2)))
    d["degree"] = 2.0 * (d["on_u"].sum(axis=1) + d["on_v"].sum(axis=1) + F * kappa.shape[1])
    d["t"] = d["degree"] / d["ratio"]
    d["id"] = xp.arange(P)
    out_w, out_gap = xp.zeros((P, n)), xp.full(P, xp.inf)

    for _ in range(max_iter):
        w, u, v, ratio = d["w"], d["u"], d["v"], d["ratio"]
        Z, k, r, q, bounds = d["Z"], d["k"], d["r"], d["q"], d["bounds"]
        size = len(w)
        X = Ht @ Z  # (P, n-2, free)
        gx1, gu1, m1, e1, h1 = _abs_block(xp, w @ Ht.T, u, d["on_u"])
        gx2, gu2, m2, e2, h2 = _abs_block(xp, w, v, d["on_v"])
        bias, noise, cw = spread(d, w, u, v)
        psi = ratio[:, None, None] ** 2 - bias**2 - noise

        # Cone gradients, one row per (scenario, point).
        rows = xp.zeros((size, F, k.shape[2], dim))
        rows[..., :free] = (2.0 * q / psi)[..., None] * (cw @ Z)[:, :, None, :]
        rows[..., free] = 2.0 * bias * k / psi
        slope = xp.zeros((size, F, k.shape[2], 1 + B))
        slope[..., 0] = k
        slope[..., 1:] = r[..., None] * pick[None, :, None, :]
        rows[..., free + 1 : free + 1 + B] = (2.0 * bias / psi)[..., None] * slope[..., 1:]
        rows[..., -1] = -2.0 * ratio[:, None, None] / psi
        rows = rows.reshape(size, -1, dim)
        slope = (slope * xp.sqrt(2.0 / psi)[..., None]).reshape(size, -1, 1 + B)
        H = rows.transpose(0, 2, 1) @ rows
        curvature = xp.einsum("pf,fij->pij", (2.0 * q / psi).sum(axis=2), cov)
        curvature[:, xp.arange(n), xp.arange(n)] += h2
        H[:, :free, :free] += Z.transpose(0, 2, 1) @ (curvature @ Z)
        H[:, :free, :free] += (X * h1[..., None]).transpose(0, 2, 1) @ X
        H[:, free:-1, free:-1] += slope.transpose(0, 2, 1) @ slope
        H[:, -1, -1] -= (2.0 / psi).sum(axis=(1, 2))
        cone = rows.sum(axis=1)
        cone[:, -1] += d["t"]

        # Eliminate u (given its sum) and v (given bounds' v).
        link = xp.zeros((size, dim, 1 + B))
        link[:, :free, 0] = ((e1 * m1)[:, None, :] @ X)[:, 0]
        link[:, :free, 1:] = Z.transpose(0, 2, 1) @ ((e2 * m2)[..., None] * bounds)
        link[:, free, 0] = 1.0
        link[:, free + 1 : free + 1 + B, 1:] = eye_b
        inner = xp.zeros((size, 1 + B, 1 + B))
        inner[:, 0, 0] = xp.where(e1.sum(axis=1) > 0, e1.sum(axis=1), 1.0)
        inner[:, 1:, 1:] = bounds.transpose(0, 2, 1) @ (e2[..., None] * bounds)
        inner[:, 1:, 1:] += (e2.sum(axis=1) == 0)[:, None, None] * eye_b
        offset = xp.zeros((size, 1 + B, 1))
        offset[:, 0, 0] = (e1 * gu1).sum(axis=1)
        offset[:, 1:, 0] = ((e2 * gu2)[:, None, :] @ bounds)[:, 0]
        solved = xp.linalg.solve(inner, xp.concatenate([link.transpose(0, 2, 1), offset], axis=2))
        H += link @ solved[:, :, :-1]
        grad = cone + (link @ solved[:, :, -1:])[:, :, 0]
        grad[:, :free] += ((gx1 - e1 * gu1 * m1)[:, None, :] @ X)[:, 0]
        grad[:, :free] += ((gx2 - e2 * gu2 * m2)[:, None, :] @ Z)[:, 0]

        scale = 1.0 / xp.sqrt(xp.einsum("pii->pi", H))
        step = -xp.linalg.solve(
            H * scale[:, :, None] * scale[:, None, :], (grad * scale)[..., None]
        )[..., 0]
        step *= scale
        lam = (solved @ xp.concatenate([step, xp.ones((size, 1))], axis=1)[..., None])[..., 0]
        dw = (Z @ step[:, :free, None])[..., 0]
        dx = dw @ Ht.T
        du = e1 * (lam[:, :1] - gu1 - m1 * dx)
        dv = e2 * ((bounds @ lam[:, 1:, None])[..., 0] - gu2 - m2 * dw)
        dr = step[:, -1]
        descent = (cone * step).sum(axis=1) + (gx1 * dx + gu1 * du).sum(axis=1)
        descent += (gx2 * dw + gu2 * dv).sum(axis=1)
        dec = xp.sqrt(xp.maximum(-descent, 0.0))

        # Certified distance from the optimum for nearly centred points.
        root = xp.sqrt(d["degree"])
        gap = (d["degree"] + dec * (dec + root) / xp.maximum(1.0 - dec, 1e-3)) / d["t"]
        centred = dec < CENTRED
        done = centred & (gap <= tol)

        # Pick the best of several step lengths; the barrier along a line is cheap.
        dbias, dnoise, cdw = spread(d, dw, du, dv)
        cross = 2.0 * d["q"] * (cdw * w[:, None, :]).sum(axis=2)[:, :, None]
        length = xp.broadcast_to(steps, (size, len(STEPS))).copy()
        length[:, -1] = 1.0 / (1.0 + dec)
        a = length[:, None, None, :]
        new_ratio = ratio[:, None] + length * dr[:, None]
        new_psi = new_ratio[:, None, None, :] ** 2 - (bias[..., None] + a * dbias[..., None]) ** 2
        new_psi -= noise[..., None] + a * cross[..., None] + a * a * dnoise[..., None]
        feasible = (new_psi > 0).all(axis=(1, 2)) & (new_ratio > 0)
        merit = d["t"][:, None] * length * dr[:, None]
        merit -= xp.log(xp.where(new_psi > 0, new_psi, 1.0) / psi[..., None]).sum(axis=(1, 2))
        a = length[:, None, :]
        x = w @ Ht.T
        for value, move, on in (
            (u - x, du - dx, d["on_u"]),
            (u + x, du + dx, d["on_u"]),
            (v - w, dv - dw, d["on_v"]),
            (v + w, dv + dw, d["on_v"]),
        ):
            change = 1.0 + a * (move * on / xp.where(on, value, 1.0))[..., None]
            feasible &= (change > 0).all(axis=1)
            merit -= xp.log(xp.where(change > 0, change, 1.0)).sum(axis=1)
        merit = xp.where(feasible & xp.isfinite(merit), merit, xp.inf)
        best = merit.argmin(axis=1)
        chosen = length[xp.arange(size), best] * xp.isfinite(merit.min(axis=1))

        # Keep the best certified point: rounding can stall the last stage.
        better = centred & (gap < out_gap[d["id"]])
        out_w[d["id"][better]], out_gap[d["id"][better]] = w[better], gap[better]
        d["w"] = w + chosen[:, None] * dw
        d["u"] = u + chosen[:, None] * du
        d["v"] = v + chosen[:, None] * dv
        d["ratio"] = ratio + chosen * dr
        d["t"] = xp.where(centred, d["t"] * GROWTH, d["t"])
        if done.any():
            keep = ~done
            d = {name: value[keep] for name, value in d.items()}
        if not len(d["id"]):
            break

    d = data
    # Score the weights themselves: |H'w| and |w| rather than their upper bounds.
    bias, noise, _ = spread(d, out_w, xp.abs(out_w @ Ht.T), xp.abs(out_w))
    regret = xp.sqrt((bias**2 + noise).max(axis=(1, 2))) - 1.0
    if xp is not np:
        out_w, regret, out_gap = xp.asnumpy(out_w), xp.asnumpy(regret), xp.asnumpy(out_gap)
    points = kappa.shape[1]
    noise_at = np.repeat(np.array(scenarios, dtype=np.float64), points, axis=0).T
    for i in np.flatnonzero(~(out_gap < ACCEPT)):
        out_w[i], regret[i], out_gap[i] = neighborhood_weights(
            s[i], np.tile(kappa[i], F), np.tile(rho[i], F), oracle[i].ravel(), dead_time, *noise_at
        )
    return out_w, regret, out_gap


def solve_envelope(
    n: int,
    kappa: Sequence[float],
    rho: Sequence[float],
    radius: int,
    dead_time: float,
    oracle: Float64Array,
    scenarios: Sequence[tuple[float, ...]] = ((0.0, 0.0),),
    *,
    device: str = "cpu",
    batch_size: int | None = None,
) -> Float64Array:
    """``design.design_envelope`` with the batched solver; same shape and meaning."""
    xp = array_module(device)
    schedules = enumerate_balanced_schedules(n)
    K = np.repeat(np.asarray(kappa, dtype=np.float64), len(rho))
    R = np.tile(np.asarray(rho, dtype=np.float64), len(kappa))
    neighborhoods = all_neighborhoods(radius, len(kappa), len(rho))
    longest = max(map(len, neighborhoods))
    points = np.array([np.resize(cells, longest) for cells in neighborhoods])  # pad by repeating
    half, cells = len(schedules) // 2, len(points)  # swapping A and B leaves costs unchanged
    if batch_size is None:
        batch_size = 1024 if device == "cpu" else 65536 // len(scenarios)
    out = np.empty(half * cells)
    for start in range(0, len(out), batch_size):
        which, cell = np.divmod(np.arange(start, min(start + batch_size, len(out))), cells)
        near = points[cell]
        best = np.asarray(oracle)[:, near].transpose(1, 0, 2)
        out[start : start + batch_size] = solve_batch(
            schedules[which], K[near], R[near], best, dead_time, scenarios, xp=xp
        )[1]
    E = out.reshape(half, cells)
    return np.concatenate([E, E[::-1]])


def solve_linear_oracle(
    n: int,
    kappa: Sequence[float],
    rho: Sequence[float],
    dead_time: float,
    scenarios: Sequence[tuple[float, ...]] = ((0.0, 0.0),),
    *,
    device: str = "cpu",
    batch_size: int | None = None,
) -> Float64Array:
    """``design.oracle_costs(kind="linear")`` with the batched solver."""
    xp = array_module(device)
    schedules = enumerate_balanced_schedules(n)
    half = schedules[: len(schedules) // 2]
    K = np.repeat(np.asarray(kappa, dtype=np.float64), len(rho))
    R = np.tile(np.asarray(rho, dtype=np.float64), len(kappa))
    if batch_size is None:
        batch_size = 4096 if device == "cpu" else 131072
    out = np.empty((len(scenarios), len(half) * len(K)))
    for f, scenario in enumerate(scenarios):
        for start in range(0, out.shape[1], batch_size):
            stop = min(start + batch_size, out.shape[1])
            which, cell = np.divmod(np.arange(start, stop), len(K))
            unit = np.ones((stop - start, 1, 1))
            regret = solve_batch(
                half[which], K[cell, None], R[cell, None], unit, dead_time, [scenario], xp=xp
            )[1]
            out[f, start:stop] = 1.0 + regret
    return out.reshape(len(scenarios), len(half), len(K)).min(axis=1)
