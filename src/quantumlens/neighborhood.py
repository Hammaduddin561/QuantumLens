"""Calibration neighborhoods on the discrete (kappa, rho) grid.

Chebyshev (ℓ∞) balls in index space, including the estimate cell and diagonals
. At radius 1 on a 6×7 grid, neighborhood
sizes are in {4, 6, 9}.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]


def grid_shape(kappa: Sequence[float], rho: Sequence[float]) -> tuple[int, int]:
    return len(kappa), len(rho)


def n_cells(kappa: Sequence[float], rho: Sequence[float]) -> int:
    return len(kappa) * len(rho)


def cell_index(ik: int, ir: int, n_rho: int) -> int:
    """Row-major index: kappa slow, rho fast."""
    return ik * n_rho + ir


def cell_coords(index: int, n_rho: int) -> tuple[int, int]:
    return divmod(index, n_rho)


def neighborhood_indices(
    estimate: int,
    radius: int,
    n_kappa: int,
    n_rho: int,
) -> list[int]:
    """Cells within Chebyshev distance ``radius`` of ``estimate`` (incl. self)."""
    if radius < 0 or int(radius) != radius:
        raise ValueError(f"radius must be a nonnegative integer; got {radius}")
    if not (0 <= estimate < n_kappa * n_rho):
        raise ValueError(f"estimate index {estimate} out of range for grid {n_kappa}×{n_rho}")
    ik, ir = cell_coords(estimate, n_rho)
    out: list[int] = []
    for dk in range(-radius, radius + 1):
        jk = ik + dk
        if jk < 0 or jk >= n_kappa:
            continue
        for dr in range(-radius, radius + 1):
            jr = ir + dr
            if 0 <= jr < n_rho:
                out.append(cell_index(jk, jr, n_rho))
    return out


def neighborhood_size(estimate: int, radius: int, n_kappa: int, n_rho: int) -> int:
    """Cardinality of ``N_r(estimate)`` without building the list."""
    if radius < 0 or int(radius) != radius:
        raise ValueError(f"radius must be a nonnegative integer; got {radius}")
    ik, ir = cell_coords(estimate, n_rho)
    k_lo = max(0, ik - radius)
    k_hi = min(n_kappa - 1, ik + radius)
    r_lo = max(0, ir - radius)
    r_hi = min(n_rho - 1, ir + radius)
    return (k_hi - k_lo + 1) * (r_hi - r_lo + 1)


def all_neighborhoods(radius: int, n_kappa: int, n_rho: int) -> list[list[int]]:
    """Neighborhood list for every estimate cell on the grid."""
    P = n_kappa * n_rho
    return [neighborhood_indices(q, radius, n_kappa, n_rho) for q in range(P)]


def neighborhood_size_histogram(
    radius: int,
    n_kappa: int,
    n_rho: int,
) -> dict[int, int]:
    """Map neighborhood cardinality → number of estimate cells with that size."""
    hist: dict[int, int] = {}
    for q in range(n_kappa * n_rho):
        sz = neighborhood_size(q, radius, n_kappa, n_rho)
        hist[sz] = hist.get(sz, 0) + 1
    return dict(sorted(hist.items()))


def locate_cell(
    kappa_value: float,
    rho_value: float,
    kappa: Sequence[float],
    rho: Sequence[float],
    *,
    tol: float = 0.0,
) -> int:
    """Map grid coordinates to a cell index; reject off-grid by default.

    Cell identity uses axis indices (not float equality of computed costs).
    """
    if tol < 0.0:
        raise ValueError("tol must be nonnegative")
    if tol == 0.0:
        iks = [i for i, v in enumerate(kappa) if v == kappa_value]
        irs = [i for i, v in enumerate(rho) if v == rho_value]
    else:
        iks = [i for i, v in enumerate(kappa) if abs(v - kappa_value) <= tol]
        irs = [i for i, v in enumerate(rho) if abs(v - rho_value) <= tol]
    if len(iks) != 1 or len(irs) != 1:
        raise ValueError(
            f"unsupported cell (kappa={kappa_value}, rho={rho_value}); "
            "value is not on the configured grid"
        )
    return cell_index(iks[0], irs[0], len(rho))


def cell_parameters(
    index: int,
    kappa: Sequence[float],
    rho: Sequence[float],
) -> tuple[float, float]:
    ik, ir = cell_coords(index, len(rho))
    return float(kappa[ik]), float(rho[ir])
