"""Corner / edge / interior neighborhood geometry (ℓ∞)."""

from __future__ import annotations

from quantumlens.neighborhood import all_neighborhoods, neighborhood_indices, n_cells


def test_default_grid_cell_count(cfg) -> None:
    assert n_cells(cfg.grid.kappa, cfg.grid.rho) == 42


def test_corner_neighborhood_sizes_r1(cfg) -> None:
    nK, nR = len(cfg.grid.kappa), len(cfg.grid.rho)
    # Corners of a 6×7 grid at r=1 have 4 cells.
    corners = [0, nR - 1, (nK - 1) * nR, nK * nR - 1]
    for q in corners:
        neigh = neighborhood_indices(q, 1, nK, nR)
        assert len(neigh) == 4
        assert q in neigh


def test_edge_and_interior_sizes_r1(cfg) -> None:
    nK, nR = len(cfg.grid.kappa), len(cfg.grid.rho)
    # Top-edge non-corner: ik=0, ir=3 → 6 neighbors
    edge = neighborhood_indices(3, 1, nK, nR)
    assert len(edge) == 6
    # Interior: ik=2, ir=3 → index 2*7+3=17 → 9 neighbors
    interior = neighborhood_indices(2 * nR + 3, 1, nK, nR)
    assert len(interior) == 9


def test_radius_zero_is_singleton(cfg) -> None:
    nK, nR = len(cfg.grid.kappa), len(cfg.grid.rho)
    for q in range(nK * nR):
        assert neighborhood_indices(q, 0, nK, nR) == [q]


def test_full_radius_covers_grid(cfg) -> None:
    nK, nR = len(cfg.grid.kappa), len(cfg.grid.rho)
    neighs = all_neighborhoods(6, nK, nR)
    full = list(range(nK * nR))
    for neigh in neighs:
        assert sorted(neigh) == full


def test_includes_diagonals(cfg) -> None:
    nK, nR = len(cfg.grid.kappa), len(cfg.grid.rho)
    # Center-ish cell: must include diagonal neighbors
    q = 2 * nR + 3
    neigh = set(neighborhood_indices(q, 1, nK, nR))
    assert (2 - 1) * nR + (3 - 1) in neigh
    assert (2 + 1) * nR + (3 + 1) in neigh
