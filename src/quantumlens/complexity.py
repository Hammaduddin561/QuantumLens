"""Computational complexity and memory estimates for QuantumLens V2 search.

These helpers document the discrete model’s cost structure. They do not allocate
an S×S×P regret cube. Pair counts always include self-pairs (i,i).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import comb
from typing import Any


@dataclass(frozen=True, slots=True)
class ModelSize:
    n: int
    n_kappa: int
    n_rho: int
    n_schedules: int
    n_cells: int
    n_unordered_pairs: int  # includes repeats


@dataclass(frozen=True, slots=True)
class CostModel:
    """Leading-term operation counts (float64 arithmetic, asymptotic)."""

    schedule_enum: str
    gains: str
    cost_table: str
    relative_regret: str
    envelope: str
    fixed_V1: str
    unrestricted_Vinf: str
    pair_V2_exact: str
    pair_V2_grouped_pareto: str
    memory_peak: str


@dataclass(frozen=True, slots=True)
class MemoryEstimate:
    """Rough float64 byte estimates for the dominant arrays (not a peak profiler)."""

    schedules_bytes: int
    cost_table_bytes: int
    regret_bytes: int
    envelope_bytes: int
    forbidden_cube_bytes: int
    note: str


def model_size(n: int, n_kappa: int, n_rho: int) -> ModelSize:
    if n < 4 or n % 2 != 0:
        raise ValueError(f"n must be even and >= 4; got {n}")
    if n_kappa <= 0 or n_rho <= 0:
        raise ValueError("grid dimensions must be positive")
    S = comb(n, n // 2)
    P = n_kappa * n_rho
    return ModelSize(
        n=n,
        n_kappa=n_kappa,
        n_rho=n_rho,
        n_schedules=S,
        n_cells=P,
        n_unordered_pairs=S * (S + 1) // 2,
    )


def cost_model(*, candidates_after_reduction: int | None = None) -> CostModel:
    """Human-readable big-O strings in terms of S, P=Q, n, R (reduced size)."""
    R = "R" if candidates_after_reduction is None else str(candidates_after_reduction)
    return CostModel(
        schedule_enum="Θ(S · n) with S = C(n, n/2)",
        gains="Θ(S · n²) for dense Hᵀw (n-2 columns) per schedule",
        cost_table="Θ(S · P) after gains (P = |K|·|R|)",
        relative_regret="Θ(S · P) column-wise oracle min then scale",
        envelope="Θ(S · P · ñ) with ñ = mean |N_r(q)| ≤ (2r+1)²",
        fixed_V1="Θ(S · Q) for max_q then min_s",
        unrestricted_Vinf="Θ(S · Q) for min_s then max_q",
        pair_V2_exact="Θ(S² · Q) streaming pairs; memory Θ(S · Q) — never Θ(S² · Q) store",
        pair_V2_grouped_pareto=(
            f"Θ(S · Q) group + Θ(R² · Q) stream with R ≪ S "
            f"(default R≈{R} on n=12,r=1 after profile+Pareto)"
        ),
        memory_peak="Θ(S · max(n, P)) for schedules + C/L/E tables; forbid S×S×P cube",
    )


def memory_estimate(n: int, n_kappa: int, n_rho: int) -> MemoryEstimate:
    """Estimate dominant float64 storage; highlight forbidden cube size."""
    size = model_size(n, n_kappa, n_rho)
    S, P = size.n_schedules, size.n_cells
    f64 = 8
    schedules = S * n * f64
    table = S * P * f64
    cube = S * S * P * f64
    return MemoryEstimate(
        schedules_bytes=schedules,
        cost_table_bytes=table,
        regret_bytes=table,
        envelope_bytes=table,
        forbidden_cube_bytes=cube,
        note=(
            f"n={n}: S={S}, P={P}, pairs={size.n_unordered_pairs}. "
            f"One S×S×P float64 cube ≈ {cube / 1e6:.1f} MB — do not allocate."
        ),
    )


def v2_default_sizes() -> dict[str, Any]:
    """Convenience snapshot for the default study instance."""
    size = model_size(12, 6, 7)
    mem = memory_estimate(12, 6, 7)
    costs = cost_model(candidates_after_reduction=10)
    return {
        "model": asdict(size),
        "memory": asdict(mem),
        "costs": asdict(costs),
        "neighborhood_r1_sizes": {4: "corners", 6: "edges", 9: "interior"},
        "acceleration": {
            "profile_decimals": 11,
            "typical_reps_n12_r1": 342,
            "typical_pareto_n12_r1": 10,
            "objective_tolerance": 1e-8,
        },
    }
