"""Immutable configuration loading and validation for QuantumLens V2."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass(frozen=True, slots=True)
class ModelConfig:
    n: int
    dead_time: float
    dtype: str


@dataclass(frozen=True, slots=True)
class GridConfig:
    kappa: tuple[float, ...]
    rho: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class SearchConfig:
    default_radius: int
    sweep_dead_times: tuple[float, ...]
    sweep_radii: tuple[int, ...]
    max_unordered_pairs: int
    tie_tolerance: float


@dataclass(frozen=True, slots=True)
class MenusConfig:
    fixed_abba: str
    point_pair: tuple[str, ...]
    bounded_pair: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReportingConfig:
    label: str
    comparison_title: str


@dataclass(frozen=True, slots=True)
class Config:
    model: ModelConfig
    grid: GridConfig
    search: SearchConfig
    menus: MenusConfig
    reporting: ReportingConfig
    source_path: Path | None = None


def _as_float_tuple(values: Sequence[Any], *, name: str) -> tuple[float, ...]:
    if not values:
        raise ValueError(f"{name} must be a non-empty sequence")
    out = tuple(float(v) for v in values)
    return out


def _as_int(value: Any, *, name: str) -> int:
    """Convert to int, rejecting fractional values instead of truncating them."""
    if int(value) != value:
        raise ValueError(f"{name} must be an integer; got {value}")
    return int(value)


def _as_int_tuple(values: Sequence[Any], *, name: str) -> tuple[int, ...]:
    if not values:
        raise ValueError(f"{name} must be a non-empty sequence")
    return tuple(_as_int(v, name=name) for v in values)


def _require_strictly_increasing(values: Sequence[float], *, name: str) -> None:
    for a, b in zip(values, values[1:]):
        if not (b > a):
            raise ValueError(f"{name} must be strictly increasing; got {list(values)}")


def _require_nonnegative(values: Sequence[float], *, name: str) -> None:
    for v in values:
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"{name} entries must be finite and nonnegative; got {v}")


def validate_config(cfg: Config) -> None:
    """Validate study specification contracts on a loaded config."""
    n = cfg.model.n
    if n < 4 or n % 2 != 0:
        raise ValueError(f"model.n must be even and >= 4; got {n}")
    if cfg.model.dtype != "float64":
        raise ValueError("model.dtype must be float64")
    h = cfg.model.dead_time
    if not math.isfinite(h) or h < 0.0:
        raise ValueError(f"model.dead_time must be finite and nonnegative; got {h}")

    _require_nonnegative(cfg.grid.kappa, name="grid.kappa")
    _require_nonnegative(cfg.grid.rho, name="grid.rho")
    _require_strictly_increasing(cfg.grid.kappa, name="grid.kappa")
    _require_strictly_increasing(cfg.grid.rho, name="grid.rho")

    r = cfg.search.default_radius
    if r < 0 or int(r) != r:
        raise ValueError(f"search.default_radius must be a nonnegative integer; got {r}")
    for rr in cfg.search.sweep_radii:
        if rr < 0:
            raise ValueError(f"search.sweep_radii must be nonnegative; got {rr}")
    _require_nonnegative(cfg.search.sweep_dead_times, name="search.sweep_dead_times")
    if cfg.search.max_unordered_pairs <= 0:
        raise ValueError("search.max_unordered_pairs must be positive")
    if cfg.search.tie_tolerance < 0.0:
        raise ValueError("search.tie_tolerance must be nonnegative")

    for label, sched in (
        ("menus.fixed_abba", cfg.menus.fixed_abba),
        *[(f"menus.point_pair[{i}]", s) for i, s in enumerate(cfg.menus.point_pair)],
        *[(f"menus.bounded_pair[{i}]", s) for i, s in enumerate(cfg.menus.bounded_pair)],
    ):
        _validate_schedule_string(sched, n=n, name=label)


def _validate_schedule_string(sched: str, *, n: int, name: str) -> None:
    if len(sched) != n:
        raise ValueError(f"{name} length must equal n={n}; got {len(sched)}")
    symbols = set(sched)
    if symbols - {"A", "B"}:
        raise ValueError(f"{name} must use only symbols A and B; got {sorted(symbols)}")
    if symbols != {"A", "B"}:
        raise ValueError(f"{name} must contain both A and B")
    n_a = sched.count("A")
    if n_a != n // 2:
        raise ValueError(f"{name} must be balanced ({n // 2} A and {n // 2} B); got {n_a} A")


def config_from_mapping(data: Mapping[str, Any], *, source_path: Path | None = None) -> Config:
    model_raw = data["model"]
    grid_raw = data["grid"]
    search_raw = data["search"]
    menus_raw = data["menus"]
    reporting_raw = data.get("reporting", {})

    cfg = Config(
        model=ModelConfig(
            n=_as_int(model_raw["n"], name="model.n"),
            dead_time=float(model_raw["dead_time"]),
            dtype=str(model_raw.get("dtype", "float64")),
        ),
        grid=GridConfig(
            kappa=_as_float_tuple(grid_raw["kappa"], name="grid.kappa"),
            rho=_as_float_tuple(grid_raw["rho"], name="grid.rho"),
        ),
        search=SearchConfig(
            default_radius=_as_int(
                search_raw["default_radius"], name="search.default_radius"
            ),
            sweep_dead_times=_as_float_tuple(
                search_raw["sweep_dead_times"], name="search.sweep_dead_times"
            ),
            sweep_radii=_as_int_tuple(search_raw["sweep_radii"], name="search.sweep_radii"),
            max_unordered_pairs=int(search_raw["max_unordered_pairs"]),
            tie_tolerance=float(search_raw.get("tie_tolerance", 1e-15)),
        ),
        menus=MenusConfig(
            fixed_abba=str(menus_raw["fixed_abba"]),
            point_pair=tuple(str(s) for s in menus_raw["point_pair"]),
            bounded_pair=tuple(str(s) for s in menus_raw["bounded_pair"]),
        ),
        reporting=ReportingConfig(
            label=str(reporting_raw.get("label", "model_prediction")),
            comparison_title=str(
                reporting_raw.get("comparison_title", "QuantumLens V2 numerical comparison")
            ),
        ),
        source_path=source_path,
    )
    validate_config(cfg)
    return cfg


def load_config(path: str | Path) -> Config:
    """Load and validate a TOML config file."""
    path = Path(path)
    with path.open("rb") as f:
        data = tomllib.load(f)
    try:
        return config_from_mapping(data, source_path=path.resolve())
    except KeyError as exc:
        raise ValueError(f"{path}: missing config entry {exc}") from exc


def default_config_path() -> Path:
    """Locate the default V2 config.

    Search order:
    1. ``./configs/v2.toml`` from the current working directory
    2. The copy shipped with the package (identical to ``configs/v2.toml``)
    """
    cwd_candidate = Path.cwd() / "configs" / "v2.toml"
    if cwd_candidate.is_file():
        return cwd_candidate.resolve()
    return Path(__file__).resolve().parent / "data" / "v2.toml"
