"""Command-line interface: reproduce | sweep | recommend."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from quantumlens import __version__
from quantumlens.config import Config, default_config_path, load_config
from quantumlens.estimators import batch_gains, cost_matrix
from quantumlens.neighborhood import (
    all_neighborhoods,
    cell_parameters,
    locate_cell,
    n_cells,
)
from quantumlens.optimization import evaluate_objectives, unordered_pair_count
from quantumlens.reporting import (
    ensure_out_dir,
    percent,
    write_comparison_markdown,
    write_designs_csv,
    write_policy_csv,
    write_summary_json,
    write_sweep_csv,
)
from quantumlens.risk import menu_selector_regret, relative_regret, robust_envelope
from quantumlens.schedules import (
    enumerate_balanced_schedules,
    find_schedule_index,
    schedule_to_string,
)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="quantumlens",
        description=(
            "QuantumLens V2 numerical minimax-regret scheduling "
            "(model predictions only)."
        ),
    )
    p.add_argument("--version", action="version", version=f"quantumlens {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--config",
            type=Path,
            default=None,
            help="Path to TOML config (default: configs/v2.toml)",
        )

    pr = sub.add_parser("reproduce", help="Reproduce PAPER baselines and write artifacts")
    add_common(pr)
    pr.add_argument("--out", type=Path, required=True, help="Output directory")
    pr.set_defaults(func=cmd_reproduce)

    ps = sub.add_parser("sweep", help="Sensitivity sweep over dead time and radius")
    add_common(ps)
    ps.add_argument("--out", type=Path, required=True, help="Output directory")
    ps.set_defaults(func=cmd_sweep)

    pc = sub.add_parser("recommend", help="Recommend a schedule for a supported grid cell")
    add_common(pc)
    pc.add_argument("--kappa", type=float, required=True, help="Curvature bound K on the grid")
    pc.add_argument("--rho", type=float, required=True, help="Transient bound R on the grid")
    pc.add_argument(
        "--radius",
        type=int,
        default=None,
        help="Neighborhood radius (default: config search.default_radius)",
    )
    pc.set_defaults(func=cmd_recommend)
    return p


def _resolve_config(path: Path | None) -> Config:
    cfg_path = path if path is not None else default_config_path()
    return load_config(cfg_path)


def _prepare_model(cfg: Config, dead_time: float) -> dict[str, Any]:
    n = cfg.model.n
    schedules = enumerate_balanced_schedules(n)
    gains = batch_gains(schedules)
    kappa = np.asarray(cfg.grid.kappa, dtype=np.float64)
    rho = np.asarray(cfg.grid.rho, dtype=np.float64)
    C = cost_matrix(gains, kappa, rho, dead_time, n)
    L = relative_regret(C)
    return {
        "n": n,
        "schedules": schedules,
        "gains": gains,
        "kappa": kappa,
        "rho": rho,
        "cost": C,
        "regret": L,
        "dead_time": float(dead_time),
        "n_schedules": int(schedules.shape[0]),
        "n_cells": int(n_cells(cfg.grid.kappa, cfg.grid.rho)),
        "n_pairs": unordered_pair_count(int(schedules.shape[0])),
    }


def _envelope_at(model: dict[str, Any], radius: int) -> np.ndarray:
    n_kappa = int(model["kappa"].shape[0])
    n_rho = int(model["rho"].shape[0])
    neighborhoods = all_neighborhoods(radius, n_kappa, n_rho)
    return robust_envelope(model["regret"], neighborhoods)


def cmd_reproduce(args: argparse.Namespace) -> int:
    cfg = _resolve_config(args.config)
    out = ensure_out_dir(args.out)
    h = cfg.model.dead_time
    radius = cfg.search.default_radius
    model = _prepare_model(cfg, h)

    E_r = _envelope_at(model, radius)
    E_0 = _envelope_at(model, 0)

    search = evaluate_objectives(
        E_r,
        max_unordered_pairs=cfg.search.max_unordered_pairs,
        tie_tolerance=cfg.search.tie_tolerance,
    )
    search_r0 = evaluate_objectives(
        E_0,
        max_unordered_pairs=cfg.search.max_unordered_pairs,
        tie_tolerance=cfg.search.tie_tolerance,
    )

    schedules = model["schedules"]
    abba_idx = find_schedule_index(schedules, cfg.menus.fixed_abba)
    point_idx = [find_schedule_index(schedules, s) for s in cfg.menus.point_pair]
    bounded_idx = [find_schedule_index(schedules, s) for s in cfg.menus.bounded_pair]

    # Crossed menu × selector controls at evaluation radius.
    tie = cfg.search.tie_tolerance
    p_point, _ = menu_selector_regret(E_0, E_r, point_idx, tie_tolerance=tie)
    p_robust, p_chosen = menu_selector_regret(E_r, E_r, point_idx, tie_tolerance=tie)
    b_point, _ = menu_selector_regret(E_0, E_r, bounded_idx, tie_tolerance=tie)
    b_robust, b_chosen = menu_selector_regret(E_r, E_r, bounded_idx, tie_tolerance=tie)

    abba_regret = float(E_r[abba_idx].max())

    comparison_rows = [
        {
            "control": "Fixed ABBA",
            "selector": "Constant",
            "radius": radius,
            "regret": abba_regret,
        },
        {
            "control": "Optimized fixed (V1)",
            "selector": "Constant",
            "radius": radius,
            "regret": search.fixed,
        },
        {
            "control": "Menu P (PAPER)",
            "selector": "Point",
            "radius": radius,
            "regret": p_point,
        },
        {
            "control": "Menu P (PAPER)",
            "selector": "Robust",
            "radius": radius,
            "regret": p_robust,
        },
        {
            "control": "Menu B (PAPER)",
            "selector": "Point",
            "radius": radius,
            "regret": b_point,
        },
        {
            "control": "Menu B (PAPER)",
            "selector": "Robust",
            "radius": radius,
            "regret": b_robust,
        },
        {
            "control": "Optimized pair (V2)",
            "selector": "Robust",
            "radius": radius,
            "regret": search.pair.value,
        },
        {
            "control": "Optimized pair (V2 @ r=0)",
            "selector": "Point",
            "radius": 0,
            "regret": search_r0.pair.value,
        },
        {
            "control": "Unrestricted (V∞)",
            "selector": "Robust",
            "radius": radius,
            "regret": search.unrestricted,
        },
    ]

    # Policy from Menu B robust selector (bounded design).
    policy_schedules = [schedule_to_string(schedules[int(i)]) for i in b_chosen]
    policy_regret = [float(E_r[int(i), q]) for q, i in enumerate(b_chosen)]

    # designs.csv: reference menus + optimized pair (not all 924 — keep artifact small).
    design_strings = []
    design_rows = []
    seen: set[str] = set()
    for label_sched in (
        cfg.menus.fixed_abba,
        *cfg.menus.point_pair,
        *cfg.menus.bounded_pair,
        schedule_to_string(schedules[search.pair.i]),
        schedule_to_string(schedules[search.pair.j]),
        schedule_to_string(schedules[search.fixed_index]),
    ):
        if label_sched in seen:
            continue
        seen.add(label_sched)
        idx = find_schedule_index(schedules, label_sched)
        design_strings.append(label_sched)
        design_rows.append(model["gains"][idx])
    design_gains = np.stack(design_rows, axis=0)

    targets = {
        "fixed": 0.4785762968434992,
        "exact_pair": 0.12057316124540662,
        "bounded_pair": 0.2650237532303543,
        "naive_P_point_r1": 0.905898465155844,
    }
    computed = {
        "fixed": search.fixed,
        "exact_pair": search_r0.pair.value,
        "bounded_pair": search.pair.value,
        "naive_P_point_r1": p_point,
    }
    deltas = {k: abs(computed[k] - targets[k]) for k in targets}

    summary = {
        "version": __version__,
        "label": cfg.reporting.label,
        "config": str(cfg.source_path) if cfg.source_path else None,
        "model": {
            "n": model["n"],
            "dead_time": h,
            "n_schedules": model["n_schedules"],
            "n_cells": model["n_cells"],
            "n_unordered_pairs_incl_repeats": model["n_pairs"],
            "dtype": "float64",
        },
        "objectives": {
            "radius": radius,
            "fixed_V1": search.fixed,
            "fixed_schedule": schedule_to_string(schedules[search.fixed_index]),
            "exact_pair_V2_r0": search_r0.pair.value,
            "exact_pair_schedules": [
                schedule_to_string(schedules[search_r0.pair.i]),
                schedule_to_string(schedules[search_r0.pair.j]),
            ],
            "bounded_pair_V2": search.pair.value,
            "bounded_pair_schedules": [
                schedule_to_string(schedules[search.pair.i]),
                schedule_to_string(schedules[search.pair.j]),
            ],
            "unrestricted_Vinf": search.unrestricted,
            "fixed_abba_regret": abba_regret,
        },
        "crossed_controls": {
            "menu_P_point": p_point,
            "menu_P_robust": p_robust,
            "menu_B_point": b_point,
            "menu_B_robust": b_robust,
        },
        "reference_targets_h0p2": targets,
        "reference_deltas": deltas,
        "reference_tolerance": 1e-8,
        "checks_pass": all(d <= 1e-8 for d in deltas.values()),
        "tie_policy": {
            "tolerance": cfg.search.tie_tolerance,
            "selector": "left-first menu listing",
            "pair_identity": "not assumed unique",
        },
    }

    write_summary_json(out / "summary.json", summary)
    write_designs_csv(out / "designs.csv", schedules=design_strings, gains=design_gains)
    write_policy_csv(
        out / "policy.csv",
        kappa=cfg.grid.kappa,
        rho=cfg.grid.rho,
        chosen_schedules=policy_schedules,
        cell_regret=policy_regret,
    )
    write_comparison_markdown(
        out / "comparison.md",
        title=cfg.reporting.comparison_title,
        rows=comparison_rows,
    )

    print("QuantumLens reproduce — model predictions only")
    print(f"  n={model['n']} schedules={model['n_schedules']} cells={model['n_cells']} pairs={model['n_pairs']}")
    print(f"  fixed V1 (r={radius}): {search.fixed:.16g}  (Δ target {deltas['fixed']:.3e})")
    print(f"  exact pair (r=0):      {search_r0.pair.value:.16g}  (Δ target {deltas['exact_pair']:.3e})")
    print(f"  bounded pair (r={radius}): {search.pair.value:.16g}  (Δ target {deltas['bounded_pair']:.3e})")
    print(f"  Menu P point@r{radius}:  {p_point:.16g}  (Δ target {deltas['naive_P_point_r1']:.3e})")
    print(f"  wrote {out}/{{summary.json,policy.csv,designs.csv,comparison.md}}")
    print(f"  checks_pass={summary['checks_pass']}")
    return 0 if summary["checks_pass"] else 1


def cmd_sweep(args: argparse.Namespace) -> int:
    cfg = _resolve_config(args.config)
    out = ensure_out_dir(args.out)
    rows: list[dict[str, Any]] = []

    # Enumerate schedules once; rebuild costs per dead time.
    base = _prepare_model(cfg, cfg.model.dead_time)
    schedules = base["schedules"]
    gains = base["gains"]
    kappa = base["kappa"]
    rho = base["rho"]
    n = base["n"]

    for h in cfg.search.sweep_dead_times:
        C = cost_matrix(gains, kappa, rho, float(h), n)
        L = relative_regret(C)
        model = {
            "kappa": kappa,
            "rho": rho,
            "regret": L,
            "schedules": schedules,
        }
        for radius in cfg.search.sweep_radii:
            E = _envelope_at(model, int(radius))
            result = evaluate_objectives(
                E,
                max_unordered_pairs=cfg.search.max_unordered_pairs,
                tie_tolerance=cfg.search.tie_tolerance,
            )
            rows.append(
                {
                    "dead_time": f"{float(h):.16g}",
                    "radius": int(radius),
                    "fixed_regret": f"{result.fixed:.16g}",
                    "pair_regret": f"{result.pair.value:.16g}",
                    "unrestricted_regret": f"{result.unrestricted:.16g}",
                    "pair_schedule_i": schedule_to_string(schedules[result.pair.i]),
                    "pair_schedule_j": schedule_to_string(schedules[result.pair.j]),
                    "label": "model_prediction",
                }
            )
            print(
                f"h={h:g} r={radius}: fixed={percent(result.fixed):.4f}% "
                f"pair={percent(result.pair.value):.4f}% "
                f"unrest={percent(result.unrestricted):.4f}% "
                f"(model predictions)"
            )

    write_sweep_csv(out / "sensitivity.csv", rows)
    write_summary_json(
        out / "summary.json",
        {
            "version": __version__,
            "label": cfg.reporting.label,
            "command": "sweep",
            "rows": len(rows),
            "dead_times": list(cfg.search.sweep_dead_times),
            "radii": list(cfg.search.sweep_radii),
        },
    )
    print(f"wrote {out}/{{sensitivity.csv,summary.json}}")
    return 0


def cmd_recommend(args: argparse.Namespace) -> int:
    cfg = _resolve_config(args.config)
    radius = cfg.search.default_radius if args.radius is None else int(args.radius)
    if radius < 0:
        raise SystemExit("radius must be a nonnegative integer")

    try:
        q = locate_cell(args.kappa, args.rho, cfg.grid.kappa, cfg.grid.rho)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    model = _prepare_model(cfg, cfg.model.dead_time)
    E = _envelope_at(model, radius)
    schedules = model["schedules"]

    # Prefer optimized bounded pair for this radius; fall back to searching V2.
    search = evaluate_objectives(
        E,
        max_unordered_pairs=cfg.search.max_unordered_pairs,
        tie_tolerance=cfg.search.tie_tolerance,
    )
    menu = [search.pair.i, search.pair.j]
    _, chosen = menu_selector_regret(E, E, menu, tie_tolerance=cfg.search.tie_tolerance)
    s_idx = int(chosen[q])
    bound = float(E[s_idx, q])
    kappa_q, rho_q = cell_parameters(q, cfg.grid.kappa, cfg.grid.rho)
    sched = schedule_to_string(schedules[s_idx])

    print("QuantumLens recommend — model prediction only")
    print(f"  cell: kappa={kappa_q:g} rho={rho_q:g} (index {q})")
    print(f"  radius={radius} dead_time={cfg.model.dead_time}")
    print(f"  selected_schedule={sched}")
    print(f"  worst_relative_regret={bound:.16g} (~{percent(bound):.4f}%)")
    print(
        f"  menu=({schedule_to_string(schedules[menu[0]])}, "
        f"{schedule_to_string(schedules[menu[1]])})"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
