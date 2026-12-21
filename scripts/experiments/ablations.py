#!/usr/bin/env python3
"""Sensitivity + ablation studies for QuantumLens V2 (model predictions only).

Computes crossed menu/selector controls, radius/dead-time sweeps, and records
negative results / failure conditions documented in the study specification.
Does not rewrite core algorithms — calls package APIs only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from quantumlens.config import default_config_path, load_config
from quantumlens.estimators import batch_gains, cost_matrix
from quantumlens.neighborhood import all_neighborhoods, neighborhood_size_histogram
from quantumlens.optimization import evaluate_objectives
from quantumlens.risk import menu_selector_regret, relative_regret, robust_envelope
from quantumlens.schedules import enumerate_balanced_schedules, find_schedule_index, schedule_to_string

# reference acceptance oracles (for discrepancy logging only; not used as outputs).
reference = {
    "fixed": 0.4785762968434992,
    "exact_pair": 0.12057316124540662,
    "bounded_pair": 0.2650237532303543,
    "naive_P_point_r1": 0.905898465155844,
}
TOL = 1e-8


def _model(cfg, dead_time: float):
    n = cfg.model.n
    schedules = enumerate_balanced_schedules(n)
    gains = batch_gains(schedules)
    kappa = np.asarray(cfg.grid.kappa, dtype=np.float64)
    rho = np.asarray(cfg.grid.rho, dtype=np.float64)
    C = cost_matrix(gains, kappa, rho, float(dead_time), n)
    L = relative_regret(C)
    return schedules, gains, kappa, rho, L


def _envelope(L, radius: int, nK: int, nR: int):
    return robust_envelope(L, all_neighborhoods(int(radius), nK, nR))


def run_sensitivity(cfg, out_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for h in cfg.search.sweep_dead_times:
        schedules, _, kappa, rho, L = _model(cfg, h)
        nK, nR = len(kappa), len(rho)
        for r in cfg.search.sweep_radii:
            E = _envelope(L, r, nK, nR)
            res = evaluate_objectives(
                E,
                max_unordered_pairs=cfg.search.max_unordered_pairs,
                tie_tolerance=cfg.search.tie_tolerance,
            )
            rows.append(
                {
                    "label": "model_prediction",
                    "dead_time": float(h),
                    "radius": int(r),
                    "fixed_regret": res.fixed,
                    "pair_regret": res.pair.value,
                    "unrestricted_regret": res.unrestricted,
                    "pair_schedule_i": schedule_to_string(schedules[res.pair.i]),
                    "pair_schedule_j": schedule_to_string(schedules[res.pair.j]),
                    "search_mode": res.mode,
                    "candidates_searched": res.candidates_searched,
                    "fixed_pct": 100.0 * res.fixed,
                    "pair_pct": 100.0 * res.pair.value,
                    "unrestricted_pct": 100.0 * res.unrestricted,
                }
            )
    path = out_dir / "sensitivity_full.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def run_crossed_controls(cfg, out_dir: Path, *, dead_time: float = 0.2) -> list[dict[str, Any]]:
    schedules, _, kappa, rho, L = _model(cfg, dead_time)
    nK, nR = len(kappa), len(rho)
    E0 = _envelope(L, 0, nK, nR)
    E1 = _envelope(L, 1, nK, nR)
    tie = cfg.search.tie_tolerance
    menus = {
        "Fixed_ABBA": [find_schedule_index(schedules, cfg.menus.fixed_abba)],
        "Menu_P": [find_schedule_index(schedules, s) for s in cfg.menus.point_pair],
        "Menu_B": [find_schedule_index(schedules, s) for s in cfg.menus.bounded_pair],
        "All_924": list(range(schedules.shape[0])),
    }
    rows: list[dict[str, Any]] = []

    # Constant / fixed ABBA
    abba = menus["Fixed_ABBA"][0]
    rows.append(
        {
            "label": "model_prediction",
            "menu": "Fixed_ABBA",
            "selector": "Constant",
            "eval_radius": 1,
            "regret": float(E1[abba].max()),
            "note": "PAPER table baseline",
        }
    )

    for menu_name, idxs in menus.items():
        if menu_name == "Fixed_ABBA":
            continue
        if menu_name == "All_924":
            # Unrestricted robust = V_inf; point selector at r=1 eval uses L then E1
            point, _ = menu_selector_regret(E0, E1, idxs, tie_tolerance=tie)
            robust, _ = menu_selector_regret(E1, E1, idxs, tie_tolerance=tie)
        else:
            point, _ = menu_selector_regret(E0, E1, idxs, tie_tolerance=tie)
            robust, _ = menu_selector_regret(E1, E1, idxs, tie_tolerance=tie)
        rows.append(
            {
                "label": "model_prediction",
                "menu": menu_name,
                "selector": "Point",
                "eval_radius": 1,
                "regret": float(point),
                "note": "select on L(s,q); evaluate on N_1(q)",
            }
        )
        rows.append(
            {
                "label": "model_prediction",
                "menu": menu_name,
                "selector": "Robust",
                "eval_radius": 1,
                "regret": float(robust),
                "note": "select and evaluate on E_1",
            }
        )

    path = out_dir / "crossed_controls.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def run_neighborhood_stats(cfg, out_dir: Path) -> dict[str, Any]:
    nK, nR = len(cfg.grid.kappa), len(cfg.grid.rho)
    hist = {str(r): neighborhood_size_histogram(r, nK, nR) for r in (0, 1, 2, 6)}
    payload = {"label": "model_prediction", "n_kappa": nK, "n_rho": nR, "histograms": hist}
    (out_dir / "neighborhood_sizes.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def document_negative_results(
    sensitivity: list[dict[str, Any]],
    crossed: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    """Record failure conditions and negative/ablation findings (model-only)."""
    by_key = {(row["menu"], row["selector"]): row for row in crossed if "menu" in row}

    def get(menu: str, sel: str) -> float:
        return float(by_key[(menu, sel)]["regret"])

    p_point = get("Menu_P", "Point")
    p_robust = get("Menu_P", "Robust")
    b_robust = get("Menu_B", "Robust")
    fixed = float(by_key[("Fixed_ABBA", "Constant")]["regret"])

    # Sensitivity slices at h=0.2
    h02 = [r for r in sensitivity if abs(r["dead_time"] - 0.2) < 1e-15]
    h02_by_r = {int(r["radius"]): r for r in h02}

    findings = {
        "label": "model_prediction",
        "disclaimer": "All findings are numerical model predictions, not sensor readings.",
        "negative_results": [
            {
                "id": "naive_point_deployment",
                "summary": (
                    "Menu P optimized for exact calibration, deployed with a point selector "
                    "under radius-1 estimation error, reaches ~90.59% max relative regret."
                ),
                "value": p_point,
                "reference_target": reference["naive_P_point_r1"],
                "delta": abs(p_point - reference["naive_P_point_r1"]),
                "severity": "Do not trust point selection when calibration can be off by one grid step.",
            },
            {
                "id": "two_presets_meet_floor_at_r2",
                "summary": (
                    "At radius 2 (h=0.2), the best two-preset objective equals the unrestricted "
                    "floor — additional stored schedules cannot improve the discrete objective further."
                ),
                "pair": h02_by_r[2]["pair_regret"],
                "unrestricted": h02_by_r[2]["unrestricted_regret"],
                "implication": "Beyond this radius on this grid, menu size >2 does not reduce V2 vs V∞.",
            },
            {
                "id": "full_grid_radius_collapses_to_fixed",
                "summary": (
                    "At radius 6 the neighborhood is the entire grid for every estimate, so "
                    "V1 = V2 = V∞ (best fixed schedule suffices)."
                ),
                "fixed": h02_by_r[6]["fixed_regret"],
                "pair": h02_by_r[6]["pair_regret"],
                "unrestricted": h02_by_r[6]["unrestricted_regret"],
                "implication": "Two-preset adaptivity has no value when every estimate admits all cells.",
            },
            {
                "id": "selector_matters_as_much_as_menu",
                "summary": (
                    f"On Menu P at r=1, switching Point→Robust cuts regret by "
                    f"{100*(p_point-p_robust):.2f} percentage points; Menu P→B under Robust "
                    f"cuts a further {100*(p_robust-b_robust):.2f} points (PAPER separation)."
                ),
                "menu_P_point": p_point,
                "menu_P_robust": p_robust,
                "menu_B_robust": b_robust,
                "fixed_abba": fixed,
            },
        ],
        "failure_conditions": [
            "Off-grid (kappa, rho) inputs are rejected by recommend (no silent interpolation).",
            "Noise denominator requires h*M < n; schedules with too many switches at large h are invalid.",
            "Physical transfer of rankings requires Phase B of docs/validation.md; not validated here.",
            "Attaining drift witnesses may be unphysical — bound sharpness ≠ laboratory realism.",
        ],
        "reference_checks_h0p2": {
            "fixed": {
                "computed": h02_by_r[1]["fixed_regret"],
                "target": reference["fixed"],
                "abs_delta": abs(h02_by_r[1]["fixed_regret"] - reference["fixed"]),
                "pass": abs(h02_by_r[1]["fixed_regret"] - reference["fixed"]) <= TOL,
            },
            "exact_pair_r0": {
                "computed": h02_by_r[0]["pair_regret"],
                "target": reference["exact_pair"],
                "abs_delta": abs(h02_by_r[0]["pair_regret"] - reference["exact_pair"]),
                "pass": abs(h02_by_r[0]["pair_regret"] - reference["exact_pair"]) <= TOL,
            },
            "bounded_pair_r1": {
                "computed": h02_by_r[1]["pair_regret"],
                "target": reference["bounded_pair"],
                "abs_delta": abs(h02_by_r[1]["pair_regret"] - reference["bounded_pair"]),
                "pass": abs(h02_by_r[1]["pair_regret"] - reference["bounded_pair"]) <= TOL,
            },
            "naive_P_point_r1": {
                "computed": p_point,
                "target": reference["naive_P_point_r1"],
                "abs_delta": abs(p_point - reference["naive_P_point_r1"]),
                "pass": abs(p_point - reference["naive_P_point_r1"]) <= TOL,
            },
        },
    }
    (out_dir / "negative_results.json").write_text(
        json.dumps(findings, indent=2) + "\n", encoding="utf-8"
    )
    return findings


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    cfg = load_config(args.config or default_config_path())
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    sensitivity = run_sensitivity(cfg, out)
    crossed = run_crossed_controls(cfg, out)
    run_neighborhood_stats(cfg, out)
    findings = document_negative_results(sensitivity, crossed, out)

    summary = {
        "label": "model_prediction",
        "config": str(cfg.source_path),
        "n_sensitivity_rows": len(sensitivity),
        "n_crossed_rows": len(crossed),
        "checks_pass": all(v["pass"] for v in findings["reference_checks_h0p2"].values()),
        "artifacts": [
            "sensitivity_full.csv",
            "crossed_controls.csv",
            "neighborhood_sizes.json",
            "negative_results.json",
        ],
    }
    (out / "ablation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
