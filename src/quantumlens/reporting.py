"""Artifacts for reproduce / sweep / recommend (model predictions only)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

Float64Array = NDArray[np.float64]


def ensure_out_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_summary_json(path: Path, payload: Mapping[str, Any]) -> None:
    data = dict(payload)
    data.setdefault("label", "model_prediction")
    data.setdefault(
        "disclaimer",
        "All values are numerical model predictions, not sensor readings.",
    )
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_designs_csv(
    path: Path,
    *,
    schedules: Sequence[str],
    gains: Float64Array,
) -> None:
    """designs.csv: schedule, switches M, G, A, ||w||^2."""
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["schedule", "switches", "curvature_gain_G", "transient_gain_A", "weight_norm_sq"])
        for sched, row in zip(schedules, gains):
            w.writerow(
                [
                    sched,
                    int(row[2]),
                    f"{float(row[0]):.16g}",
                    f"{float(row[1]):.16g}",
                    f"{float(row[3]):.16g}",
                ]
            )


def write_policy_csv(
    path: Path,
    *,
    kappa: Sequence[float],
    rho: Sequence[float],
    chosen_schedules: Sequence[str],
    cell_regret: Sequence[float],
) -> None:
    """policy.csv: estimate cell → chosen robust preset and worst relative regret."""
    n_rho = len(rho)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "kappa_index",
                "rho_index",
                "kappa",
                "rho",
                "selected_schedule",
                "worst_relative_regret",
                "label",
            ]
        )
        for q, (sched, regret) in enumerate(zip(chosen_schedules, cell_regret)):
            ik, ir = divmod(q, n_rho)
            w.writerow(
                [
                    ik,
                    ir,
                    f"{float(kappa[ik]):.16g}",
                    f"{float(rho[ir]):.16g}",
                    sched,
                    f"{float(regret):.16g}",
                    "model_prediction",
                ]
            )


def write_comparison_markdown(path: Path, *, title: str, rows: Sequence[Mapping[str, Any]]) -> None:
    lines = [
        f"# {title}",
        "",
        "All figures are **model predictions** from the normalized linear measurement",
        "model in the study specification. They are not sensor readings or hardware validations.",
        "",
        "| Control | Selector | Radius | Max relative regret (raw) | ≈ percent |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        raw = float(row["regret"])
        lines.append(
            f"| {row['control']} | {row['selector']} | {row['radius']} | "
            f"{raw:.16g} | {100.0 * raw:.4f}% |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Relative regret uses each true cell’s own oracle minimum, then a max",
            "  over the ℓ∞ neighborhood of the estimate.",
            "- Tie policy: left-first menu listing; objective values are authoritative,",
            "  schedule-pair identity need not be unique.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_sweep_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fieldnames = [
        "dead_time",
        "radius",
        "fixed_regret",
        "pair_regret",
        "unrestricted_regret",
        "pair_schedule_i",
        "pair_schedule_j",
        "label",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            payload = dict(row)
            payload.setdefault("label", "model_prediction")
            w.writerow(payload)


def write_menu_size_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """menu_size.csv: optimal worst-case regret for each radius and menu size."""
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def percent(raw: float) -> float:
    return 100.0 * float(raw)
