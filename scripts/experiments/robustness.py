#!/usr/bin/env python3
"""Stress tests of the V2 conclusions (model predictions only).

1. Block length: does the menu-size curve look the same for other n?
2. Off-grid truth: does regret grow between grid nodes?
3. Average-case and distributionally robust calibration error.
4. Estimator: minimax weights instead of the fixed OLS contrast.

Needs the ``experiments`` extra. Runs in about a minute.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quantumlens.config import default_config_path, load_config
from quantumlens.estimators import batch_gains, cost_matrix
from quantumlens.menus import best_menu, menu_size_curve, menu_value
from quantumlens.neighborhood import all_neighborhoods
from quantumlens.risk import menu_selector_regret, relative_regret, robust_envelope
from quantumlens.robust_weights import reweighted_cost_table, reweighted_envelope
from quantumlens.schedules import (
    enumerate_balanced_schedules,
    find_schedule_index,
    schedule_to_string,
)
from quantumlens.uncertainty import continuous_menu_regret, cvar_envelope

ALPHAS = (0.0, 0.5, 0.8, 1.0)


def _curve(E) -> list[float]:
    return [m.value for m in menu_size_curve(E)]


def block_length(cfg, h: float) -> dict[str, Any]:
    neigh = all_neighborhoods(1, len(cfg.grid.kappa), len(cfg.grid.rho))
    out = {}
    for n in (6, 8, 10, 12, 14, 16):
        gains = batch_gains(enumerate_balanced_schedules(n))
        L = relative_regret(cost_matrix(gains, cfg.grid.kappa, cfg.grid.rho, h, n))
        out[str(n)] = _curve(robust_envelope(L, neigh))
    return out


def off_grid_and_cvar(cfg, h: float) -> tuple[dict[str, Any], dict[str, Any]]:
    n, kappa, rho = cfg.model.n, cfg.grid.kappa, cfg.grid.rho
    gains = batch_gains(enumerate_balanced_schedules(n))
    L = relative_regret(cost_matrix(gains, kappa, rho, h, n))
    off_grid, cvar = {}, {}
    for r in (1, 2):
        neigh = all_neighborhoods(r, len(kappa), len(rho))
        E = robust_envelope(L, neigh)
        rows = []
        for menu in menu_size_curve(E):
            _, chosen = menu_selector_regret(E, E, menu.indices)
            lower, upper = continuous_menu_regret(gains, chosen, kappa, rho, r, h, n)
            rows.append({"grid": menu.value, "continuous_lower": lower, "continuous_upper": upper})
        off_grid[str(r)] = rows
        cvar[str(r)] = {
            f"{a:g}": [best_menu(cvar_envelope(L, neigh, a), m).value for m in range(1, 6)]
            for a in ALPHAS
        }
    return off_grid, cvar


def estimator(cfg, h: float) -> dict[str, Any]:
    """Compare estimators under two regret definitions.

    ``v2_oracle`` divides by the best OLS cost per cell, as V2 does.
    ``linear_oracle`` divides by the best cost over all schedules and weights.
    The ranking of methods can depend on this choice, so both are reported.
    """
    kappa, rho = cfg.grid.kappa, cfg.grid.rho
    schedules = enumerate_balanced_schedules(cfg.model.n)
    C, gap = reweighted_cost_table(schedules, kappa, rho, h)
    ols = C[:, -1]
    v2_oracle, linear_oracle = ols.min(axis=0), C.min(axis=(0, 1))
    menu_b = [find_schedule_index(schedules, x) for x in cfg.menus.bounded_pair]
    out: dict[str, Any] = {
        "worst_duality_gap_squared_cost": gap,
        "ols_oracle_excess_max": float((v2_oracle / linear_oracle - 1.0).max()),
        "ols_oracle_excess_median": float(np.median(v2_oracle / linear_oracle - 1.0)),
    }
    for name, oracle in (("v2_oracle", v2_oracle), ("linear_oracle", linear_oracle)):
        L = C / oracle - 1.0
        uncalibrated = L.max(axis=2)
        s = int(uncalibrated.min(axis=1).argmin())
        block: dict[str, Any] = {
            "one_schedule_one_weight_vector_no_calibration": {
                "regret": float(uncalibrated.min()),
                "schedule": schedule_to_string(schedules[s]),
            }
        }
        for r in (0, 1, 2):
            neigh = all_neighborhoods(r, len(kappa), len(rho))
            E_ols = robust_envelope(L[:, -1], neigh)
            E_new = reweighted_envelope(L, neigh)
            single = best_menu(E_new, 1)
            block[f"radius_{r}"] = {
                "ols": _curve(E_ols),
                "reweighted": _curve(E_new),
                "reweighted_single_schedule": schedule_to_string(schedules[single.indices[0]]),
                "menu_B_ols": menu_value(E_ols, menu_b),
                "menu_B_reweighted": menu_value(E_new, menu_b),
            }
        out[name] = block
    return out


def figure(results: dict[str, Any], out: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True, constrained_layout=True)
    for ax, (oracle, title) in zip(
        axes,
        (
            ("v2_oracle", "Regret against best least-squares schedule (V2)"),
            ("linear_oracle", "Regret against best linear estimator"),
        ),
    ):
        data = results["estimator"]["0.2"][oracle]["radius_1"]
        for key, label, color, offset in (
            ("ols", "Least-squares weights (V2)", "#b35c37", 9),
            ("reweighted", "Calibration-tuned minimax weights", "#1f4e5f", -16),
        ):
            y = 100.0 * np.array(data[key][:5])
            x = np.arange(1, len(y) + 1)
            ax.plot(x, y, marker="o", linewidth=2, color=color, label=label)
            for xi, yi in zip(x, y):
                ax.annotate(
                    f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(0, offset), ha="center"
                )
        ax.set_xticks(range(1, 6))
        ax.set_xlim(0.6, 5.4)
        ax.set_ylim(-3, 70)
        ax.set_xlabel("Schedules stored")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("Worst-case relative regret (%)")
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle("Effect of estimator weights (n = 12, h = 0.2, radius 1; model predictions)", fontsize=11)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_estimator_vs_menu.{ext}", dpi=300)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--figures", type=Path, default=None, help="Also write the figure here")
    args = p.parse_args(argv)
    cfg = load_config(args.config or default_config_path())
    args.out.mkdir(parents=True, exist_ok=True)
    h = 0.2

    with ProcessPoolExecutor() as pool:
        lengths = pool.submit(block_length, cfg, h)
        calibration = pool.submit(off_grid_and_cvar, cfg, h)
        weights = {f"{x:g}": pool.submit(estimator, cfg, x) for x in (0.0, 0.2, 0.5)}
        off_grid, cvar = calibration.result()
        results = {
            "label": "model_prediction",
            "dead_time": h,
            "menu_curve_by_block_length_r1": lengths.result(),
            "off_grid": off_grid,
            "cvar": cvar,
            "estimator": {k: f.result() for k, f in weights.items()},
        }
    path = args.out / "robustness.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    if args.figures is not None:
        args.figures.mkdir(parents=True, exist_ok=True)
        figure(results, args.figures)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
