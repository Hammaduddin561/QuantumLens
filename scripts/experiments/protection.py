#!/usr/bin/env python3
"""What does protection against a wrong noise model cost? (model predictions only)

Designs one pair per protection level ``x``, covering noise correlation and
transient tail up to ``x``, then evaluates it when the true values reach each
level. Regret is relative to the best OLS schedule under the true conditions.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from misspecification import true_costs
from quantumlens.batch import solve_envelope
from quantumlens.config import default_config_path, load_config
from quantumlens.design import build_policy, design_envelope, oracle_costs, scenario_corners
from quantumlens.estimators import contrast_weights
from quantumlens.neighborhood import all_neighborhoods
from quantumlens.schedules import enumerate_balanced_schedules, schedule_to_string

SAMPLES = 4  # true values tested per axis, from 0 to the level


def worst_regret(policy, schedules, ols, K, R, h, level, neighborhoods) -> float:
    """Largest regret with both true values anywhere on a grid up to ``level``."""
    worst = 0.0
    for phi in np.unique(np.linspace(0.0, level, SAMPLES)):
        for tail in np.unique(np.linspace(0.0, level, SAMPLES)):
            best = true_costs(schedules, ols, K, R, h, phi=phi, tail=tail).min(axis=0)
            chosen = schedules[list(policy.chosen)]
            regret = true_costs(chosen, policy.weights, K, R, h, phi=phi, tail=tail) / best - 1.0
            worst = max(worst, max(regret[q, near].max() for q, near in enumerate(neighborhoods)))
    return float(worst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(default_config_path()))
    parser.add_argument("--out", default="runs/protection")
    parser.add_argument("--levels", default="0,0.1,0.2,0.3,0.4,0.5,0.6")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    levels = [float(x) for x in args.levels.split(",")]
    cfg = load_config(args.config)
    n, h, radius = cfg.model.n, cfg.model.dead_time, cfg.search.default_radius
    kappa, rho = cfg.grid.kappa, cfg.grid.rho
    schedules = enumerate_balanced_schedules(n)
    ols = np.stack([contrast_weights(s) for s in schedules])
    K, R = np.repeat(kappa, len(rho)), np.tile(rho, len(kappa))
    neighborhoods = all_neighborhoods(radius, len(kappa), len(rho))
    rows = []
    with ProcessPoolExecutor() as pool:
        for level in levels:
            corners = scenario_corners(level, level)
            oracle = oracle_costs(n, kappa, rho, h, "v2", pool, corners)
            if args.device == "cuda":
                E = solve_envelope(n, kappa, rho, radius, h, oracle, corners, device="cuda")
            else:
                E = design_envelope(n, kappa, rho, radius, h, oracle, pool, corners)
            policy = build_policy(E, 2, n, kappa, rho, radius, h, oracle, corners)
            row = {
                "protection": level,
                "menu": [schedule_to_string(schedules[i]) for i in policy.menu],
                "worst_regret": {
                    str(t): worst_regret(policy, schedules, ols, K, R, h, t, neighborhoods)
                    for t in levels
                },
            }
            rows.append(row)
            print(level, *(f"{100 * v:6.2f}%" for v in row["worst_regret"].values()), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "protection.json").write_text(
        json.dumps({"label": "model_prediction", "levels": levels, "rows": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
