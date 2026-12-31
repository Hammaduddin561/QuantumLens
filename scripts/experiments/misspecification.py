#!/usr/bin/env python3
"""Do tuned weights survive a wrong model? (model predictions only)

Policies are designed under the V2 assumptions and evaluated when one of them
fails. Regret is always relative to the best OLS schedule under the true
conditions, so 0% means as good as V2 could do with full knowledge.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from quantumlens.config import default_config_path, load_config
from quantumlens.design import build_policy, design_envelope, oracle_costs, scenario_corners
from quantumlens.estimators import batch_gains, contrast_weights, cost_matrix, integration_matrix
from quantumlens.menus import best_menu
from quantumlens.neighborhood import all_neighborhoods
from quantumlens.risk import relative_regret, robust_envelope
from quantumlens.robust_weights import noise_covariance
from quantumlens.schedules import enumerate_balanced_schedules, schedule_to_string

SCENARIOS = {
    "as designed": {},
    "noise correlation 0.3": {"phi": 0.3},
    "noise correlation 0.6": {"phi": 0.6},
    "noise correlation 0.8": {"phi": 0.8},
    "transient tail 0.3": {"tail": 0.3},
    "transient tail 0.6": {"tail": 0.6},
    "transient tail 1.0": {"tail": 1.0},
    "both 0.3": {"phi": 0.3, "tail": 0.3},
    "both 0.6": {"phi": 0.6, "tail": 0.6},
    "1/f noise share 0.25": {"flicker": 0.25},
    "1/f noise share 0.5": {"flicker": 0.5},
    "1/f noise share 1.0": {"flicker": 1.0},
    "K and R 1.5x larger": {"kscale": 1.5, "rscale": 1.5},
    "K and R 2x larger": {"kscale": 2.0, "rscale": 2.0},
    "K and R 4x larger": {"kscale": 4.0, "rscale": 4.0},
    "K 2x larger": {"kscale": 2.0},
    "R 2x larger": {"rscale": 2.0},
    "K and R 2x smaller": {"kscale": 0.5, "rscale": 0.5},
}


def true_costs(S, W, K, R, h, *, phi=0.0, tail=0.0, flicker=0.0, kscale=1.0, rscale=1.0):
    """Worst-case RMSE for paired rows of schedules ``S`` and weights ``W``.

    ``phi`` is the lag-one correlation of unit-variance AR(1) noise. ``tail`` is
    the bound on a second-sample transient, relative to the first sample.
    ``flicker`` is the 1/f share of the one-reading Allan variance.
    """
    n = S.shape[1]
    cov = noise_covariance(n, phi, flicker)
    switch = np.zeros_like(S)
    switch[:, 1:] = S[:, 1:] != S[:, :-1]
    bound = switch.copy()
    bound[:, 1:] += tail * switch[:, :-1]
    G = np.abs(W @ integration_matrix(n)).sum(axis=1)[:, None]
    A = (np.abs(W) * bound).sum(axis=1)[:, None]
    noise = np.einsum("ij,jk,ik->i", W, cov, W) / (1.0 - h * switch.sum(axis=1) / n)
    return np.sqrt((G * K * kscale + A * R * rscale) ** 2 + noise[:, None])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    cfg = load_config(args.config or default_config_path())
    n, h, kappa, rho = cfg.model.n, cfg.model.dead_time, cfg.grid.kappa, cfg.grid.rho
    radius = cfg.search.default_radius
    neigh = all_neighborhoods(radius, len(kappa), len(rho))
    schedules = enumerate_balanced_schedules(n)
    ols = np.stack([contrast_weights(s) for s in schedules])
    K, R = np.repeat(kappa, len(rho)), np.tile(rho, len(kappa))

    E_ols = robust_envelope(relative_regret(cost_matrix(batch_gains(schedules), kappa, rho, h, n)), neigh)
    # The hardened policy is also designed for correlation and tail up to 0.6.
    corners = scenario_corners(0.6, 0.6)
    pink = scenario_corners(0.0, 0.0, 1.0)  # white to pure 1/f noise
    oracle = oracle_costs(n, kappa, rho, h, "v2")
    hard_oracle = oracle_costs(n, kappa, rho, h, "v2", scenarios=corners)
    pink_oracle = oracle_costs(n, kappa, rho, h, "v2", scenarios=pink)
    with ProcessPoolExecutor() as pool:
        E = design_envelope(n, kappa, rho, radius, h, oracle, pool)
        E_hard = design_envelope(n, kappa, rho, radius, h, hard_oracle, pool, corners)
        E_pink = design_envelope(n, kappa, rho, radius, h, pink_oracle, pool, pink)
    policies = {}
    for size in (1, 2):
        menu = best_menu(E_ols, size).indices
        chosen = [menu[i] for i in E_ols[list(menu)].argmin(axis=0)]
        policies[f"ols_{size}"] = (chosen, ols[chosen])
        tuned = build_policy(E, size, n, kappa, rho, radius, h, oracle)
        policies[f"tuned_{size}"] = (list(tuned.chosen), tuned.weights)
    hard = build_policy(E_hard, 2, n, kappa, rho, radius, h, hard_oracle, corners)
    policies["hardened_2"] = (list(hard.chosen), hard.weights)
    flicker = build_policy(E_pink, 2, n, kappa, rho, radius, h, pink_oracle, pink)
    policies["flicker_2"] = (list(flicker.chosen), flicker.weights)

    table = {}
    for name, change in SCENARIOS.items():
        best = true_costs(schedules, ols, K, R, h, **change).min(axis=0)
        row = {}
        for policy, (chosen, W) in policies.items():
            L = true_costs(schedules[chosen], W, K, R, h, **change) / best - 1.0
            row[policy] = max(float(L[q, cells].max()) for q, cells in enumerate(neigh))
        table[name] = row
        print(f"{name:24s}" + "  ".join(f"{k}={100 * v:6.2f}%" for k, v in row.items()))

    # Truth between grid nodes: dense sampling of each neighbourhood box.
    def refine(axis):
        return np.concatenate([np.linspace(a, b, 20, endpoint=False) for a, b in zip(axis, axis[1:])] + [axis[-1:]])

    Kf, Rf = refine(kappa), refine(rho)
    KK, RR = np.repeat(Kf, len(Rf)), np.tile(Rf, len(Kf))
    best = true_costs(schedules, ols, KK, RR, h).min(axis=0)
    row = {}
    for policy, (chosen, W) in policies.items():
        L = true_costs(schedules[chosen], W, KK, RR, h) / best - 1.0
        worst = []
        for q, cells in enumerate(neigh):
            inside = (KK >= K[cells].min()) & (KK <= K[cells].max())
            inside &= (RR >= R[cells].min()) & (RR <= R[cells].max())
            worst.append(float(L[q, inside].max()))
        row[policy] = max(worst)
    table["truth between grid nodes (sampled)"] = row
    print("between grid nodes      " + "  ".join(f"{k}={100 * v:6.2f}%" for k, v in row.items()))

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "label": "model_prediction",
        "n": n,
        "dead_time": h,
        "radius": radius,
        "menus": {
            k: sorted({schedule_to_string(schedules[i]) for i in chosen})
            for k, (chosen, _) in policies.items()
        },
        "worst_regret": table,
    }
    path = args.out / "misspecification.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
