#!/usr/bin/env python3
"""Joint design at longer block lengths on one cloud GPU (model predictions only).

    pip install modal
    modal run scripts/experiments/block_length.py --lengths 12,14,16

Needs a Modal account and costs money. With your own NVIDIA GPU, use
``python -m quantumlens design --device cuda`` instead.
"""

from __future__ import annotations

import json

import modal

COMMIT = "676300e05ad104cb53e298fb0e214897c99a5edc"  # version installed on the GPU machine
KAPPA = (0.01, 0.05, 0.1, 0.2, 0.5, 1.0)
RHO = (0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8)
DEAD_TIME = 0.2
RADIUS = 1

app = modal.App(
    "quantumlens-block-length",
    image=modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "quantumlens[gpu] @ "
        f"https://github.com/Hammaduddin561/QuantumLens/archive/{COMMIT}.tar.gz"
    )
    .env({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}),
)


@app.function(gpu="A100-40GB", cpu=4.0, memory=16384, timeout=1800, max_containers=1)
def study(lengths: list[int]) -> list[dict]:
    """Best menus of one to three schedules, with OLS and with joint weights."""
    import time

    import numpy as np

    from quantumlens.batch import solve_envelope
    from quantumlens.estimators import batch_gains
    from quantumlens.menus import best_menu
    from quantumlens.neighborhood import all_neighborhoods
    from quantumlens.risk import robust_envelope
    from quantumlens.schedules import enumerate_balanced_schedules, schedule_to_string
    from quantumlens.uncertainty import cost_at

    K, R = np.repeat(KAPPA, len(RHO)), np.tile(RHO, len(KAPPA))
    cells = all_neighborhoods(RADIUS, len(KAPPA), len(RHO))
    results = []
    for n in lengths:
        schedules = enumerate_balanced_schedules(n)
        C = cost_at(batch_gains(schedules), K, R, DEAD_TIME, n)
        oracle = C.min(axis=0)
        started = time.perf_counter()
        joint = solve_envelope(n, KAPPA, RHO, RADIUS, DEAD_TIME, oracle[None], device="cuda")
        out: dict = {
            "n": n,
            "schedules": len(schedules),
            "gpu_seconds": time.perf_counter() - started,
        }
        for name, envelope in (("ols", robust_envelope(C / oracle - 1, cells)), ("joint", joint)):
            menus = [best_menu(envelope, size) for size in (1, 2, 3)]
            out[name] = {
                "worst_regret": [m.value for m in menus],
                "menus": [[schedule_to_string(schedules[i]) for i in m.indices] for m in menus],
                "all_schedules": float(envelope.min(axis=0).max()),
            }
        print(json.dumps(out), flush=True)
        results.append(out)
    return results


@app.local_entrypoint()
def main(lengths: str = "12,14,16") -> None:
    print(json.dumps(study.remote([int(n) for n in lengths.split(",")]), indent=2))
