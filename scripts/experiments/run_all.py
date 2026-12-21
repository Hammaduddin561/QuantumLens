#!/usr/bin/env python3
"""Orchestrate QuantumLens V2 numerical experiments (model predictions only).

Exact commands (from repo root, with .venv active):

  python -m quantumlens reproduce --config configs/v2.toml --out runs/experiments/base
  python -m quantumlens sweep --config configs/v2.toml --out runs/experiments/sensitivity
  python scripts/experiments/ablations.py --config configs/v2.toml --out runs/experiments/ablation
  python scripts/experiments/make_figures.py --data runs/experiments/ablation --out docs/figures

No random seeds — the finite model is deterministic. Config: configs/v2.toml.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _run(cmd: list[str], cwd: Path) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--config", type=Path, default=None)
    args = p.parse_args(argv)
    repo = args.repo.resolve()
    cfg = args.config or (repo / "configs" / "v2.toml")
    py = sys.executable

    base = repo / "runs" / "experiments" / "base"
    sens = repo / "runs" / "experiments" / "sensitivity"
    abl = repo / "runs" / "experiments" / "ablation"
    figs = repo / "docs" / "figures"

    _run([py, "-m", "quantumlens", "reproduce", "--config", str(cfg), "--out", str(base)], repo)
    _run([py, "-m", "quantumlens", "sweep", "--config", str(cfg), "--out", str(sens)], repo)
    _run([py, str(repo / "scripts" / "experiments" / "ablations.py"), "--config", str(cfg), "--out", str(abl)], repo)
    _run(
        [
            py,
            str(repo / "scripts" / "experiments" / "make_figures.py"),
            "--data",
            str(abl),
            "--out",
            str(figs),
        ],
        repo,
    )

    meta = {
        "label": "model_prediction",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(cfg),
        "python": py,
        "commands": [
            f"{py} -m quantumlens reproduce --config {cfg} --out {base}",
            f"{py} -m quantumlens sweep --config {cfg} --out {sens}",
            f"{py} scripts/experiments/ablations.py --config {cfg} --out {abl}",
            f"{py} scripts/experiments/make_figures.py --data {abl} --out {figs}",
        ],
        "seeds": None,
        "note": "Deterministic finite model; no RNG seeds apply.",
        "opt_merge": "Optimization modules included in the V2 default configuration.",
    }
    meta_path = repo / "runs" / "experiments" / "run_manifest.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
