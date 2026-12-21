"""CLI smoke tests for reproduce / sweep / recommend."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from quantumlens.config import default_config_path


def _run(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "quantumlens", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def test_reproduce_writes_artifacts(repo_root, tmp_path: Path) -> None:
    out = tmp_path / "base"
    cfg = default_config_path()
    proc = _run(["reproduce", "--config", str(cfg), "--out", str(out)], repo_root)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for name in ("summary.json", "policy.csv", "designs.csv", "comparison.md"):
        assert (out / name).is_file()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary.get("label") == "model_prediction"
    assert "model predictions" in str(summary.get("disclaimer", "")).lower()
    assert summary["checks_pass"] is True
    assert "model prediction" in (out / "comparison.md").read_text(encoding="utf-8").lower()


def test_recommend_supported_and_rejects_oob(repo_root) -> None:
    cfg = default_config_path()
    ok = _run(
        ["recommend", "--config", str(cfg), "--kappa", "0.2", "--rho", "0.4"],
        repo_root,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "model prediction" in ok.stdout.lower()
    assert "selected_schedule=" in ok.stdout

    bad = _run(
        ["recommend", "--config", str(cfg), "--kappa", "0.15", "--rho", "0.4"],
        repo_root,
    )
    assert bad.returncode != 0
    assert "unsupported cell" in (bad.stdout + bad.stderr).lower() or "not on the configured grid" in (
        bad.stdout + bad.stderr
    ).lower()


def test_sweep_smoke(repo_root, tmp_path: Path) -> None:
    out = tmp_path / "sensitivity"
    cfg = default_config_path()
    proc = _run(["sweep", "--config", str(cfg), "--out", str(out)], repo_root)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (out / "sensitivity.csv").is_file()
    text = (out / "sensitivity.csv").read_text(encoding="utf-8")
    # 3 dead times × 4 radii = 12 data rows + header
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    assert len(lines) == 13
