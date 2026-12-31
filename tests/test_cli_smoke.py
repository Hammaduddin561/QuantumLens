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


def test_reproduce_skips_targets_for_other_configs(repo_root, tmp_path: Path) -> None:
    text = default_config_path().read_text(encoding="utf-8")
    cfg = tmp_path / "h05.toml"
    cfg.write_text(text.replace("dead_time = 0.2", "dead_time = 0.5"), encoding="utf-8")
    proc = _run(["reproduce", "--config", str(cfg), "--out", str(tmp_path / "o")], repo_root)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "checks_pass=n/a" in proc.stdout
    summary = json.loads((tmp_path / "o" / "summary.json").read_text(encoding="utf-8"))
    assert summary["reference_applicable"] is False
    assert summary["checks_pass"] is None


def test_menu_size_smoke(repo_root, tmp_path: Path) -> None:
    proc = _run(["menu-size", "--out", str(tmp_path)], repo_root)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = (tmp_path / "menu_size.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + 8 + 5 + 2 + 1
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["sufficient_menu_size_by_radius"] == {"0": 8, "1": 5, "2": 2, "6": 1}


def test_recommend_menu_size(repo_root) -> None:
    args = ["recommend", "--kappa", "0.2", "--rho", "0.4"]
    default, two, three, zero = (
        _run(args + extra, repo_root)
        for extra in ([], ["--menu-size", "2"], ["--menu-size", "3"], ["--menu-size", "0"])
    )
    assert default.returncode == two.returncode == three.returncode == 0
    assert default.stdout == two.stdout
    menu = next(ln for ln in three.stdout.splitlines() if "menu=(" in ln)
    assert menu.count(",") == 2
    assert zero.returncode != 0


def test_errors_are_reported_without_traceback(repo_root, tmp_path: Path) -> None:
    proc = _run(["recommend", "--config", str(tmp_path / "no.toml"), "--kappa", "1", "--rho", "0"], repo_root)
    assert proc.returncode == 2
    assert proc.stderr.startswith("quantumlens: error:")
    assert "Traceback" not in proc.stderr
