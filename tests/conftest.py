"""Shared fixtures for QuantumLens validation tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from quantumlens.config import default_config_path, load_config


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def cfg():
    return load_config(default_config_path())


@pytest.fixture(scope="session")
def kappa_rho(cfg):
    return (
        np.asarray(cfg.grid.kappa, dtype=np.float64),
        np.asarray(cfg.grid.rho, dtype=np.float64),
    )


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT
