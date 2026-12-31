"""Invalid configuration rejection."""

from __future__ import annotations

import pytest

from quantumlens.config import (
    Config,
    GridConfig,
    MenusConfig,
    ModelConfig,
    ReportingConfig,
    SearchConfig,
    default_config_path,
    load_config,
    validate_config,
)


def _base(**overrides) -> Config:
    model = overrides.pop("model", None) or ModelConfig(n=12, dead_time=0.2, dtype="float64")
    grid = overrides.pop("grid", None) or GridConfig(
        kappa=(0.01, 0.05, 0.1, 0.2, 0.5, 1.0),
        rho=(0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8),
    )
    search = overrides.pop("search", None) or SearchConfig(
        default_radius=1,
        sweep_dead_times=(0.0, 0.2, 0.5),
        sweep_radii=(0, 1, 2, 6),
        max_unordered_pairs=500000,
        tie_tolerance=1e-15,
    )
    menus = overrides.pop("menus", None) or MenusConfig(
        fixed_abba="ABBAABBAABBA",
        point_pair=("AABBBBAAAABB", "ABAABBAABBAB"),
        bounded_pair=("AABBBAAABBBA", "ABBAABABBAAB"),
    )
    reporting = overrides.pop("reporting", None) or ReportingConfig(
        label="model_prediction",
        comparison_title="test",
    )
    return Config(model=model, grid=grid, search=search, menus=menus, reporting=reporting)


def test_valid_default_passes() -> None:
    validate_config(_base())


def test_odd_n_rejected() -> None:
    with pytest.raises(ValueError, match="even"):
        validate_config(_base(model=ModelConfig(n=11, dead_time=0.2, dtype="float64")))


def test_non_increasing_kappa_rejected() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_config(
            _base(
                grid=GridConfig(
                    kappa=(0.01, 0.05, 0.05, 0.2, 0.5, 1.0),
                    rho=(0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8),
                )
            )
        )


def test_negative_dead_time_rejected() -> None:
    with pytest.raises(ValueError, match="dead_time"):
        validate_config(_base(model=ModelConfig(n=12, dead_time=-0.1, dtype="float64")))


def test_negative_radius_rejected() -> None:
    with pytest.raises(ValueError, match="radius"):
        validate_config(
            _base(
                search=SearchConfig(
                    default_radius=-1,
                    sweep_dead_times=(0.0,),
                    sweep_radii=(0,),
                    max_unordered_pairs=10,
                    tie_tolerance=1e-15,
                )
            )
        )


def test_unbalanced_menu_rejected() -> None:
    with pytest.raises(ValueError, match="balanced|both A and B"):
        validate_config(
            _base(
                menus=MenusConfig(
                    # Both symbols present but 7 A / 5 B — not balanced.
                    fixed_abba="AAAAAAABBBBB",
                    point_pair=("AABBBBAAAABB", "ABAABBAABBAB"),
                    bounded_pair=("AABBBAAABBBA", "ABBAABABBAAB"),
                )
            )
        )


def test_wrong_dtype_rejected() -> None:
    with pytest.raises(ValueError, match="float64"):
        validate_config(_base(model=ModelConfig(n=12, dead_time=0.2, dtype="float32")))


def _write_variant(tmp_path, old: str, new: str):
    text = default_config_path().read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "variant.toml"
    path.write_text(text.replace(old, new), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("dead_time = 0.2", "dead_time = inf", "finite"),
        ("kappa = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]", "kappa = [0.01, inf]", "finite"),
        ("default_radius = 1", "default_radius = 1.9", "integer"),
        ("sweep_radii = [0, 1, 2, 6]", "sweep_radii = [0, 1.5]", "integer"),
    ],
)
def test_non_finite_and_fractional_values_rejected(tmp_path, old, new, message) -> None:
    with pytest.raises(ValueError, match=message):
        load_config(_write_variant(tmp_path, old, new))


def test_missing_entry_named(tmp_path) -> None:
    with pytest.raises(ValueError, match="dead_time"):
        load_config(_write_variant(tmp_path, "dead_time = 0.2\n", ""))


def test_packaged_config_matches_repository(repo_root, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    packaged = default_config_path()
    assert packaged.read_bytes() == (repo_root / "configs" / "v2.toml").read_bytes()
