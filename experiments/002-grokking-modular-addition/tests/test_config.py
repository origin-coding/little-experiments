from __future__ import annotations

from dataclasses import replace

import pytest

from grokking_modular_addition.config import (
    ConfigError,
    ProjectConfig,
    config_fingerprint,
    config_from_dict,
    config_to_dict,
    validate_protocol,
)
from grokking_modular_addition.formal import plan_runs


def test_frozen_configs_match_protocol(
    pilot_config: ProjectConfig, formal_config: ProjectConfig
) -> None:
    validate_protocol(pilot_config)
    validate_protocol(formal_config)
    assert pilot_config.training.train_seeds == (100,)
    assert pilot_config.training.weight_decays == (1.0,)
    assert pilot_config.training.max_steps == 10_000
    assert formal_config.training.train_seeds == (0, 1, 2)
    assert formal_config.training.weight_decays == (0.0, 1.0)
    assert formal_config.training.max_steps == 25_000


def test_formal_plan_is_the_fixed_two_by_three_matrix(
    formal_config: ProjectConfig,
) -> None:
    runs = plan_runs(formal_config)
    assert [(run["weight_decay"], run["train_seed"]) for run in runs] == [
        (0.0, 0),
        (0.0, 1),
        (0.0, 2),
        (1.0, 0),
        (1.0, 1),
        (1.0, 2),
    ]
    assert [run["run_id"] for run in runs] == [
        "wd0_seed0",
        "wd0_seed1",
        "wd0_seed2",
        "wd1_seed0",
        "wd1_seed1",
        "wd1_seed2",
    ]


def test_protocol_validation_rejects_changed_values(
    pilot_config: ProjectConfig,
) -> None:
    changed_model = replace(
        pilot_config, model=replace(pilot_config.model, d_model=256)
    )
    with pytest.raises(ConfigError, match="model.d_model"):
        validate_protocol(changed_model)

    changed_seed = replace(
        pilot_config, training=replace(pilot_config.training, train_seeds=(0,))
    )
    with pytest.raises(ConfigError, match="training.train_seeds"):
        validate_protocol(changed_seed)

    changed_kind = replace(
        pilot_config,
        experiment=replace(pilot_config.experiment, kind="formal"),
    )
    with pytest.raises(ConfigError, match="training.max_steps"):
        validate_protocol(changed_kind)


def test_config_dict_roundtrip_and_fingerprint_stability(
    pilot_config: ProjectConfig,
) -> None:
    raw = config_to_dict(pilot_config)
    rebuilt = config_from_dict(raw)
    assert config_to_dict(rebuilt) == raw
    assert config_fingerprint(rebuilt, "cpu") == config_fingerprint(pilot_config, "cpu")
    assert config_fingerprint(pilot_config, "cpu") != config_fingerprint(
        pilot_config, "xpu"
    )

    changed = replace(
        pilot_config,
        training=replace(pilot_config.training, max_steps=20_000),
    )
    assert config_fingerprint(changed, "cpu") != config_fingerprint(pilot_config, "cpu")

    # Artifact roots and runtime device selection are not part of the result hash.
    moved = replace(
        pilot_config,
        experiment=replace(
            pilot_config.experiment,
            output_root=pilot_config.experiment.output_root / "other",
        ),
    )
    assert config_fingerprint(moved, "cpu") == config_fingerprint(pilot_config, "cpu")


def test_config_rejects_unknown_keys(
    pilot_config: ProjectConfig,
) -> None:
    raw = config_to_dict(pilot_config)
    raw["training"]["unexpected_option"] = 123
    with pytest.raises(ConfigError, match="unknown keys"):
        config_from_dict(raw)
