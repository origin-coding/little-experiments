from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from grokking_modular_addition.config import (
    EXPERIMENT_DIR,
    ProjectConfig,
    load_config,
)


@pytest.fixture(scope="session")
def pilot_config() -> ProjectConfig:
    return load_config(EXPERIMENT_DIR / "configs" / "pilot.toml")


@pytest.fixture(scope="session")
def formal_config() -> ProjectConfig:
    return load_config(EXPERIMENT_DIR / "configs" / "formal.toml")


@pytest.fixture
def make_tiny_config(tmp_path: Path) -> Callable[..., ProjectConfig]:
    """Build small CPU-friendly configs for fast pipeline tests."""

    base = load_config(EXPERIMENT_DIR / "configs" / "pilot.toml")

    def factory(**overrides: Any) -> ProjectConfig:
        kind = str(overrides.get("kind", "pilot"))
        output_root = Path(overrides.get("output_root", tmp_path / "results"))
        checkpoint_root = Path(
            overrides.get("checkpoint_root", tmp_path / "checkpoints")
        )
        model = replace(
            base.model,
            d_model=int(overrides.get("d_model", 16)),
            n_heads=int(overrides.get("n_heads", 2)),
            d_mlp=int(overrides.get("d_mlp", 32)),
            n_layers=int(overrides.get("n_layers", 1)),
        )
        training = replace(
            base.training,
            train_seeds=tuple(overrides.get("train_seeds", (0,))),
            weight_decays=tuple(overrides.get("weight_decays", (1.0,))),
            max_steps=int(overrides.get("max_steps", 4)),
            eval_every=int(overrides.get("eval_every", 1)),
            memorize_threshold=float(overrides.get("memorize_threshold", 0.0)),
            grok_threshold=float(overrides.get("grok_threshold", 0.0)),
            grok_consecutive_evals=int(overrides.get("grok_consecutive_evals", 2)),
            early_stop_threshold=float(overrides.get("early_stop_threshold", 1.0)),
            early_stop_patience=int(overrides.get("early_stop_patience", 100)),
        )
        return replace(
            base,
            experiment=replace(
                base.experiment,
                kind=kind,
                output_root=output_root,
                checkpoint_root=checkpoint_root,
            ),
            model=model,
            training=training,
            runtime=replace(base.runtime, device="cpu"),
        )

    return factory
