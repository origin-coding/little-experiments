import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

import label_noise_memorization.formal as formal_module
from label_noise_memorization.config import (
    PROJECT_ROOT,
    ExperimentConfig,
    load_formal_plan_config,
)
from label_noise_memorization.formal import (
    FormalRunError,
    run_formal_batch,
    validate_formal_preflight,
)
from label_noise_memorization.metrics import EpochMetrics
from label_noise_memorization.train import GitMetadata, TrainingRun


def test_formal_batch_records_only_the_primary_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = replace(
        load_formal_plan_config(PROJECT_ROOT / "configs/formal.toml"),
        output_root=tmp_path,
        device="cpu",
    )
    captured_configs: list[ExperimentConfig] = []
    captured_git_metadata: list[GitMetadata | None] = []

    def fake_git_metadata() -> GitMetadata:
        return GitMetadata(commit="abc123", dirty=False)

    def fake_run_training(
        config: ExperimentConfig,
        *,
        on_epoch_end: Callable[[EpochMetrics], None] | None = None,
        git_metadata: GitMetadata | None = None,
    ) -> TrainingRun:
        del on_epoch_end
        captured_configs.append(config)
        captured_git_metadata.append(git_metadata)
        run_directory = config.output.root / f"run-{len(captured_configs):02d}"
        run_directory.mkdir()
        return TrainingRun(
            run_directory=run_directory,
            metrics=(),
            best_validation_epoch=1,
            device="cpu",
        )

    monkeypatch.setattr(formal_module, "read_git_metadata", fake_git_metadata)
    monkeypatch.setattr(formal_module, "run_training", fake_run_training)

    result = run_formal_batch(plan)

    assert len(result.runs) == 12
    assert [
        (config.data.noise_ratio, config.train.train_seed)
        for config in captured_configs
    ] == [
        (noise_ratio, train_seed)
        for noise_ratio in (0.0, 0.1, 0.2, 0.4)
        for train_seed in (0, 1, 2)
    ]
    assert all(config.run_kind == "formal" for config in captured_configs)
    assert all(config.data.data_seed == 2025 for config in captured_configs)
    assert all(config.train.epochs == 30 for config in captured_configs)
    assert all(
        metadata == GitMetadata(commit="abc123", dirty=False)
        for metadata in captured_git_metadata
    )

    with (result.batch_directory / "batch_manifest.json").open(
        encoding="utf-8"
    ) as file:
        manifest = json.load(file)
    assert manifest["status"] == "completed"
    assert len(manifest["planned_runs"]) == 12
    assert len(manifest["completed_runs"]) == 12
    assert manifest["git"] == {"commit": "abc123", "dirty": False}


def test_formal_preflight_requires_a_clean_identifiable_revision() -> None:
    clean = GitMetadata(commit="abc123", dirty=False)
    assert validate_formal_preflight(clean) == "abc123"

    with pytest.raises(FormalRunError, match="readable Git commit"):
        validate_formal_preflight(GitMetadata(commit=None, dirty=False))
    with pytest.raises(FormalRunError, match="clean Git worktree"):
        validate_formal_preflight(GitMetadata(commit="abc123", dirty=True))
