import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
import torch

from label_noise_memorization.config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    OptimizationConfig,
    OutputConfig,
    TrainConfig,
)
from label_noise_memorization.metrics import EpochMetrics
from label_noise_memorization.train import GitMetadata, _write_run_artifacts


def test_run_artifacts_preserve_metrics_metadata_and_checkpoints(
    tmp_path: Path,
) -> None:
    config = ExperimentConfig(
        run_kind="development",
        data=DataConfig(
            data_root=tmp_path / ".data",
            data_seed=2025,
            noise_ratio=0.2,
        ),
        model=ModelConfig(),
        train=TrainConfig(train_seed=11, epochs=1, batch_size=8, device="cpu"),
        optimization=OptimizationConfig(),
        output=OutputConfig(root=tmp_path),
    )
    metrics = [
        EpochMetrics(
            epoch=1,
            training_loss=0.8,
            clean_training_accuracy=0.75,
            corrupted_original_accuracy=0.5,
            corrupted_noisy_accuracy=0.25,
            validation_loss=0.7,
            validation_accuracy=0.8,
        )
    ]
    best_state = {"weight": torch.tensor([1.0])}
    final_state = {"weight": torch.tensor([2.0])}
    git_metadata = GitMetadata(commit="abc123", dirty=False)

    run_directory = _write_run_artifacts(
        config=config,
        metrics=metrics,
        best_validation_epoch=1,
        best_state=best_state,
        final_state=final_state,
        device=torch.device("cpu"),
        started_at=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
        finished_at=datetime(2026, 1, 2, 3, 4, 6, tzinfo=UTC),
        git_metadata=git_metadata,
    )

    with (run_directory / "metrics.csv").open(
        encoding="utf-8",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1
    assert rows[0]["epoch"] == "1"
    assert float(rows[0]["corrupted_noisy_accuracy"]) == pytest.approx(0.25)
    assert float(rows[0]["validation_accuracy"]) == pytest.approx(0.8)

    with (run_directory / "manifest.json").open(encoding="utf-8") as file:
        manifest = json.load(file)
    assert manifest["run_kind"] == "development"
    assert manifest["config"]["data"]["noise_ratio"] == pytest.approx(0.2)
    assert manifest["config"]["training"]["train_seed"] == 11
    assert manifest["best_validation_epoch"] == 1
    assert manifest["git"] == git_metadata

    best_checkpoint = torch.load(
        run_directory / "best.pt",
        map_location="cpu",
        weights_only=True,
    )
    final_checkpoint = torch.load(
        run_directory / "final.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert best_checkpoint["epoch"] == 1
    assert final_checkpoint["epoch"] == 1
    assert torch.equal(
        best_checkpoint["model_state_dict"]["weight"], best_state["weight"]
    )
    assert torch.equal(
        final_checkpoint["model_state_dict"]["weight"],
        final_state["weight"],
    )
