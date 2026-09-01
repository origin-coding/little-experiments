import csv
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn

import label_noise_memorization.final_test as final_test_module
from label_noise_memorization.data import LabelledSample
from label_noise_memorization.final_test import FinalTestError, run_final_test
from label_noise_memorization.train import GitMetadata


class _AlwaysClassZero(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(10))

    def forward(self, images: Tensor) -> Tensor:
        return self.logits.unsqueeze(0).expand(len(images), -1)


def test_final_test_uses_all_validation_selected_checkpoints_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch_directory = tmp_path / "formal-batch"
    batch_directory.mkdir()
    training_commit = "training123"
    planned_runs: list[dict[str, int | float]] = []
    completed_runs: list[dict[str, str | int | float]] = []

    for noise_ratio in (0.0, 0.1, 0.2, 0.4):
        for train_seed in (0, 1, 2):
            planned_runs.append({"noise_ratio": noise_ratio, "train_seed": train_seed})
            run_name = f"noise-{noise_ratio}-seed-{train_seed}"
            run_directory = batch_directory / run_name
            run_directory.mkdir()
            torch.save(
                {"epoch": 3, "model_state_dict": _AlwaysClassZero().state_dict()},
                run_directory / "best.pt",
            )
            _write_json(
                run_directory / "manifest.json",
                {
                    "run_kind": "formal",
                    "git": {"commit": training_commit, "dirty": False},
                    "config": {
                        "data": {"noise_ratio": noise_ratio},
                        "training": {"train_seed": train_seed},
                    },
                    "best_validation_epoch": 3,
                    "artifacts": {"best_checkpoint": "best.pt"},
                },
            )
            completed_runs.append(
                {
                    "noise_ratio": noise_ratio,
                    "train_seed": train_seed,
                    "run_directory": run_name,
                    "best_validation_epoch": 3,
                }
            )

    _write_json(
        batch_directory / "batch_manifest.json",
        {
            "batch_id": "formal-batch",
            "run_kind": "formal",
            "status": "completed",
            "git": {"commit": training_commit, "dirty": False},
            "plan": {
                "data": {"root": str(tmp_path / ".data")},
                "model": {"name": "small_cnn"},
                "loader": {
                    "batch_size": 2,
                    "num_workers": 0,
                    "pin_memory": False,
                },
            },
            "planned_runs": planned_runs,
            "completed_runs": completed_runs,
        },
    )

    samples: list[LabelledSample] = [
        {
            "image": torch.zeros(1),
            "sample_index": index,
            "original_label": 0,
            "training_label": 0,
            "is_corrupted": False,
        }
        for index in range(2)
    ]

    def fake_git_metadata() -> GitMetadata:
        return {"commit": "evaluation456", "dirty": False}

    monkeypatch.setattr(final_test_module, "SmallCNN", _AlwaysClassZero)
    monkeypatch.setattr(
        final_test_module,
        "build_final_test_dataset",
        lambda *args, **kwargs: samples,
    )
    monkeypatch.setattr(final_test_module, "read_git_metadata", fake_git_metadata)

    result = run_final_test(batch_directory, device_preference="cpu")

    assert len(result.metrics) == 12
    assert all(metric.checkpoint_epoch == 3 for metric in result.metrics)
    assert all(metric.test_accuracy == pytest.approx(1.0) for metric in result.metrics)
    with result.metrics_path.open(encoding="utf-8", newline="") as file:
        assert len(list(csv.DictReader(file))) == 12
    with result.manifest_path.open(encoding="utf-8") as file:
        manifest = json.load(file)
    assert manifest["checkpoint_selection"] == "best_validation"
    assert manifest["training_git"]["commit"] == training_commit
    assert manifest["evaluation_git"]["commit"] == "evaluation456"
    assert len(manifest["summary"]) == 4

    with pytest.raises(FinalTestError, match="must not be rerun"):
        run_final_test(batch_directory, device_preference="cpu")


def test_final_test_rejects_an_incomplete_formal_batch(tmp_path: Path) -> None:
    batch_directory = tmp_path / "incomplete"
    batch_directory.mkdir()
    _write_json(
        batch_directory / "batch_manifest.json",
        {"run_kind": "formal", "status": "running"},
    )

    with pytest.raises(FinalTestError, match="completed formal batch"):
        final_test_module.validate_final_test_inputs(batch_directory)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")
