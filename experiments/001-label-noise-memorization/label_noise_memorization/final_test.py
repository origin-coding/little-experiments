"""One-time evaluation of validation-selected formal checkpoints."""

from __future__ import annotations

import csv
import json
import platform
import statistics
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import torch
import torchvision
from torch import Tensor
from torch.utils.data import DataLoader

from label_noise_memorization.config import PRIMARY_NOISE_RATIOS
from label_noise_memorization.data import build_final_test_dataset
from label_noise_memorization.device import DevicePreference, resolve_device
from label_noise_memorization.model import SmallCNN
from label_noise_memorization.train import (
    GitMetadata,
    evaluate_validation,
    read_git_metadata,
)

_EXPECTED_RUN_COUNT = 12
_METRICS_FILENAME = "test_metrics.csv"
_MANIFEST_FILENAME = "test_manifest.json"


class FinalTestError(RuntimeError):
    """Raised before final evaluation when its locked inputs are invalid."""


@dataclass(frozen=True, slots=True)
class FinalTestMetrics:
    """Official-test result for one validation-selected checkpoint."""

    noise_ratio: float
    train_seed: int
    run_directory: str
    checkpoint_epoch: int
    test_loss: float
    test_accuracy: float

    def to_row(self) -> dict[str, str | int | float]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FinalTestResult:
    batch_directory: Path
    metrics: tuple[FinalTestMetrics, ...]
    metrics_path: Path
    manifest_path: Path


FinalTestCallback = Callable[[int, int, FinalTestMetrics], None]


@dataclass(frozen=True, slots=True)
class _CheckpointInput:
    noise_ratio: float
    train_seed: int
    run_directory: Path
    checkpoint_path: Path
    checkpoint_epoch: int


@dataclass(frozen=True, slots=True)
class _FinalTestInputs:
    batch_id: str
    training_commit: str
    data_root: Path
    batch_size: int
    num_workers: int
    pin_memory: bool
    checkpoints: tuple[_CheckpointInput, ...]


def run_final_test(
    batch_directory: Path | str,
    *,
    device_preference: DevicePreference = "auto",
    on_checkpoint_end: FinalTestCallback | None = None,
) -> FinalTestResult:
    """Evaluate every formal ``best.pt`` once on the clean official test set."""

    started_at = datetime.now(UTC)
    batch_path = Path(batch_directory).resolve()
    inputs = validate_final_test_inputs(batch_path)
    evaluation_git = _validate_evaluation_git(read_git_metadata())
    device = resolve_device(device_preference)

    test_dataset = build_final_test_dataset(inputs.data_root, download=False)
    test_loader = DataLoader(
        test_dataset,
        batch_size=inputs.batch_size,
        shuffle=False,
        num_workers=inputs.num_workers,
        pin_memory=inputs.pin_memory,
        drop_last=False,
    )

    metrics: list[FinalTestMetrics] = []
    total = len(inputs.checkpoints)
    for index, checkpoint_input in enumerate(inputs.checkpoints, start=1):
        model = SmallCNN()
        checkpoint = _load_checkpoint(checkpoint_input)
        state_dict = cast(Mapping[str, Tensor], checkpoint["model_state_dict"])
        model.load_state_dict(state_dict, strict=True)
        model.to(device)

        evaluated = evaluate_validation(model, test_loader, device)
        result = FinalTestMetrics(
            noise_ratio=checkpoint_input.noise_ratio,
            train_seed=checkpoint_input.train_seed,
            run_directory=checkpoint_input.run_directory.name,
            checkpoint_epoch=checkpoint_input.checkpoint_epoch,
            test_loss=evaluated.loss,
            test_accuracy=evaluated.accuracy,
        )
        metrics.append(result)
        if on_checkpoint_end is not None:
            on_checkpoint_end(index, total, result)

    finished_at = datetime.now(UTC)
    metrics_path = batch_path / _METRICS_FILENAME
    manifest_path = batch_path / _MANIFEST_FILENAME
    _write_final_test_artifacts(
        inputs=inputs,
        metrics=metrics,
        metrics_path=metrics_path,
        manifest_path=manifest_path,
        evaluation_git=evaluation_git,
        device=device,
        sample_count=len(test_dataset),
        started_at=started_at,
        finished_at=finished_at,
    )
    return FinalTestResult(
        batch_directory=batch_path,
        metrics=tuple(metrics),
        metrics_path=metrics_path,
        manifest_path=manifest_path,
    )


def validate_final_test_inputs(batch_directory: Path | str) -> _FinalTestInputs:
    """Validate all formal metadata and checkpoints before test data is opened."""

    batch_path = Path(batch_directory).resolve()
    metrics_path = batch_path / _METRICS_FILENAME
    manifest_path = batch_path / _MANIFEST_FILENAME
    if metrics_path.exists() or manifest_path.exists():
        raise FinalTestError(
            "final test artifacts already exist; the official test evaluation "
            "must not be rerun or overwritten"
        )

    batch = _read_json_object(batch_path / "batch_manifest.json")
    if batch.get("run_kind") != "formal" or batch.get("status") != "completed":
        raise FinalTestError("final test requires a completed formal batch")

    batch_id = _required_string(batch, "batch_id", "batch manifest")
    training_git = _required_mapping(batch, "git", "batch manifest")
    training_commit = _required_string(training_git, "commit", "batch git metadata")
    if training_git.get("dirty") is not False:
        raise FinalTestError("the formal batch must originate from a clean worktree")

    plan = _required_mapping(batch, "plan", "batch manifest")
    model = _required_mapping(plan, "model", "formal plan")
    if model.get("name") != "small_cnn":
        raise FinalTestError("final test supports only the fixed small_cnn model")

    data = _required_mapping(plan, "data", "formal plan")
    data_root = Path(_required_string(data, "root", "formal data plan"))
    loader = _required_mapping(plan, "loader", "formal plan")
    batch_size = _required_positive_int(loader, "batch_size", "formal loader plan")
    num_workers = _required_non_negative_int(
        loader, "num_workers", "formal loader plan"
    )
    pin_memory = loader.get("pin_memory")
    if not isinstance(pin_memory, bool):
        raise FinalTestError("formal loader pin_memory must be a boolean")

    planned = _required_list(batch, "planned_runs", "batch manifest")
    completed = _required_list(batch, "completed_runs", "batch manifest")
    planned_identities = [_run_identity(run, "planned run") for run in planned]
    completed_identities = [_run_identity(run, "completed run") for run in completed]
    _validate_primary_matrix(planned_identities, completed_identities)

    checkpoint_inputs = tuple(
        _validate_run_directory(
            batch_path,
            run,
            training_commit=training_commit,
        )
        for run in completed
    )
    return _FinalTestInputs(
        batch_id=batch_id,
        training_commit=training_commit,
        data_root=data_root,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        checkpoints=checkpoint_inputs,
    )


def _validate_primary_matrix(
    planned: list[tuple[float, int]],
    completed: list[tuple[float, int]],
) -> None:
    if len(planned) != _EXPECTED_RUN_COUNT or len(set(planned)) != len(planned):
        raise FinalTestError("formal batch must contain 12 unique planned runs")
    if len(completed) != _EXPECTED_RUN_COUNT or len(set(completed)) != len(completed):
        raise FinalTestError("formal batch must contain 12 unique completed runs")
    if set(planned) != set(completed):
        raise FinalTestError("planned and completed formal runs do not match")

    seeds = {train_seed for _, train_seed in planned}
    expected = {
        (noise_ratio, train_seed)
        for noise_ratio in PRIMARY_NOISE_RATIOS
        for train_seed in seeds
    }
    if len(seeds) != 3 or set(planned) != expected:
        raise FinalTestError(
            "formal batch is not the locked four-ratio by three-seed matrix"
        )


def _validate_run_directory(
    batch_directory: Path,
    completed_run: Any,
    *,
    training_commit: str,
) -> _CheckpointInput:
    run = _as_mapping(completed_run, "completed run")
    noise_ratio, train_seed = _run_identity(run, "completed run")
    run_name = _required_string(run, "run_directory", "completed run")
    if Path(run_name).name != run_name:
        raise FinalTestError(f"invalid formal run directory name: {run_name!r}")
    run_directory = batch_directory / run_name
    run_manifest = _read_json_object(run_directory / "manifest.json")

    if run_manifest.get("run_kind") != "formal":
        raise FinalTestError(f"{run_name} is not a formal run")
    run_git = _required_mapping(run_manifest, "git", f"{run_name} manifest")
    if run_git.get("commit") != training_commit or run_git.get("dirty") is not False:
        raise FinalTestError(f"{run_name} does not match the clean training revision")

    config = _required_mapping(run_manifest, "config", f"{run_name} manifest")
    run_data = _required_mapping(config, "data", f"{run_name} config")
    run_training = _required_mapping(config, "training", f"{run_name} config")
    if float(run_data.get("noise_ratio", -1.0)) != noise_ratio:
        raise FinalTestError(f"{run_name} noise ratio does not match the batch")
    if run_training.get("train_seed") != train_seed:
        raise FinalTestError(f"{run_name} training seed does not match the batch")

    checkpoint_epoch = _required_positive_int(
        run, "best_validation_epoch", "completed run"
    )
    if run_manifest.get("best_validation_epoch") != checkpoint_epoch:
        raise FinalTestError(f"{run_name} best checkpoint epoch is inconsistent")

    artifacts = _required_mapping(run_manifest, "artifacts", f"{run_name} manifest")
    if artifacts.get("best_checkpoint") != "best.pt":
        raise FinalTestError(f"{run_name} does not declare the expected best.pt")
    checkpoint_path = run_directory / "best.pt"
    if not checkpoint_path.is_file():
        raise FinalTestError(
            f"missing validation-selected checkpoint: {checkpoint_path}"
        )

    return _CheckpointInput(
        noise_ratio=noise_ratio,
        train_seed=train_seed,
        run_directory=run_directory,
        checkpoint_path=checkpoint_path,
        checkpoint_epoch=checkpoint_epoch,
    )


def _load_checkpoint(checkpoint_input: _CheckpointInput) -> Mapping[str, Any]:
    raw = torch.load(
        checkpoint_input.checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    checkpoint = _as_mapping(raw, str(checkpoint_input.checkpoint_path))
    if checkpoint.get("epoch") != checkpoint_input.checkpoint_epoch:
        raise FinalTestError(
            f"checkpoint epoch does not match metadata: {checkpoint_input.checkpoint_path}"
        )
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, Mapping):
        raise FinalTestError(
            f"checkpoint has no model_state_dict: {checkpoint_input.checkpoint_path}"
        )
    return checkpoint


def _validate_evaluation_git(metadata: GitMetadata) -> GitMetadata:
    if metadata["commit"] is None:
        raise FinalTestError("final test requires a readable evaluation Git commit")
    if metadata["dirty"] is None:
        raise FinalTestError("final test requires a readable Git worktree status")
    if metadata["dirty"]:
        raise FinalTestError(
            "final test requires a clean worktree; commit the evaluator and formal "
            "metric artifacts first"
        )
    return metadata


def _write_final_test_artifacts(
    *,
    inputs: _FinalTestInputs,
    metrics: list[FinalTestMetrics],
    metrics_path: Path,
    manifest_path: Path,
    evaluation_git: GitMetadata,
    device: torch.device,
    sample_count: int,
    started_at: datetime,
    finished_at: datetime,
) -> None:
    with metrics_path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(metrics[0].to_row()))
        writer.writeheader()
        writer.writerows(metric.to_row() for metric in metrics)

    manifest = {
        "schema_version": 1,
        "batch_id": inputs.batch_id,
        "status": "completed",
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "checkpoint_selection": "best_validation",
        "training_git": {"commit": inputs.training_commit, "dirty": False},
        "evaluation_git": evaluation_git,
        "dataset": {
            "name": "FashionMNIST",
            "split": "official_test",
            "clean_labels": True,
            "sample_count": sample_count,
            "root": str(inputs.data_root),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "device": str(device),
            "device_name": _device_name(device),
        },
        "runs": [metric.to_row() for metric in metrics],
        "summary": _aggregate_metrics(metrics),
        "artifacts": {"metrics": metrics_path.name},
    }
    with manifest_path.open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, sort_keys=True)
        file.write("\n")


def _aggregate_metrics(metrics: list[FinalTestMetrics]) -> list[dict[str, float]]:
    summary: list[dict[str, float]] = []
    for noise_ratio in PRIMARY_NOISE_RATIOS:
        condition = [row for row in metrics if row.noise_ratio == noise_ratio]
        losses = [row.test_loss for row in condition]
        accuracies = [row.test_accuracy for row in condition]
        summary.append(
            {
                "noise_ratio": noise_ratio,
                "test_loss_mean": statistics.mean(losses),
                "test_loss_sample_std": statistics.stdev(losses),
                "test_accuracy_mean": statistics.mean(accuracies),
                "test_accuracy_sample_std": statistics.stdev(accuracies),
            }
        )
    return summary


def _run_identity(value: Any, context: str) -> tuple[float, int]:
    run = _as_mapping(value, context)
    ratio = run.get("noise_ratio")
    seed = run.get("train_seed")
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
        raise FinalTestError(f"{context} noise_ratio must be numeric")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise FinalTestError(f"{context} train_seed must be an integer")
    return float(ratio), seed


def _read_json_object(path: Path) -> Mapping[str, Any]:
    try:
        with path.open(encoding="utf-8") as file:
            value = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise FinalTestError(f"cannot read required JSON file: {path}") from error
    return _as_mapping(value, str(path))


def _as_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise FinalTestError(f"{context} must be a JSON object")
    return cast(Mapping[str, Any], value)


def _required_mapping(
    value: Mapping[str, Any], key: str, context: str
) -> Mapping[str, Any]:
    return _as_mapping(value.get(key), f"{context}.{key}")


def _required_list(value: Mapping[str, Any], key: str, context: str) -> list[Any]:
    item = value.get(key)
    if not isinstance(item, list):
        raise FinalTestError(f"{context}.{key} must be a JSON array")
    return item


def _required_string(value: Mapping[str, Any], key: str, context: str) -> str:
    item = value.get(key)
    if not isinstance(item, str) or not item:
        raise FinalTestError(f"{context}.{key} must be a non-empty string")
    return item


def _required_positive_int(value: Mapping[str, Any], key: str, context: str) -> int:
    item = value.get(key)
    if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
        raise FinalTestError(f"{context}.{key} must be a positive integer")
    return item


def _required_non_negative_int(value: Mapping[str, Any], key: str, context: str) -> int:
    item = value.get(key)
    if isinstance(item, bool) or not isinstance(item, int) or item < 0:
        raise FinalTestError(f"{context}.{key} must be a non-negative integer")
    return item


def _device_name(device: torch.device) -> str:
    if device.type == "xpu":
        return torch.xpu.get_device_name(device)
    return platform.processor() or "CPU"
