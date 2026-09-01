"""Development and formal training without access to the official test set."""

from __future__ import annotations

import csv
import json
import platform
import random
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np
import torch
import torchvision
from torch import Tensor, nn
from torch.optim import Adam, Optimizer

from label_noise_memorization.config import PROJECT_ROOT, ExperimentConfig
from label_noise_memorization.data import (
    LabelledSample,
    build_train_validation_datasets,
    build_train_validation_loaders,
)
from label_noise_memorization.device import resolve_device
from label_noise_memorization.metrics import (
    EpochMetrics,
    TrainingMetricAccumulator,
    TrainingMetrics,
    ValidationMetricAccumulator,
    ValidationMetrics,
)
from label_noise_memorization.model import SmallCNN, trainable_parameter_count


class CollatedBatch(TypedDict):
    """Tensor batch produced by PyTorch's default collation."""

    image: Tensor
    sample_index: Tensor
    original_label: Tensor
    training_label: Tensor
    is_corrupted: Tensor


class GitMetadata(TypedDict):
    """Git revision captured before an experiment run starts."""

    commit: str | None
    dirty: bool | None


EpochCallback = Callable[[EpochMetrics], None]


@dataclass(frozen=True, slots=True)
class SmokeResult:
    device: str
    batch_size: int
    loss: float


@dataclass(frozen=True, slots=True)
class TrainingRun:
    run_directory: Path
    metrics: tuple[EpochMetrics, ...]
    best_validation_epoch: int
    device: str


def seed_training(train_seed: int) -> None:
    """Seed model initialization and training randomness, not data creation."""

    random.seed(train_seed)
    np.random.seed(train_seed % (2**32))
    torch.manual_seed(train_seed)
    if torch.xpu.is_available():
        torch.xpu.manual_seed_all(train_seed)


def _build_optimizer(config: ExperimentConfig, model: nn.Module) -> Optimizer:
    if config.optimization.name == "adam":
        return Adam(
            model.parameters(),
            lr=config.optimization.learning_rate,
        )
    raise ValueError(f"unsupported optimizer: {config.optimization.name}")


def _collated_batch(batch: object) -> CollatedBatch:
    """Describe the runtime result of PyTorch's default collation."""

    return cast(CollatedBatch, batch)


def _optimize_batch(
    model: nn.Module,
    batch: CollatedBatch,
    optimizer: Optimizer,
    device: torch.device,
) -> Tensor:
    images = batch["image"].to(device)
    training_labels = batch["training_label"].to(device)

    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    per_sample_losses = nn.functional.cross_entropy(
        logits,
        training_labels,
        reduction="none",
    )
    per_sample_losses.mean().backward()
    optimizer.step()

    return per_sample_losses


def train_one_epoch(
    model: nn.Module,
    batches: Iterable[LabelledSample],
    optimizer: Optimizer,
    device: torch.device,
) -> None:
    """Update model parameters for one epoch without mixing metric states."""

    model.train()

    for raw_batch in batches:
        batch = _collated_batch(raw_batch)
        _optimize_batch(model, batch, optimizer, device)


@torch.inference_mode()
def evaluate_training(
    model: nn.Module,
    batches: Iterable[LabelledSample],
    device: torch.device,
) -> TrainingMetrics:
    """Measure all training metrics at one fixed end-of-epoch model state."""

    model.eval()
    accumulator = TrainingMetricAccumulator()

    for raw_batch in batches:
        batch = _collated_batch(raw_batch)
        images = batch["image"].to(device)
        original = batch["original_label"].to(device)
        training = batch["training_label"].to(device)
        corrupted = batch["is_corrupted"].to(device)
        logits = model(images)
        losses = nn.functional.cross_entropy(logits, training, reduction="none")
        accumulator.update(
            logits,
            losses,
            original,
            training,
            corrupted,
        )

    return accumulator.finalize()


@torch.inference_mode()
def evaluate_validation(
    model: nn.Module,
    batches: Iterable[LabelledSample],
    device: torch.device,
) -> ValidationMetrics:
    model.eval()
    accumulator = ValidationMetricAccumulator()

    for raw_batch in batches:
        batch = _collated_batch(raw_batch)
        images = batch["image"].to(device)
        labels = batch["original_label"].to(device)
        logits = model(images)
        losses = nn.functional.cross_entropy(logits, labels, reduction="none")
        accumulator.update(logits, losses, labels)

    return accumulator.finalize()


# noinspection DuplicatedCode
def run_training_smoke(config: ExperimentConfig) -> SmokeResult:
    """Run one real-data optimization step without writing artifacts."""

    device = resolve_device(config.train.device)
    seed_training(config.train.train_seed)
    datasets = build_train_validation_datasets(config.data)
    loaders = build_train_validation_loaders(datasets, config.train)
    model = SmallCNN().to(device)
    optimizer = _build_optimizer(config, model)
    batch = _collated_batch(next(iter(loaders.train)))
    losses = _optimize_batch(model, batch, optimizer, device)

    return SmokeResult(
        device=str(device),
        batch_size=len(losses),
        loss=float(losses.detach().mean().item()),
    )


# noinspection DuplicatedCode
def run_training(
    config: ExperimentConfig,
    *,
    on_epoch_end: EpochCallback | None = None,
    git_metadata: GitMetadata | None = None,
) -> TrainingRun:
    """Train for every configured epoch and write reproducible run artifacts."""

    started_at = datetime.now(UTC)
    device = resolve_device(config.train.device)
    seed_training(config.train.train_seed)
    datasets = build_train_validation_datasets(config.data)
    loaders = build_train_validation_loaders(datasets, config.train)
    model = SmallCNN().to(device)
    optimizer = _build_optimizer(config, model)

    epoch_metrics: list[EpochMetrics] = []
    best_validation_accuracy = -1.0
    best_validation_epoch = 0
    best_state: dict[str, Tensor] | None = None

    for epoch in range(1, config.train.epochs + 1):
        train_one_epoch(model, loaders.train, optimizer, device)
        training = evaluate_training(model, loaders.train_evaluation, device)
        validation = evaluate_validation(model, loaders.validation, device)
        metrics = EpochMetrics(
            epoch=epoch,
            training_loss=training.loss,
            clean_training_accuracy=training.clean_accuracy,
            corrupted_original_accuracy=training.corrupted_original_accuracy,
            corrupted_noisy_accuracy=training.corrupted_noisy_accuracy,
            validation_loss=validation.loss,
            validation_accuracy=validation.accuracy,
        )
        epoch_metrics.append(metrics)

        if validation.accuracy > best_validation_accuracy:
            best_validation_accuracy = validation.accuracy
            best_validation_epoch = epoch
            best_state = _cpu_state_dict(model)

        if on_epoch_end is not None:
            on_epoch_end(metrics)

    if best_state is None:
        raise RuntimeError("training completed without a validation checkpoint")

    run_directory = _write_run_artifacts(
        config=config,
        metrics=epoch_metrics,
        best_validation_epoch=best_validation_epoch,
        best_state=best_state,
        final_state=_cpu_state_dict(model),
        device=device,
        started_at=started_at,
        finished_at=datetime.now(UTC),
        git_metadata=git_metadata,
    )
    return TrainingRun(
        run_directory=run_directory,
        metrics=tuple(epoch_metrics),
        best_validation_epoch=best_validation_epoch,
        device=str(device),
    )


def _cpu_state_dict(model: nn.Module) -> dict[str, Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.state_dict().items()
    }


def _write_run_artifacts(
    *,
    config: ExperimentConfig,
    metrics: list[EpochMetrics],
    best_validation_epoch: int,
    best_state: dict[str, Tensor],
    final_state: dict[str, Tensor],
    device: torch.device,
    started_at: datetime,
    finished_at: datetime,
    git_metadata: GitMetadata | None = None,
) -> Path:
    run_id = _run_id(config, started_at)
    run_directory = config.output.root / run_id
    run_directory.mkdir(parents=True, exist_ok=False)

    metrics_path = run_directory / "metrics.csv"
    with metrics_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(metrics[0].to_row()))
        writer.writeheader()
        writer.writerows(metric.to_row() for metric in metrics)

    torch.save(
        {
            "epoch": best_validation_epoch,
            "model_state_dict": best_state,
        },
        run_directory / "best.pt",
    )
    torch.save(
        {
            "epoch": config.train.epochs,
            "model_state_dict": final_state,
        },
        run_directory / "final.pt",
    )

    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "run_kind": config.run_kind,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "git": read_git_metadata() if git_metadata is None else git_metadata,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "device": str(device),
            "device_name": _device_name(device),
        },
        "config": _config_metadata(config),
        "model": {
            "name": config.model.name,
            "trainable_parameters": trainable_parameter_count(SmallCNN()),
        },
        "best_validation_epoch": best_validation_epoch,
        "artifacts": {
            "metrics": "metrics.csv",
            "best_checkpoint": "best.pt",
            "final_checkpoint": "final.pt",
        },
    }
    with (run_directory / "manifest.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, sort_keys=True)
        file.write("\n")

    return run_directory


def _run_id(config: ExperimentConfig, started_at: datetime) -> str:
    timestamp = started_at.strftime("%Y%m%dT%H%M%S%fZ")
    noise = str(config.data.noise_ratio).replace(".", "p")
    return f"{timestamp}_noise-{noise}_seed-{config.train.train_seed}"


def _config_metadata(config: ExperimentConfig) -> dict[str, Any]:
    return {
        "data": {
            "root": str(config.data.data_root),
            "data_seed": config.data.data_seed,
            "noise_ratio": config.data.noise_ratio,
        },
        "model": {"name": config.model.name},
        "loader": {
            "batch_size": config.train.batch_size,
            "num_workers": config.train.num_workers,
            "pin_memory": config.train.pin_memory,
        },
        "training": {
            "train_seed": config.train.train_seed,
            "epochs": config.train.epochs,
        },
        "optimization": {
            "name": config.optimization.name,
            "learning_rate": config.optimization.learning_rate,
        },
    }


def read_git_metadata() -> GitMetadata:
    """Read the current commit and whether tracked or untracked changes exist."""

    commit = _git_output("rev-parse", "HEAD")
    status = _git_output("status", "--porcelain")
    return {
        "commit": commit,
        "dirty": None if status is None else bool(status),
    }


def _git_output(*arguments: str) -> str | None:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _device_name(device: torch.device) -> str:
    if device.type == "xpu":
        return torch.xpu.get_device_name(device)
    return platform.processor() or "CPU"
