"""Metric accumulation for clean and corrupted training dynamics."""

from dataclasses import asdict, dataclass
from math import nan

import torch
from torch import Tensor


def _accuracy(correct: int, total: int) -> float:
    return correct / total if total else nan


@dataclass(frozen=True, slots=True)
class TrainingMetrics:
    loss: float
    clean_accuracy: float
    corrupted_original_accuracy: float
    corrupted_noisy_accuracy: float


@dataclass(frozen=True, slots=True)
class ValidationMetrics:
    loss: float
    accuracy: float


@dataclass(frozen=True, slots=True)
class EpochMetrics:
    epoch: int
    training_loss: float
    clean_training_accuracy: float
    corrupted_original_accuracy: float
    corrupted_noisy_accuracy: float
    validation_loss: float
    validation_accuracy: float

    def to_row(self) -> dict[str, int | float]:
        """Return a flat row suitable for CSV serialization."""

        return asdict(self)


@dataclass(slots=True)
class TrainingMetricAccumulator:
    loss_sum: float = 0.0
    sample_count: int = 0
    clean_correct: int = 0
    clean_count: int = 0
    corrupted_original_correct: int = 0
    corrupted_noisy_correct: int = 0
    corrupted_count: int = 0

    def update(
        self,
        logits: Tensor,
        per_sample_losses: Tensor,
        original_labels: Tensor,
        training_labels: Tensor,
        is_corrupted: Tensor,
    ) -> None:
        predictions = logits.detach().argmax(dim=1)
        losses = per_sample_losses.detach()
        original = original_labels.detach()
        training = training_labels.detach()
        corrupted = is_corrupted.detach().to(torch.bool)
        clean = ~corrupted

        self.loss_sum += float(losses.sum().item())
        self.sample_count += len(losses)
        self.clean_correct += int((predictions[clean] == original[clean]).sum().item())
        self.clean_count += int(clean.sum().item())
        self.corrupted_original_correct += int(
            (predictions[corrupted] == original[corrupted]).sum().item()
        )
        self.corrupted_noisy_correct += int(
            (predictions[corrupted] == training[corrupted]).sum().item()
        )
        self.corrupted_count += int(corrupted.sum().item())

    def finalize(self) -> TrainingMetrics:
        if self.sample_count == 0:
            raise ValueError("cannot finalize training metrics without samples")

        return TrainingMetrics(
            loss=self.loss_sum / self.sample_count,
            clean_accuracy=_accuracy(self.clean_correct, self.clean_count),
            corrupted_original_accuracy=_accuracy(
                self.corrupted_original_correct,
                self.corrupted_count,
            ),
            corrupted_noisy_accuracy=_accuracy(
                self.corrupted_noisy_correct,
                self.corrupted_count,
            ),
        )


@dataclass(slots=True)
class ValidationMetricAccumulator:
    loss_sum: float = 0.0
    correct: int = 0
    sample_count: int = 0

    def update(
        self,
        logits: Tensor,
        per_sample_losses: Tensor,
        labels: Tensor,
    ) -> None:
        predictions = logits.detach().argmax(dim=1)
        losses = per_sample_losses.detach()
        targets = labels.detach()

        self.loss_sum += float(losses.sum().item())
        self.correct += int((predictions == targets).sum().item())
        self.sample_count += len(losses)

    def finalize(self) -> ValidationMetrics:
        if self.sample_count == 0:
            raise ValueError("cannot finalize validation metrics without samples")

        return ValidationMetrics(
            loss=self.loss_sum / self.sample_count,
            accuracy=self.correct / self.sample_count,
        )
