from math import isnan

import pytest
import torch
from torch import nn

from label_noise_memorization.metrics import (
    TrainingMetricAccumulator,
    ValidationMetricAccumulator,
)


def test_metric_accumulators_compute_expected_accuracies_and_losses() -> None:
    original_labels = torch.tensor([0, 1, 2, 3])
    training_labels = torch.tensor([0, 2, 2, 1])
    is_corrupted = torch.tensor([False, True, False, True])
    predictions = torch.tensor([0, 2, 2, 1])
    logits = torch.full((4, 4), -5.0)
    logits[torch.arange(4), predictions] = 5.0

    training_losses = nn.functional.cross_entropy(
        logits,
        training_labels,
        reduction="none",
    )
    training_accumulator = TrainingMetricAccumulator()
    training_accumulator.update(
        logits,
        training_losses,
        original_labels,
        training_labels,
        is_corrupted,
    )
    training_metrics = training_accumulator.finalize()

    assert training_metrics.loss == pytest.approx(training_losses.mean().item())
    assert training_metrics.clean_accuracy == 1.0
    assert training_metrics.corrupted_original_accuracy == 0.0
    assert training_metrics.corrupted_noisy_accuracy == 1.0

    validation_losses = nn.functional.cross_entropy(
        logits,
        original_labels,
        reduction="none",
    )
    validation_accumulator = ValidationMetricAccumulator()
    validation_accumulator.update(logits, validation_losses, original_labels)
    validation_metrics = validation_accumulator.finalize()

    assert validation_metrics.loss == pytest.approx(validation_losses.mean().item())
    assert validation_metrics.accuracy == 0.5


def test_training_metrics_are_undefined_without_corrupted_samples() -> None:
    labels = torch.tensor([0, 1])
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    losses = nn.functional.cross_entropy(logits, labels, reduction="none")
    accumulator = TrainingMetricAccumulator()
    accumulator.update(
        logits,
        losses,
        labels,
        labels,
        torch.zeros(2, dtype=torch.bool),
    )

    metrics = accumulator.finalize()

    assert metrics.clean_accuracy == 1.0
    assert isnan(metrics.corrupted_original_accuracy)
    assert isnan(metrics.corrupted_noisy_accuracy)
