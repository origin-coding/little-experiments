from typing import Literal

import pytest
import torch
from torch import Tensor
from torch.optim import SGD
from torch.utils.data import Dataset

from label_noise_memorization.config import TrainConfig
from label_noise_memorization.data import (
    LabelTrackingDataset,
    SplitIndices,
    TrainValidationDatasets,
    build_train_validation_loaders,
    create_symmetric_label_noise,
)
from label_noise_memorization.device import resolve_device
from label_noise_memorization.model import SmallCNN, trainable_parameter_count
from label_noise_memorization.train import (
    evaluate_training,
    evaluate_validation,
    train_one_epoch,
)


class _SyntheticImageDataset(Dataset[tuple[Tensor, int]]):
    def __init__(self, images: Tensor, labels: Tensor) -> None:
        self.images = images
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        return self.images[index], int(self.labels[index].item())


@pytest.mark.parametrize(
    "device_name",
    [
        "cpu",
        pytest.param(
            "xpu",
            marks=pytest.mark.skipif(
                not torch.xpu.is_available(),
                reason="Intel XPU is not available",
            ),
        ),
    ],
)
def test_training_smoke(device_name: Literal["cpu", "xpu"]) -> None:
    generator = torch.Generator().manual_seed(7)
    images = torch.randn(24, 1, 28, 28, generator=generator)
    labels = torch.arange(24) % 10
    base_dataset = _SyntheticImageDataset(images, labels)

    train_indices = torch.arange(20)
    validation_indices = torch.arange(20, 24)
    train_dataset = LabelTrackingDataset(
        base_dataset,
        train_indices,
        create_symmetric_label_noise(
            labels[train_indices],
            noise_ratio=0.2,
            data_seed=2025,
        ),
    )
    validation_dataset = LabelTrackingDataset(
        base_dataset,
        validation_indices,
        create_symmetric_label_noise(
            labels[validation_indices],
            noise_ratio=0.0,
            data_seed=2025,
        ),
    )
    loaders = build_train_validation_loaders(
        TrainValidationDatasets(
            train=train_dataset,
            validation=validation_dataset,
            indices=SplitIndices(
                train=train_indices,
                validation=validation_indices,
            ),
        ),
        TrainConfig(train_seed=11, batch_size=8),
    )
    batch = next(iter(loaders.train_evaluation))
    assert torch.equal(
        batch["original_label"],
        labels[batch["sample_index"]],
    )

    device = resolve_device(device_name)
    model = SmallCNN().to(device)
    optimizer = SGD(model.parameters(), lr=0.01)
    before_step = next(model.parameters()).detach().clone()

    train_one_epoch(model, loaders.train, optimizer, device)
    training_metrics = evaluate_training(
        model,
        loaders.train_evaluation,
        device,
    )
    validation_metrics = evaluate_validation(model, loaders.validation, device)
    with torch.inference_mode():
        logits = model(batch["image"].to(device))

    assert logits.shape == (8, 10)
    assert trainable_parameter_count(model) == 421_642
    assert torch.isfinite(torch.tensor(training_metrics.loss))
    assert torch.isfinite(torch.tensor(training_metrics.clean_accuracy))
    assert torch.isfinite(torch.tensor(training_metrics.corrupted_original_accuracy))
    assert torch.isfinite(torch.tensor(training_metrics.corrupted_noisy_accuracy))
    assert torch.isfinite(torch.tensor(validation_metrics.loss))
    assert torch.isfinite(torch.tensor(validation_metrics.accuracy))
    assert not torch.equal(before_step, next(model.parameters()).detach())
