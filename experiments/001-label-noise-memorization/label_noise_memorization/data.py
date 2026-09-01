"""Deterministic Fashion-MNIST preparation and symmetric label noise."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import FashionMNIST

from label_noise_memorization.config import (
    FASHION_MNIST_TRAINING_SIZE,
    NUM_CLASSES,
    TEST_SIZE,
    TRAIN_SIZE,
    VALIDATION_SIZE,
    DataConfig,
    TrainConfig,
)

_SPLIT_STREAM = 0
_CORRUPTION_SELECTION_STREAM = 1
_CORRUPTION_LABEL_STREAM = 2

ImageTransform = Callable[[Any], Tensor]


class LabelledSample(TypedDict):
    """One sample with the label metadata needed by the experiment."""

    image: Tensor
    sample_index: int
    original_label: int
    training_label: int
    is_corrupted: bool


@dataclass(frozen=True, slots=True)
class SplitIndices:
    """Indices into the official 60,000-sample training dataset."""

    train: Tensor
    validation: Tensor


@dataclass(frozen=True, slots=True)
class LabelMetadata:
    """Original labels, fixed training labels, and the corruption mask."""

    original_labels: Tensor
    training_labels: Tensor
    is_corrupted: Tensor

    def __post_init__(self) -> None:
        expected_shape = self.original_labels.shape
        if self.original_labels.ndim != 1:
            raise ValueError("labels must be one-dimensional")
        if self.training_labels.shape != expected_shape:
            raise ValueError("original_labels and training_labels must align")
        if self.is_corrupted.shape != expected_shape:
            raise ValueError("is_corrupted must align with labels")
        if self.is_corrupted.dtype != torch.bool:
            raise ValueError("is_corrupted must have boolean dtype")


class LabelTrackingDataset(Dataset[LabelledSample]):
    """A dataset view that retains clean and training-label provenance."""

    def __init__(
        self,
        base_dataset: Dataset[tuple[Tensor, int]],
        source_indices: Tensor,
        labels: LabelMetadata,
    ) -> None:
        if source_indices.ndim != 1:
            raise ValueError("source_indices must be one-dimensional")
        if len(source_indices) != len(labels.original_labels):
            raise ValueError("source_indices and label metadata must align")

        self.base_dataset = base_dataset
        self.source_indices = source_indices.to(dtype=torch.long).clone()
        self.original_labels = labels.original_labels.to(dtype=torch.long).clone()
        self.training_labels = labels.training_labels.to(dtype=torch.long).clone()
        self.is_corrupted = labels.is_corrupted.to(dtype=torch.bool).clone()

    def __len__(self) -> int:
        return len(self.source_indices)

    def __getitem__(self, index: int) -> LabelledSample:
        source_index = int(self.source_indices[index].item())
        image, _ = self.base_dataset[source_index]

        return {
            "image": image,
            "sample_index": source_index,
            "original_label": int(self.original_labels[index].item()),
            "training_label": int(self.training_labels[index].item()),
            "is_corrupted": bool(self.is_corrupted[index].item()),
        }


@dataclass(frozen=True, slots=True)
class TrainValidationDatasets:
    """The only datasets needed during training and model selection."""

    train: LabelTrackingDataset
    validation: LabelTrackingDataset
    indices: SplitIndices


@dataclass(frozen=True, slots=True)
class TrainValidationLoaders:
    """Loaders for optimization and fixed-state metric evaluation."""

    train: DataLoader[LabelledSample]
    train_evaluation: DataLoader[LabelledSample]
    validation: DataLoader[LabelledSample]


def default_transform() -> ImageTransform:
    """Return fixed preprocessing without using validation or test statistics."""

    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5,), std=(0.5,)),
        ]
    )


def _data_rng(data_seed: int, stream_id: int) -> np.random.Generator:
    if data_seed < 0:
        raise ValueError("data_seed must be non-negative")

    seed_sequence = np.random.SeedSequence([data_seed, stream_id])
    return np.random.default_rng(seed_sequence)


def create_split_indices(
    *,
    total_size: int,
    train_size: int,
    validation_size: int,
    data_seed: int,
) -> SplitIndices:
    """Create a deterministic, disjoint, exhaustive train/validation split."""

    if train_size <= 0 or validation_size <= 0:
        raise ValueError("train and validation sizes must be positive")
    if train_size + validation_size != total_size:
        raise ValueError("train and validation sizes must exactly cover the dataset")

    permutation = _data_rng(data_seed, _SPLIT_STREAM).permutation(total_size)
    train = torch.from_numpy(permutation[:train_size].copy()).to(torch.long)
    validation = torch.from_numpy(permutation[train_size:].copy()).to(torch.long)
    return SplitIndices(train=train, validation=validation)


def create_symmetric_label_noise(
    original_labels: Tensor | Sequence[int],
    *,
    noise_ratio: float,
    data_seed: int,
    num_classes: int = NUM_CLASSES,
) -> LabelMetadata:
    """Create fixed symmetric noise while preserving every original label.

    Corruption selection and replacement labels use independent random streams
    derived from ``data_seed``. Selection uses a fixed random ordering, so runs
    with the same data seed have nested 10%, 20%, and 40% corruption sets.
    """

    if not 0.0 <= noise_ratio <= 1.0:
        raise ValueError("noise_ratio must be between 0 and 1")
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")

    original = torch.as_tensor(original_labels, dtype=torch.long).clone()
    if original.ndim != 1:
        raise ValueError("original_labels must be one-dimensional")
    if len(original) and (
        int(original.min().item()) < 0 or int(original.max().item()) >= num_classes
    ):
        raise ValueError("original_labels contain a class outside the valid range")

    sample_count = len(original)
    corrupted_count = round(sample_count * noise_ratio)

    selection_rng = _data_rng(data_seed, _CORRUPTION_SELECTION_STREAM)
    corruption_order = selection_rng.permutation(sample_count)
    selected = torch.from_numpy(corruption_order[:corrupted_count].copy()).to(
        torch.long
    )

    replacement_rng = _data_rng(data_seed, _CORRUPTION_LABEL_STREAM)
    offsets = torch.from_numpy(
        replacement_rng.integers(
            1,
            num_classes,
            size=sample_count,
            dtype=np.int64,
        )
    )

    training = original.clone()
    is_corrupted = torch.zeros(sample_count, dtype=torch.bool)
    if corrupted_count:
        training[selected] = (original[selected] + offsets[selected]) % num_classes
        is_corrupted[selected] = True

    return LabelMetadata(
        original_labels=original,
        training_labels=training,
        is_corrupted=is_corrupted,
    )


def _clean_label_metadata(labels: Tensor | Sequence[int]) -> LabelMetadata:
    original = torch.as_tensor(labels, dtype=torch.long).clone()
    return LabelMetadata(
        original_labels=original,
        training_labels=original.clone(),
        is_corrupted=torch.zeros(len(original), dtype=torch.bool),
    )


def download_fashion_mnist(data_root: Path) -> None:
    """Download the untouched official train and test files to ``.data``."""

    root = Path(data_root)
    FashionMNIST(root=root, train=True, download=True)
    FashionMNIST(root=root, train=False, download=True)


def build_train_validation_datasets(
    config: DataConfig,
    *,
    transform: ImageTransform | None = None,
) -> TrainValidationDatasets:
    """Build the deterministic noisy-train and clean-validation datasets.

    This function deliberately loads only the official training split. The
    official test split is available only through ``build_final_test_dataset``.
    """

    image_transform = transform or default_transform()
    official_train = FashionMNIST(
        root=config.data_root,
        train=True,
        transform=image_transform,
        download=config.download,
    )
    if len(official_train) != FASHION_MNIST_TRAINING_SIZE:
        raise RuntimeError(
            "Unexpected Fashion-MNIST training size: "
            f"expected {FASHION_MNIST_TRAINING_SIZE}, got {len(official_train)}"
        )

    indices = create_split_indices(
        total_size=FASHION_MNIST_TRAINING_SIZE,
        train_size=TRAIN_SIZE,
        validation_size=VALIDATION_SIZE,
        data_seed=config.data_seed,
    )
    all_labels = torch.as_tensor(official_train.targets, dtype=torch.long)
    train_labels = all_labels[indices.train]
    validation_labels = all_labels[indices.validation]

    noisy_train_labels = create_symmetric_label_noise(
        train_labels,
        noise_ratio=config.noise_ratio,
        data_seed=config.data_seed,
    )
    clean_validation_labels = _clean_label_metadata(validation_labels)

    return TrainValidationDatasets(
        train=LabelTrackingDataset(
            official_train,
            indices.train,
            noisy_train_labels,
        ),
        validation=LabelTrackingDataset(
            official_train,
            indices.validation,
            clean_validation_labels,
        ),
        indices=indices,
    )


def build_train_validation_loaders(
    datasets: TrainValidationDatasets,
    config: TrainConfig,
) -> TrainValidationLoaders:
    """Create loaders whose training order is controlled by ``train_seed``."""

    train_generator = torch.Generator()
    train_generator.manual_seed(config.train_seed)

    train_loader = DataLoader(
        datasets.train,
        batch_size=config.batch_size,
        shuffle=True,
        generator=train_generator,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=False,
    )
    train_evaluation_loader = DataLoader(
        datasets.train,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=False,
    )
    validation_loader = DataLoader(
        datasets.validation,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=False,
    )
    return TrainValidationLoaders(
        train=train_loader,
        train_evaluation=train_evaluation_loader,
        validation=validation_loader,
    )


def build_final_test_dataset(
    data_root: Path,
    *,
    transform: ImageTransform | None = None,
    download: bool = False,
) -> LabelTrackingDataset:
    """Build the clean official test set for the separately gated final step."""

    image_transform = transform or default_transform()
    official_test = FashionMNIST(
        root=Path(data_root),
        train=False,
        transform=image_transform,
        download=download,
    )
    if len(official_test) != TEST_SIZE:
        raise RuntimeError(
            f"Unexpected Fashion-MNIST test size: expected {TEST_SIZE}, "
            f"got {len(official_test)}"
        )

    source_indices = torch.arange(TEST_SIZE, dtype=torch.long)
    labels = _clean_label_metadata(official_test.targets)
    return LabelTrackingDataset(official_test, source_indices, labels)
