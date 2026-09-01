import torch

from label_noise_memorization.data import (
    create_split_indices,
    create_symmetric_label_noise,
)


def test_split_and_symmetric_noise_are_reproducible() -> None:
    first_split = create_split_indices(
        total_size=60,
        train_size=50,
        validation_size=10,
        data_seed=2025,
    )
    second_split = create_split_indices(
        total_size=60,
        train_size=50,
        validation_size=10,
        data_seed=2025,
    )

    assert torch.equal(first_split.train, second_split.train)
    assert torch.equal(first_split.validation, second_split.validation)
    assert torch.equal(
        torch.sort(torch.cat((first_split.train, first_split.validation))).values,
        torch.arange(60),
    )

    labels = torch.arange(100) % 10
    metadata = {
        ratio: create_symmetric_label_noise(
            labels,
            noise_ratio=ratio,
            data_seed=2025,
        )
        for ratio in (0.1, 0.2, 0.4)
    }

    for ratio, label_metadata in metadata.items():
        mask = label_metadata.is_corrupted
        assert int(mask.sum().item()) == round(len(labels) * ratio)
        assert torch.equal(label_metadata.original_labels, labels)
        assert torch.equal(
            label_metadata.training_labels[~mask],
            labels[~mask],
        )
        assert torch.all(
            label_metadata.training_labels[mask] != label_metadata.original_labels[mask]
        )

    repeated = create_symmetric_label_noise(
        labels,
        noise_ratio=0.4,
        data_seed=2025,
    )
    assert torch.equal(repeated.training_labels, metadata[0.4].training_labels)
    assert torch.equal(repeated.is_corrupted, metadata[0.4].is_corrupted)
    assert torch.all(~metadata[0.1].is_corrupted | metadata[0.2].is_corrupted)
    assert torch.all(~metadata[0.2].is_corrupted | metadata[0.4].is_corrupted)
