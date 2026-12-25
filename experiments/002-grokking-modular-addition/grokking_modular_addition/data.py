"""Read the fixed CSV snapshot and build the token sequences for the model."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from .config import DataConfig


class DataValidationError(ValueError):
    """Raised when a CSV no longer matches its manifest or the task definition."""


@dataclass(frozen=True)
class SplitTensors:
    tokens: Tensor  # (N, 3) int64: [a, b, "=" token = modulus]
    targets: Tensor  # (N,) int64: (a + b) mod modulus
    sha256: str
    rows: int


def _read_manifest(config: DataConfig) -> dict[str, Any]:
    path = config.root / config.manifest_file
    try:
        manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise DataValidationError(f"data manifest not found: {path}") from error
    if manifest.get("modulus") != config.modulus:
        raise DataValidationError(
            f"manifest modulus {manifest.get('modulus')!r} != configured {config.modulus!r}"
        )
    if manifest.get("data_seed") != config.data_seed:
        raise DataValidationError(
            f"manifest data_seed {manifest.get('data_seed')!r} != configured {config.data_seed!r}"
        )
    return manifest


def _split_filename(config: DataConfig, split: str) -> str:
    if split == "train":
        return config.train_file
    if split == "validation":
        return config.validation_file
    if split == "test":
        return config.test_file
    raise ValueError(f"unknown split {split!r}")


def load_split(config: DataConfig, split: str) -> SplitTensors:
    """Verify a split CSV against the manifest, then parse it into tensors.

    Callers that train or tune only ever request ``train`` and ``validation``;
    ``test`` is loaded exclusively by the one-time final-test command.
    """

    manifest = _read_manifest(config)
    filename = _split_filename(config, split)
    path = config.root / filename
    try:
        raw = path.read_bytes()
    except FileNotFoundError as error:
        raise DataValidationError(f"data file not found: {path}") from error
    digest = hashlib.sha256(raw).hexdigest()
    entry = manifest.get("files", {}).get(filename)
    if not isinstance(entry, dict):
        raise DataValidationError(f"{filename} is missing from the data manifest")
    if digest != entry.get("sha256"):
        raise DataValidationError(
            f"{filename} changed: SHA-256 does not match the manifest"
        )
    if entry.get("columns") != ["id", "a", "b", "target"]:
        raise DataValidationError(
            f"unexpected columns for {filename}: {entry.get('columns')!r}"
        )

    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    if reader.fieldnames != ["id", "a", "b", "target"]:
        raise DataValidationError(
            f"unexpected CSV header in {path}: {reader.fieldnames!r}"
        )
    raw_rows = list(reader)
    if len(raw_rows) != entry.get("rows"):
        raise DataValidationError(
            f"{filename} has {len(raw_rows)} rows, manifest says {entry.get('rows')!r}"
        )

    ids = torch.tensor([int(row["id"]) for row in raw_rows], dtype=torch.int64)
    a_values = torch.tensor([int(row["a"]) for row in raw_rows], dtype=torch.int64)
    b_values = torch.tensor([int(row["b"]) for row in raw_rows], dtype=torch.int64)
    targets = torch.tensor([int(row["target"]) for row in raw_rows], dtype=torch.int64)
    modulus = config.modulus
    if not bool(((a_values >= 0) & (a_values < modulus)).all()):
        raise DataValidationError(f"a value out of range in {filename}")
    if not bool(((b_values >= 0) & (b_values < modulus)).all()):
        raise DataValidationError(f"b value out of range in {filename}")
    if not torch.equal(ids, a_values * modulus + b_values):
        raise DataValidationError(f"id != a * modulus + b in {filename}")
    if not torch.equal(targets, (a_values + b_values) % modulus):
        raise DataValidationError(f"target != (a + b) mod modulus in {filename}")

    equals = torch.full_like(a_values, modulus)
    tokens = torch.stack((a_values, b_values, equals), dim=1)
    return SplitTensors(
        tokens=tokens, targets=targets, sha256=digest, rows=len(raw_rows)
    )


def load_training_validation(
    config: DataConfig,
) -> tuple[SplitTensors, SplitTensors, str]:
    """Load the two development splits and return a combined data fingerprint."""

    train = load_split(config, "train")
    validation = load_split(config, "validation")
    fingerprint = hashlib.sha256(
        f"train={train.sha256}\nvalidation={validation.sha256}\n".encode()
    ).hexdigest()
    return train, validation, fingerprint


def load_test(config: DataConfig) -> SplitTensors:
    """Load the test split. This function is called only by ``final_test``."""

    return load_split(config, "test")
