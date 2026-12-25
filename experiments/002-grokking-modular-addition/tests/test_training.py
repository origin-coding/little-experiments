from __future__ import annotations

import csv
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from grokking_modular_addition.config import ProjectConfig
from grokking_modular_addition.train import (
    FINAL_CHECKPOINT_FILENAME,
    LATEST_CHECKPOINT_FILENAME,
    MANIFEST_FILENAME,
    MEMORIZE_CHECKPOINT_FILENAME,
    METRICS_FILENAME,
    CheckpointMismatchError,
    run_single,
    smoke_test,
)

TinyConfigFactory = Callable[..., ProjectConfig]


def assert_nested_equal(left: Any, right: Any, path: str = "root") -> None:
    assert type(left) is type(right), f"type mismatch at {path}"
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right), f"tensor mismatch at {path}"
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), f"key mismatch at {path}"
        for key in left:
            assert_nested_equal(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), f"length mismatch at {path}"
        for index, (l_item, r_item) in enumerate(zip(left, right, strict=True)):
            assert_nested_equal(l_item, r_item, f"{path}[{index}]")
    else:
        assert left == right, f"value mismatch at {path}: {left!r} != {right!r}"


def test_run_single_completes_writes_artifacts_and_skips_completed(
    tmp_path: Path, make_tiny_config: TinyConfigFactory
) -> None:
    config = make_tiny_config(max_steps=4, eval_every=1)
    run_dir = tmp_path / "run"
    checkpoint_dir = tmp_path / "checkpoints"

    summary = run_single(
        config,
        weight_decay=1.0,
        train_seed=0,
        device="cpu",
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        verbose=False,
        handle_interrupt=False,
    )
    assert summary["status"] == "completed"
    assert summary["steps_completed"] == 4
    assert summary["events"]["memorize_step"] == 0
    assert summary["events"]["grok_step"] == 0
    assert summary["delay_steps"] == 0

    for filename in (
        METRICS_FILENAME,
        MANIFEST_FILENAME,
        LATEST_CHECKPOINT_FILENAME,
        MEMORIZE_CHECKPOINT_FILENAME,
        FINAL_CHECKPOINT_FILENAME,
    ):
        assert (run_dir / filename).exists() or (checkpoint_dir / filename).exists()

    with (run_dir / METRICS_FILENAME).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["step"]) for row in rows] == [0, 1, 2, 3, 4]
    assert all(float(row["validation_accuracy"]) >= 0.0 for row in rows)

    manifest = json.loads((run_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["steps_completed"] == 4
    assert manifest["events"]["memorize_step"] == 0
    assert manifest["weight_decay"] == 1.0
    assert manifest["train_seed"] == 0
    assert manifest["number_of_parameters"] > 0
    assert set(manifest["fingerprint"]) == {
        "config",
        "weight_decay",
        "train_seed",
        "device",
        "data_digest",
        "git_revision",
        "code_digest",
    }

    final_bytes = (checkpoint_dir / FINAL_CHECKPOINT_FILENAME).read_bytes()
    skipped = run_single(
        config,
        weight_decay=1.0,
        train_seed=0,
        device="cpu",
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        verbose=False,
        handle_interrupt=False,
    )
    assert skipped["status"] == "completed"
    assert (checkpoint_dir / FINAL_CHECKPOINT_FILENAME).read_bytes() == final_bytes


def test_pause_then_resume_matches_uninterrupted_run(
    tmp_path: Path, make_tiny_config: TinyConfigFactory
) -> None:
    config = make_tiny_config(max_steps=4, eval_every=1)
    full_dir = tmp_path / "full"
    full_checkpoint_dir = tmp_path / "full_checkpoints"
    partial_dir = tmp_path / "partial"
    partial_checkpoint_dir = tmp_path / "partial_checkpoints"

    full_summary = run_single(
        config,
        weight_decay=1.0,
        train_seed=0,
        device="cpu",
        run_dir=full_dir,
        checkpoint_dir=full_checkpoint_dir,
        verbose=False,
        handle_interrupt=False,
    )
    paused = run_single(
        config,
        weight_decay=1.0,
        train_seed=0,
        device="cpu",
        run_dir=partial_dir,
        checkpoint_dir=partial_checkpoint_dir,
        pause_after_step=2,
        verbose=False,
        handle_interrupt=False,
    )
    assert paused["status"] == "paused"
    assert paused["steps_completed"] == 2
    resumed = run_single(
        config,
        weight_decay=1.0,
        train_seed=0,
        device="cpu",
        run_dir=partial_dir,
        checkpoint_dir=partial_checkpoint_dir,
        verbose=False,
        handle_interrupt=False,
    )
    assert full_summary["status"] == resumed["status"] == "completed"
    assert full_summary["steps_completed"] == resumed["steps_completed"] == 4
    assert full_summary["events"] == resumed["events"]

    assert (full_dir / METRICS_FILENAME).read_bytes() == (
        partial_dir / METRICS_FILENAME
    ).read_bytes()
    final_full = torch.load(
        full_checkpoint_dir / FINAL_CHECKPOINT_FILENAME,
        map_location="cpu",
        weights_only=False,
    )
    final_partial = torch.load(
        partial_checkpoint_dir / FINAL_CHECKPOINT_FILENAME,
        map_location="cpu",
        weights_only=False,
    )
    assert_nested_equal(final_full, final_partial, "final")

    latest_full = torch.load(
        full_checkpoint_dir / LATEST_CHECKPOINT_FILENAME,
        map_location="cpu",
        weights_only=False,
    )
    latest_partial = torch.load(
        partial_checkpoint_dir / LATEST_CHECKPOINT_FILENAME,
        map_location="cpu",
        weights_only=False,
    )
    for key in (
        "format_version",
        "step",
        "status",
        "model_state_dict",
        "optimizer_state_dict",
        "events",
        "history",
        "rng_state",
        "fingerprint",
    ):
        assert_nested_equal(latest_full[key], latest_partial[key], f"latest.{key}")


def test_resume_refuses_a_different_weight_decay(
    tmp_path: Path, make_tiny_config: TinyConfigFactory
) -> None:
    config = make_tiny_config(
        max_steps=4,
        eval_every=1,
        weight_decays=(0.0, 1.0),
    )
    run_dir = tmp_path / "run"
    checkpoint_dir = tmp_path / "checkpoints"
    paused = run_single(
        config,
        weight_decay=1.0,
        train_seed=0,
        device="cpu",
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        pause_after_step=2,
        verbose=False,
        handle_interrupt=False,
    )
    assert paused["status"] == "paused"
    with pytest.raises(CheckpointMismatchError, match="weight_decay"):
        run_single(
            config,
            weight_decay=0.0,
            train_seed=0,
            device="cpu",
            run_dir=run_dir,
            checkpoint_dir=checkpoint_dir,
            verbose=False,
            handle_interrupt=False,
        )


def test_smoke_test_on_tiny_cpu_config(
    make_tiny_config: TinyConfigFactory,
) -> None:
    config = make_tiny_config(max_steps=1, eval_every=1)
    result = smoke_test(config, device_requested="cpu", steps=1, verbose=False)
    assert result["status"] == "ok"
    assert result["device"] == "cpu"
    assert result["steps"] == 1
    assert result["parameters"] > 0
