"""One-time isolated evaluation of saved checkpoints on the test split."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import torch

from .config import config_from_dict
from .data import load_test
from .formal import BATCH_MANIFEST_FILENAME
from .metrics import evaluate
from .model import Transformer
from .runtime import (
    code_digest,
    display_path,
    environment_info,
    git_info,
    now_utc,
    resolve_device,
)
from .train import (
    FINAL_CHECKPOINT_FILENAME,
    FORMAT_VERSION,
    MEMORIZE_CHECKPOINT_FILENAME,
    atomic_write_json,
    atomic_write_text,
)

TEST_METRICS_FILENAME = "test_metrics.csv"
TEST_MANIFEST_FILENAME = "test_manifest.json"
TEST_METRIC_COLUMNS = (
    "run_id",
    "weight_decay",
    "train_seed",
    "checkpoint",
    "checkpoint_step",
    "test_loss",
    "test_accuracy",
)


class FinalTestError(RuntimeError):
    """Raised when the one-time test evaluation is not allowed."""


def _csv_text(rows: list[dict[str, Any]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer, fieldnames=list(TEST_METRIC_COLUMNS), lineterminator="\n"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row[column] for column in TEST_METRIC_COLUMNS})
    return buffer.getvalue()


def evaluate_checkpoint(
    checkpoint_path: Path,
    *,
    expected_kind: str,
    expected_step: int,
    expected_fingerprint: dict[str, Any],
    config: Any,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
) -> tuple[float, float]:
    """Load one model checkpoint after checking it belongs to the expected run."""

    if not checkpoint_path.exists():
        raise FinalTestError(f"missing checkpoint: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("kind") != expected_kind:
        raise FinalTestError(
            f"{checkpoint_path} has kind {payload.get('kind')!r}, expected {expected_kind!r}"
        )
    if int(payload.get("step", -1)) != expected_step:
        raise FinalTestError(
            f"{checkpoint_path} is at step {payload.get('step')!r}, expected {expected_step}"
        )
    if payload.get("fingerprint") != expected_fingerprint:
        raise FinalTestError(
            f"{checkpoint_path} does not match its run manifest fingerprint"
        )

    model = Transformer(config.model, modulus=config.data.modulus).to(device)
    model.load_state_dict(payload["model_state_dict"])
    return evaluate(model, tokens, targets)


def final_test(
    batch_dir: Path | str,
    *,
    device_requested: str | None = None,
    require_clean_worktree: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Evaluate every run's M/F checkpoints once on the test split.

    The command refuses to run unless the batch is a completed formal batch and
    neither test artifact already exists. No result returned here feeds back
    into training or configuration decisions.
    """

    batch_path = Path(batch_dir).resolve()
    batch_manifest_path = batch_path / BATCH_MANIFEST_FILENAME
    if not batch_manifest_path.exists():
        raise FinalTestError(f"batch manifest not found: {batch_manifest_path}")
    batch_manifest = json.loads(batch_manifest_path.read_text(encoding="utf-8"))
    if batch_manifest.get("kind") != "formal":
        raise FinalTestError("final-test applies only to a formal batch")
    runs = batch_manifest.get("runs", [])
    if not runs or any(entry.get("status") != "completed" for entry in runs):
        raise FinalTestError("all formal runs must be completed before final-test")

    git = git_info()
    if require_clean_worktree and not git["clean"]:
        raise FinalTestError(
            "final-test requires a clean Git worktree. Commit the formal results first."
        )
    metrics_path = batch_path / TEST_METRICS_FILENAME
    test_manifest_path = batch_path / TEST_MANIFEST_FILENAME
    if metrics_path.exists() or test_manifest_path.exists():
        raise FinalTestError(
            f"test results already exist in {batch_path}; the test set is evaluated once."
        )

    config = config_from_dict(batch_manifest["config"])
    device = resolve_device(device_requested or str(batch_manifest["device"]))
    test_split = load_test(config.data)
    tokens = test_split.tokens.to(device)
    targets = test_split.targets.to(device)
    batch_id = str(batch_manifest["batch_id"])
    checkpoint_batch_dir = config.experiment.checkpoint_root / batch_id

    rows: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []
    for entry in runs:
        run_id = str(entry["run_id"])
        run_dir = batch_path / run_id
        run_manifest_path = run_dir / "manifest.json"
        if not run_manifest_path.exists():
            raise FinalTestError(f"run manifest not found: {run_manifest_path}")
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        if run_manifest.get("status") != "completed":
            raise FinalTestError(f"run {run_id} is not marked completed")
        if float(run_manifest["weight_decay"]) != float(entry["weight_decay"]):
            raise FinalTestError(
                f"run {run_id} weight_decay disagrees with batch manifest"
            )
        if int(run_manifest["train_seed"]) != int(entry["train_seed"]):
            raise FinalTestError(
                f"run {run_id} train_seed disagrees with batch manifest"
            )

        fingerprint = run_manifest["fingerprint"]
        events = run_manifest["events"]
        run_checkpoint_dir = checkpoint_batch_dir / run_id
        candidates: list[tuple[str, Path, int]] = []
        if events.get("memorize_step") is not None:
            candidates.append(
                (
                    "memorize",
                    run_checkpoint_dir / MEMORIZE_CHECKPOINT_FILENAME,
                    int(events["memorize_step"]),
                )
            )
        candidates.append(
            (
                "final",
                run_checkpoint_dir / FINAL_CHECKPOINT_FILENAME,
                int(run_manifest["steps_completed"]),
            )
        )

        for kind, path, checkpoint_step in candidates:
            test_loss, test_accuracy = evaluate_checkpoint(
                path,
                expected_kind=kind,
                expected_step=checkpoint_step,
                expected_fingerprint=fingerprint,
                config=config,
                tokens=tokens,
                targets=targets,
                device=device,
            )
            row = {
                "run_id": run_id,
                "weight_decay": float(entry["weight_decay"]),
                "train_seed": int(entry["train_seed"]),
                "checkpoint": kind,
                "checkpoint_step": checkpoint_step,
                "test_loss": test_loss,
                "test_accuracy": test_accuracy,
            }
            rows.append(row)
            checkpoints.append(
                {
                    "run_id": run_id,
                    "checkpoint": kind,
                    "path": display_path(path),
                    "step": checkpoint_step,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
            if verbose:
                print(
                    f"[final-test] {run_id} {kind}@{checkpoint_step}: "
                    f"loss={test_loss:.6f} acc={test_accuracy:.6f}",
                    flush=True,
                )

    metrics_text = _csv_text(rows)
    manifest = {
        "format_version": FORMAT_VERSION,
        "batch_id": batch_id,
        "created_at": now_utc(),
        "git": git,
        "code_digest": code_digest(),
        "device": str(device),
        "environment": environment_info(device),
        "data": {
            "test_file": config.data.test_file,
            "test_sha256": test_split.sha256,
            "test_rows": test_split.rows,
        },
        "test_metrics_sha256": hashlib.sha256(metrics_text.encode("utf-8")).hexdigest(),
        "checkpoints": checkpoints,
        "note": "Test set used once after all formal runs; never used for tuning or selection.",
    }
    # The test artifacts gate above was checked before any evaluation.
    atomic_write_text(metrics_path, metrics_text)
    atomic_write_json(test_manifest_path, manifest)
    if verbose:
        print(f"Wrote {metrics_path} and {test_manifest_path}", flush=True)
    return {
        "batch_dir": str(batch_path),
        "test_metrics": str(metrics_path),
        "test_manifest": str(test_manifest_path),
        "rows": rows,
    }
