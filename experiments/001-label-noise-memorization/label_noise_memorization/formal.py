"""Orchestration for the committed twelve-run primary experiment."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from label_noise_memorization.config import (
    DataConfig,
    ExperimentConfig,
    FormalPlanConfig,
    OutputConfig,
    TrainConfig,
)
from label_noise_memorization.device import resolve_device
from label_noise_memorization.metrics import EpochMetrics
from label_noise_memorization.train import (
    GitMetadata,
    TrainingRun,
    read_git_metadata,
    run_training,
)

FormalRunStartCallback = Callable[[int, int, ExperimentConfig], None]
FormalEpochCallback = Callable[[int, int, ExperimentConfig, EpochMetrics], None]


class FormalRunError(RuntimeError):
    """Raised when a formal comparison cannot safely start."""


@dataclass(frozen=True, slots=True)
class FormalBatchResult:
    batch_directory: Path
    runs: tuple[TrainingRun, ...]
    git_commit: str


def build_formal_run_configs(
    plan: FormalPlanConfig,
    *,
    output_root: Path | None = None,
) -> tuple[ExperimentConfig, ...]:
    """Expand the fixed noise-ratio and training-seed Cartesian product."""

    run_output_root = plan.output_root if output_root is None else Path(output_root)
    return tuple(
        ExperimentConfig(
            run_kind="formal",
            data=DataConfig(
                data_root=plan.data_root,
                data_seed=plan.data_seed,
                noise_ratio=noise_ratio,
                download=plan.download,
            ),
            model=plan.model,
            train=TrainConfig(
                train_seed=train_seed,
                epochs=plan.epochs,
                batch_size=plan.batch_size,
                num_workers=plan.num_workers,
                pin_memory=plan.pin_memory,
                device=plan.device,
            ),
            optimization=plan.optimization,
            output=OutputConfig(root=run_output_root),
        )
        for noise_ratio in plan.noise_ratios
        for train_seed in plan.train_seeds
    )


def validate_formal_preflight(git_metadata: GitMetadata) -> str:
    """Require an identifiable commit and a completely clean worktree."""

    commit = git_metadata["commit"]
    dirty = git_metadata["dirty"]
    if commit is None:
        raise FormalRunError("formal runs require a readable Git commit")
    if dirty is None:
        raise FormalRunError("formal runs require a readable Git worktree status")
    if dirty:
        raise FormalRunError(
            "formal runs require a clean Git worktree; commit or remove changes first"
        )
    return commit


def run_formal_batch(
    plan: FormalPlanConfig,
    *,
    on_run_start: FormalRunStartCallback | None = None,
    on_epoch_end: FormalEpochCallback | None = None,
) -> FormalBatchResult:
    """Run all formal comparisons sequentially from one clean revision."""

    started_at = datetime.now(UTC)
    git_metadata = read_git_metadata()
    git_commit = validate_formal_preflight(git_metadata)
    resolve_device(plan.device)

    batch_id = _batch_id(started_at, git_commit)
    batch_directory = plan.output_root / batch_id
    batch_directory.mkdir(parents=True, exist_ok=False)
    run_configs = build_formal_run_configs(plan, output_root=batch_directory)
    completed: list[tuple[ExperimentConfig, TrainingRun]] = []
    manifest_path = batch_directory / "batch_manifest.json"
    _write_batch_manifest(
        manifest_path=manifest_path,
        batch_id=batch_id,
        status="running",
        plan=plan,
        run_configs=run_configs,
        completed=completed,
        git_metadata=git_metadata,
        started_at=started_at,
    )

    try:
        total_runs = len(run_configs)
        for run_index, config in enumerate(run_configs, start=1):
            if on_run_start is not None:
                on_run_start(run_index, total_runs, config)

            def report_epoch(
                metrics: EpochMetrics,
                *,
                index: int = run_index,
                run_config: ExperimentConfig = config,
            ) -> None:
                if on_epoch_end is not None:
                    on_epoch_end(index, total_runs, run_config, metrics)

            result = run_training(
                config,
                on_epoch_end=report_epoch,
                git_metadata=git_metadata,
            )
            completed.append((config, result))
            _write_batch_manifest(
                manifest_path=manifest_path,
                batch_id=batch_id,
                status="running",
                plan=plan,
                run_configs=run_configs,
                completed=completed,
                git_metadata=git_metadata,
                started_at=started_at,
            )
    except BaseException as error:
        _write_batch_manifest(
            manifest_path=manifest_path,
            batch_id=batch_id,
            status="failed",
            plan=plan,
            run_configs=run_configs,
            completed=completed,
            git_metadata=git_metadata,
            started_at=started_at,
            error=error,
        )
        raise

    _write_batch_manifest(
        manifest_path=manifest_path,
        batch_id=batch_id,
        status="completed",
        plan=plan,
        run_configs=run_configs,
        completed=completed,
        git_metadata=git_metadata,
        started_at=started_at,
        finished_at=datetime.now(UTC),
    )
    return FormalBatchResult(
        batch_directory=batch_directory,
        runs=tuple(result for _, result in completed),
        git_commit=git_commit,
    )


def _write_batch_manifest(
    *,
    manifest_path: Path,
    batch_id: str,
    status: str,
    plan: FormalPlanConfig,
    run_configs: tuple[ExperimentConfig, ...],
    completed: list[tuple[ExperimentConfig, TrainingRun]],
    git_metadata: GitMetadata,
    started_at: datetime,
    finished_at: datetime | None = None,
    error: BaseException | None = None,
) -> None:
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "batch_id": batch_id,
        "run_kind": "formal",
        "status": status,
        "started_at": started_at.isoformat(),
        "updated_at": datetime.now(UTC).isoformat(),
        "finished_at": None if finished_at is None else finished_at.isoformat(),
        "git": git_metadata,
        "plan": _formal_plan_metadata(plan),
        "planned_runs": [
            {
                "noise_ratio": config.data.noise_ratio,
                "train_seed": config.train.train_seed,
            }
            for config in run_configs
        ],
        "completed_runs": [
            {
                "noise_ratio": config.data.noise_ratio,
                "train_seed": config.train.train_seed,
                "run_directory": result.run_directory.name,
                "best_validation_epoch": result.best_validation_epoch,
                "device": result.device,
            }
            for config, result in completed
        ],
        "error": (
            None
            if error is None
            else {"type": type(error).__name__, "message": str(error)}
        ),
    }
    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, sort_keys=True)
        file.write("\n")


def _formal_plan_metadata(plan: FormalPlanConfig) -> dict[str, Any]:
    return {
        "data": {
            "root": str(plan.data_root),
            "data_seed": plan.data_seed,
            "noise_ratios": list(plan.noise_ratios),
        },
        "model": {"name": plan.model.name},
        "loader": {
            "batch_size": plan.batch_size,
            "num_workers": plan.num_workers,
            "pin_memory": plan.pin_memory,
        },
        "training": {
            "train_seeds": list(plan.train_seeds),
            "epochs": plan.epochs,
        },
        "optimization": {
            "name": plan.optimization.name,
            "learning_rate": plan.optimization.learning_rate,
        },
        "runtime": {"device": plan.device},
        "output": {"root": str(plan.output_root)},
    }


def _batch_id(started_at: datetime, git_commit: str) -> str:
    timestamp = started_at.strftime("%Y%m%dT%H%M%S%fZ")
    return f"{timestamp}_{git_commit[:12]}"
