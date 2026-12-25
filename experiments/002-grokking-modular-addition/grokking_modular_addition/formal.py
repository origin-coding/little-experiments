"""Batch orchestration for pilot and formal runs.

Each (weight_decay, train_seed) pair is one resumable run. Batch identifiers
include the Git revision, source-code digest and configuration fingerprint, so
rerunning the same command after an interruption finds the same directory and
continues from the latest checkpoint. Completed runs are skipped.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from .config import ProjectConfig, config_fingerprint, config_to_dict
from .runtime import (
    code_digest,
    display_path,
    environment_info,
    git_info,
    now_utc,
    resolve_device,
)
from .train import (
    CheckpointError,
    atomic_write_json,
    run_single,
)

FORMAT_VERSION = 1
BATCH_MANIFEST_FILENAME = "batch_manifest.json"


class BatchError(RuntimeError):
    """Raised when a batch cannot be started or resumed safely."""


def run_id_for(weight_decay: float, train_seed: int) -> str:
    return f"wd{weight_decay:g}_seed{train_seed}"


def plan_runs(config: ProjectConfig) -> list[dict[str, Any]]:
    """Return the fixed run matrix in configuration order."""

    return [
        {
            "run_id": run_id_for(weight_decay, train_seed),
            "weight_decay": float(weight_decay),
            "train_seed": int(train_seed),
            "status": "pending",
        }
        for weight_decay in config.training.weight_decays
        for train_seed in config.training.train_seeds
    ]


def make_batch_id(
    config: ProjectConfig,
    *,
    device: torch.device,
    git_revision: str | None,
    code: str,
) -> str:
    config_hash = config_fingerprint(config, str(device))
    git_short = (git_revision or "nogit")[:8]
    return f"{git_short}-{code[:8]}-{config_hash[:8]}"


def batch_paths(config: ProjectConfig, batch_id: str) -> tuple[Path, Path]:
    return (
        config.experiment.output_root / batch_id,
        config.experiment.checkpoint_root / batch_id,
    )


def run_batch(
    config: ProjectConfig,
    *,
    device_requested: str | None = None,
    require_clean_worktree: bool = False,
    pause_after_step: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run or resume every planned run. This is the entry used by pilot/formal."""

    git = git_info()
    if require_clean_worktree and not git["clean"]:
        raise BatchError(
            "formal runs require a completely clean Git worktree. Commit or stash "
            "your changes first; use the smoke command for development checks."
        )
    device = resolve_device(device_requested or config.runtime.device)
    code = code_digest()
    batch_id = make_batch_id(
        config,
        device=device,
        git_revision=git.get("revision"),
        code=code,
    )
    batch_dir, checkpoint_batch_dir = batch_paths(config, batch_id)
    batch_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_batch_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = batch_dir / BATCH_MANIFEST_FILENAME

    config_hash = config_fingerprint(config, str(device))
    created_at = now_utc()
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        same_fingerprint = (
            existing.get("config_fingerprint") == config_hash
            and existing.get("code_digest") == code
            and (existing.get("git") or {}).get("revision") == git.get("revision")
            and existing.get("device") == str(device)
        )
        if not same_fingerprint:
            raise BatchError(
                f"existing batch {manifest_path} has a different fingerprint; "
                "refusing to mix code, configuration, or device."
            )
        created_at = str(existing.get("created_at", created_at))

    planned = plan_runs(config)
    manifest: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "batch_id": batch_id,
        "kind": config.experiment.kind,
        "status": "running",
        "config": config_to_dict(config),
        "config_fingerprint": config_hash,
        "device": str(device),
        "environment": environment_info(device),
        "git": git,
        "code_digest": code,
        "created_at": created_at,
        "updated_at": now_utc(),
        "batch_dir": display_path(batch_dir),
        "checkpoint_dir": display_path(checkpoint_batch_dir),
        "runs": [dict(item) for item in planned],
    }
    atomic_write_json(manifest_path, manifest)

    if verbose:
        print(
            f"Batch {batch_id} ({config.experiment.kind}) at {batch_dir} | "
            f"device={device} | runs={len(planned)}",
            flush=True,
        )

    for index, item in enumerate(planned):
        run_id = str(item["run_id"])
        run_dir = batch_dir / run_id
        run_checkpoint_dir = checkpoint_batch_dir / run_id
        try:
            summary = run_single(
                config,
                weight_decay=float(item["weight_decay"]),
                train_seed=int(item["train_seed"]),
                device=device,
                run_dir=run_dir,
                checkpoint_dir=run_checkpoint_dir,
                git=git,
                code=code,
                pause_after_step=pause_after_step,
                verbose=verbose,
            )
        except CheckpointError as error:
            raise BatchError(f"run {run_id}: {error}") from error

        manifest["runs"][index] = {
            **item,
            "status": summary["status"],
            "steps_completed": summary["steps_completed"],
            "events": summary["events"],
            "delay_steps": summary["delay_steps"],
            "final_metrics": summary["final_metrics"],
            "metrics": f"{run_id}/{Path('metrics.csv').name}",
            "manifest": f"{run_id}/manifest.json",
            "checkpoint_dir": display_path(run_checkpoint_dir),
        }
        manifest["updated_at"] = now_utc()
        all_completed = all(
            entry["status"] == "completed" for entry in manifest["runs"]
        )
        manifest["status"] = "completed" if all_completed else "running"
        atomic_write_json(manifest_path, manifest)

        if summary["status"] != "completed":
            if verbose:
                print(
                    f"Batch paused at run {run_id} (step {summary['steps_completed']}). "
                    "Rerun the same command to resume.",
                    flush=True,
                )
            return {
                "batch_id": batch_id,
                "batch_dir": str(batch_dir),
                "status": "paused",
                "runs": manifest["runs"],
            }

    if verbose:
        print(f"Batch {batch_id} completed: {batch_dir}", flush=True)
    return {
        "batch_id": batch_id,
        "batch_dir": str(batch_dir),
        "status": "completed",
        "runs": manifest["runs"],
    }
