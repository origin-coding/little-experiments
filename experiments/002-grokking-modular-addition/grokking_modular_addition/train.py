"""Resumable full-batch training loop for Experiment 002.

The training loop is deliberately plain PyTorch:
    full-batch forward/backward -> AdamW update -> evaluation every N steps.
No training framework is used. Everything needed to resume exactly is written
atomically after every evaluation.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import signal
import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import (
    ProjectConfig,
    config_fingerprint,
    config_to_dict,
)
from .data import load_training_validation
from .metrics import EventState, evaluate, update_events, weight_norm
from .model import Transformer, trainable_parameter_count
from .runtime import (
    code_digest,
    display_path,
    environment_info,
    git_info,
    now_utc,
    resolve_device,
)

FORMAT_VERSION = 1
METRICS_FILENAME = "metrics.csv"
MANIFEST_FILENAME = "manifest.json"
LATEST_CHECKPOINT_FILENAME = "latest.pt"
MEMORIZE_CHECKPOINT_FILENAME = "memorize.pt"
FINAL_CHECKPOINT_FILENAME = "final.pt"
METRIC_COLUMNS = (
    "step",
    "train_loss",
    "train_accuracy",
    "validation_loss",
    "validation_accuracy",
    "weight_norm",
)


class CheckpointError(RuntimeError):
    """Base class for checkpoint problems."""


class CheckpointMismatchError(CheckpointError):
    """A checkpoint belongs to different code, config, data, device, or run."""


class CheckpointCorruptionError(CheckpointError):
    """Run artifacts exist but an essential saved file is missing or malformed."""


# ---------------------------------------------------------------------------
# Atomic artifact helpers
# ---------------------------------------------------------------------------


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def metrics_csv_text(history: list[dict[str, float | int]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer, fieldnames=list(METRIC_COLUMNS), lineterminator="\n"
    )
    writer.writeheader()
    for row in history:
        writer.writerow({column: row[column] for column in METRIC_COLUMNS})
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Run state and checkpoint helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path
    checkpoint_dir: Path

    @property
    def metrics_path(self) -> Path:
        return self.run_dir / METRICS_FILENAME

    @property
    def manifest_path(self) -> Path:
        return self.run_dir / MANIFEST_FILENAME

    @property
    def latest_checkpoint_path(self) -> Path:
        return self.checkpoint_dir / LATEST_CHECKPOINT_FILENAME

    @property
    def memorize_checkpoint_path(self) -> Path:
        return self.checkpoint_dir / MEMORIZE_CHECKPOINT_FILENAME

    @property
    def final_checkpoint_path(self) -> Path:
        return self.checkpoint_dir / FINAL_CHECKPOINT_FILENAME


def paths_for_run(run_dir: Path, checkpoint_dir: Path) -> RunPaths:
    return RunPaths(run_dir=run_dir, checkpoint_dir=checkpoint_dir)


def build_optimizer(
    model: nn.Module, config: ProjectConfig, weight_decay: float
) -> torch.optim.AdamW:
    """Create AdamW. Weight decay is the only varying optimisation parameter."""

    return torch.optim.AdamW(
        model.parameters(),
        lr=config.optimization.learning_rate,
        betas=config.optimization.betas,
        eps=config.optimization.eps,
        weight_decay=weight_decay,
    )


def run_fingerprint(
    config: ProjectConfig,
    *,
    weight_decay: float,
    train_seed: int,
    device: torch.device,
    data_digest: str,
    git_revision: str | None,
    code: str,
) -> dict[str, Any]:
    """Everything that must match for a checkpoint to be resumed safely."""

    return {
        "config": config_fingerprint(config, str(device)),
        "weight_decay": float(weight_decay),
        "train_seed": int(train_seed),
        "device": str(device),
        "data_digest": data_digest,
        "git_revision": git_revision,
        "code_digest": code,
    }


def _verify_fingerprint(saved: Any, current: dict[str, Any], path: Path) -> None:
    if not isinstance(saved, dict):
        raise CheckpointMismatchError(f"checkpoint has no fingerprint: {path}")
    differences = [key for key, value in current.items() if saved.get(key) != value]
    if differences:
        raise CheckpointMismatchError(
            f"checkpoint {path} does not match this run on: {', '.join(differences)}. "
            "Refusing to resume; use the original configuration/code/device or "
            "a fresh output directory."
        )


def _seed_training(seed: int, device: torch.device) -> None:
    torch.manual_seed(seed)
    if device.type == "xpu":
        torch.xpu.manual_seed(seed)


def _capture_rng_state(device: torch.device) -> dict[str, Tensor]:
    state = {"cpu": torch.get_rng_state()}
    if device.type == "xpu":
        state["xpu"] = torch.xpu.get_rng_state()
    return state


def _restore_rng_state(state: dict[str, Tensor], device: torch.device) -> None:
    if "cpu" not in state:
        raise CheckpointCorruptionError(
            "checkpoint RNG state is missing the CPU stream"
        )
    torch.set_rng_state(state["cpu"])
    if device.type == "xpu":
        if "xpu" not in state:
            raise CheckpointCorruptionError(
                "checkpoint RNG state is missing the XPU stream"
            )
        torch.xpu.set_rng_state(state["xpu"])


def _summary(
    run_id: str,
    status: str,
    history: list[dict[str, float | int]],
    events: EventState,
) -> dict[str, Any]:
    last = history[-1] if history else None
    return {
        "run_id": run_id,
        "status": status,
        "steps_completed": int(last["step"]) if last is not None else 0,
        "events": events.to_dict(),
        "delay_steps": events.delay_steps,
        "final_metrics": last,
    }


def _manifest_payload(
    *,
    paths: RunPaths,
    config: ProjectConfig,
    weight_decay: float,
    train_seed: int,
    device: torch.device,
    fingerprint: dict[str, Any],
    history: list[dict[str, float | int]],
    events: EventState,
    status: str,
    started_at: str,
) -> dict[str, Any]:
    last = history[-1] if history else None
    return {
        "format_version": FORMAT_VERSION,
        "run_id": paths.run_dir.name,
        "status": status,
        "weight_decay": float(weight_decay),
        "train_seed": int(train_seed),
        "config": config_to_dict(config),
        "fingerprint": fingerprint,
        "device": str(device),
        "environment": environment_info(device),
        "started_at": started_at,
        "updated_at": now_utc(),
        "steps_completed": int(last["step"]) if last is not None else 0,
        "step_budget": config.training.max_steps,
        "number_of_parameters": trainable_parameter_count_from_config(config),
        "events": events.to_dict(),
        "delay_steps": events.delay_steps,
        "final_metrics": last,
        "artifacts": {
            "metrics": METRICS_FILENAME,
            "checkpoint_dir": display_path(paths.checkpoint_dir),
            "latest_checkpoint": display_path(paths.latest_checkpoint_path),
            "memorize_checkpoint": display_path(paths.memorize_checkpoint_path),
            "final_checkpoint": display_path(paths.final_checkpoint_path),
        },
    }


_PARAM_COUNTS: dict[tuple[int, int, int, int], int] = {}


def trainable_parameter_count_from_config(config: ProjectConfig) -> int:
    """Exact parameter count of the configured architecture (for manifests)."""

    m = config.model
    key = (m.d_model, m.n_heads, m.d_mlp, m.n_layers)
    if key not in _PARAM_COUNTS:
        model = Transformer(m, modulus=config.data.modulus)
        _PARAM_COUNTS[key] = trainable_parameter_count(model)
    return _PARAM_COUNTS[key]


def _save_latest_checkpoint(
    *,
    path: Path,
    step: int,
    status: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    events: EventState,
    history: list[dict[str, float | int]],
    rng_state: dict[str, Tensor],
    started_at: str,
    fingerprint: dict[str, Any],
) -> None:
    atomic_torch_save(
        path,
        {
            "format_version": FORMAT_VERSION,
            "step": step,
            "status": status,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "events": events.to_dict(),
            "history": history,
            "rng_state": rng_state,
            "started_at": started_at,
            "fingerprint": fingerprint,
        },
    )


def _save_model_checkpoint(
    path: Path,
    *,
    kind: str,
    step: int,
    model: nn.Module,
    fingerprint: dict[str, Any],
) -> None:
    """Save the M (memorisation) or F (final) checkpoint used by final-test."""

    atomic_torch_save(
        path,
        {
            "format_version": FORMAT_VERSION,
            "kind": kind,
            "step": step,
            "model_state_dict": model.state_dict(),
            "fingerprint": fingerprint,
        },
    )


@contextmanager
def graceful_interrupts(enabled: bool) -> Generator[dict[str, bool]]:
    """Turn the first Ctrl+C into a request to stop at the next checkpoint.

    We finish the remaining optimizer steps up to the next scheduled evaluation,
    save the checkpoint, and return a "paused" summary. A second Ctrl+C raises
    KeyboardInterrupt immediately; the previous checkpoint stays intact.
    """

    state = {"requested": False}
    if not enabled or threading.current_thread() is not threading.main_thread():
        yield state
        return
    previous = signal.getsignal(signal.SIGINT)

    def handler(signum: int, frame: Any) -> None:
        if state["requested"]:
            raise KeyboardInterrupt
        state["requested"] = True
        print(
            "\nPause requested: stopping safely at the next evaluation checkpoint "
            "(press Ctrl+C again to abort immediately).",
            flush=True,
        )

    signal.signal(signal.SIGINT, handler)
    try:
        yield state
    finally:
        signal.signal(signal.SIGINT, previous)


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------


def run_single(
    config: ProjectConfig,
    *,
    weight_decay: float,
    train_seed: int,
    device: torch.device | str,
    run_dir: Path,
    checkpoint_dir: Path,
    git: dict[str, Any] | None = None,
    code: str | None = None,
    pause_after_step: int | None = None,
    verbose: bool = True,
    handle_interrupt: bool = True,
) -> dict[str, Any]:
    """Train one run, or resume it from its latest checkpoint.

    ``pause_after_step`` is a test/development helper: after saving the
    checkpoint for that evaluation step, the function returns status "paused"
    without changing the fingerprint. Calling it again resumes the same run.
    """

    if float(weight_decay) not in config.training.weight_decays:
        raise ValueError(f"weight_decay {weight_decay} is not listed in the config")
    if int(train_seed) not in config.training.train_seeds:
        raise ValueError(f"train_seed {train_seed} is not listed in the config")
    device = torch.device(device)
    paths = paths_for_run(Path(run_dir), Path(checkpoint_dir))
    paths.run_dir.mkdir(parents=True, exist_ok=True)
    paths.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_split, validation_split, data_digest = load_training_validation(config.data)
    train_tokens = train_split.tokens.to(device)
    train_targets = train_split.targets.to(device)
    validation_tokens = validation_split.tokens.to(device)
    validation_targets = validation_split.targets.to(device)

    git_record = git if git is not None else git_info()
    code_record = code if code is not None else code_digest()
    fingerprint = run_fingerprint(
        config,
        weight_decay=float(weight_decay),
        train_seed=int(train_seed),
        device=device,
        data_digest=data_digest,
        git_revision=git_record.get("revision"),
        code=code_record,
    )

    def record_evaluation(step: int) -> dict[str, float | int]:
        train_loss, train_accuracy = evaluate(model, train_tokens, train_targets)
        validation_loss, validation_accuracy = evaluate(
            model, validation_tokens, validation_targets
        )
        row: dict[str, float | int] = {
            "step": int(step),
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "weight_norm": weight_norm(model),
        }
        history.append(row)
        update_events(
            events,
            step=step,
            eval_every=config.training.eval_every,
            train_accuracy=train_accuracy,
            validation_accuracy=validation_accuracy,
            config=config.training,
        )
        return row

    if paths.latest_checkpoint_path.exists():
        payload = torch.load(
            paths.latest_checkpoint_path, map_location="cpu", weights_only=False
        )
        _verify_fingerprint(
            payload.get("fingerprint"), fingerprint, paths.latest_checkpoint_path
        )
        model = Transformer(config.model, modulus=config.data.modulus).to(device)
        optimizer = build_optimizer(model, config, float(weight_decay))
        model.load_state_dict(payload["model_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        events = EventState.from_dict(payload["events"])
        history = list(payload["history"])
        step = int(payload["step"])
        started_at = str(payload.get("started_at", now_utc()))
        status = str(payload.get("status", "running"))
        _restore_rng_state(payload["rng_state"], device)
        # Re-write metrics from the checkpoint's state so the CSV cannot drift.
        atomic_write_text(paths.metrics_path, metrics_csv_text(history))
        if (
            events.memorize_step is not None
            and not paths.memorize_checkpoint_path.exists()
        ):
            raise CheckpointCorruptionError(
                f"memorization step {events.memorize_step} is recorded but "
                f"{paths.memorize_checkpoint_path} is missing"
            )
        if status == "completed" and not paths.final_checkpoint_path.exists():
            raise CheckpointCorruptionError(
                f"run is marked completed but {paths.final_checkpoint_path} is missing"
            )
        if status == "completed":
            # Re-write the manifest from checkpoint state. This repairs the
            # narrow crash window after the "completed" checkpoint is saved
            # but before the final manifest write.
            atomic_write_json(
                paths.manifest_path,
                _manifest_payload(
                    paths=paths,
                    config=config,
                    weight_decay=weight_decay,
                    train_seed=train_seed,
                    device=device,
                    fingerprint=fingerprint,
                    history=history,
                    events=events,
                    status="completed",
                    started_at=started_at,
                ),
            )
            if verbose:
                print(
                    f"[{paths.run_dir.name}] already completed at step {step}; skipping."
                )
            return _summary(paths.run_dir.name, "completed", history, events)
    else:
        if (
            paths.manifest_path.exists()
            or paths.final_checkpoint_path.exists()
            or paths.memorize_checkpoint_path.exists()
        ):
            raise CheckpointCorruptionError(
                f"{paths.run_dir.name} has artifacts but no latest checkpoint; "
                "refusing to overwrite. Remove the run directory manually if it is stale."
            )
        _seed_training(int(train_seed), device)
        model = Transformer(config.model, modulus=config.data.modulus).to(device)
        optimizer = build_optimizer(model, config, float(weight_decay))
        events = EventState()
        history = []
        step = 0
        started_at = now_utc()
        status = "running"
        record_evaluation(0)
        if events.memorize_step == 0:
            _save_model_checkpoint(
                paths.memorize_checkpoint_path,
                kind="memorize",
                step=0,
                model=model,
                fingerprint=fingerprint,
            )
        _save_latest_checkpoint(
            path=paths.latest_checkpoint_path,
            step=step,
            status="running",
            model=model,
            optimizer=optimizer,
            events=events,
            history=history,
            rng_state=_capture_rng_state(device),
            started_at=started_at,
            fingerprint=fingerprint,
        )
        atomic_write_text(paths.metrics_path, metrics_csv_text(history))
        atomic_write_json(
            paths.manifest_path,
            _manifest_payload(
                paths=paths,
                config=config,
                weight_decay=weight_decay,
                train_seed=train_seed,
                device=device,
                fingerprint=fingerprint,
                history=history,
                events=events,
                status="running",
                started_at=started_at,
            ),
        )
        if verbose:
            row = history[-1]
            print(
                f"[{paths.run_dir.name}] initialized: step 0 | "
                f"train {row['train_accuracy']:.4f} | val {row['validation_accuracy']:.4f} | "
                f"params {trainable_parameter_count_from_config(config)}",
                flush=True,
            )

    max_steps = config.training.max_steps
    evaluation_every = config.training.eval_every

    def pause() -> dict[str, Any]:
        if verbose:
            print(
                f"[{paths.run_dir.name}] paused at step {step}; rerun the same "
                "command to resume from the latest checkpoint.",
                flush=True,
            )
        return _summary(paths.run_dir.name, "paused", history, events)

    with graceful_interrupts(handle_interrupt) as interrupt_state:
        while True:
            if (
                step >= max_steps
                or events.early_stop_streak >= config.training.early_stop_patience
            ):
                break
            if pause_after_step is not None and step >= pause_after_step:
                return pause()
            if interrupt_state["requested"]:
                return pause()

            model.train()
            for _ in range(evaluation_every):
                optimizer.zero_grad(set_to_none=True)
                logits = model(train_tokens)[:, -1, :]
                loss = F.cross_entropy(logits, train_targets)
                loss.backward()
                optimizer.step()
            step += evaluation_every

            row = record_evaluation(step)
            if events.memorize_step == step:
                _save_model_checkpoint(
                    paths.memorize_checkpoint_path,
                    kind="memorize",
                    step=step,
                    model=model,
                    fingerprint=fingerprint,
                )
            _save_latest_checkpoint(
                path=paths.latest_checkpoint_path,
                step=step,
                status="running",
                model=model,
                optimizer=optimizer,
                events=events,
                history=history,
                rng_state=_capture_rng_state(device),
                started_at=started_at,
                fingerprint=fingerprint,
            )
            atomic_write_text(paths.metrics_path, metrics_csv_text(history))

            if verbose:
                print(
                    f"[{paths.run_dir.name}] step {step:6d}/{max_steps} | "
                    f"train {row['train_accuracy']:.4f} | val {row['validation_accuracy']:.4f} | "
                    f"|w| {row['weight_norm']:.2f} | T_mem {events.memorize_step} | "
                    f"T_grok {events.grok_step}",
                    flush=True,
                )

            if interrupt_state["requested"]:
                return pause()

    # The loop only exits at the budget or after the validation early-stop streak.
    status = "completed"
    _save_model_checkpoint(
        paths.final_checkpoint_path,
        kind="final",
        step=step,
        model=model,
        fingerprint=fingerprint,
    )
    _save_latest_checkpoint(
        path=paths.latest_checkpoint_path,
        step=step,
        status="completed",
        model=model,
        optimizer=optimizer,
        events=events,
        history=history,
        rng_state=_capture_rng_state(device),
        started_at=started_at,
        fingerprint=fingerprint,
    )
    atomic_write_json(
        paths.manifest_path,
        _manifest_payload(
            paths=paths,
            config=config,
            weight_decay=weight_decay,
            train_seed=train_seed,
            device=device,
            fingerprint=fingerprint,
            history=history,
            events=events,
            status=status,
            started_at=started_at,
        ),
    )
    if verbose:
        print(
            f"[{paths.run_dir.name}] completed at step {step} | "
            f"T_mem={events.memorize_step} | T_grok={events.grok_step} | "
            f"delay={events.delay_steps}",
            flush=True,
        )
    return _summary(paths.run_dir.name, status, history, events)


def smoke_test(
    config: ProjectConfig,
    *,
    device_requested: str = "auto",
    steps: int = 3,
    seed: int = 0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run a few real-data optimizer steps to check the pipeline on a device.

    Nothing is written to disk and the test split is never loaded.
    """

    if steps < 1:
        raise ValueError("steps must be at least 1")
    device = resolve_device(device_requested)
    train_split, validation_split, data_digest = load_training_validation(config.data)
    train_tokens = train_split.tokens.to(device)
    train_targets = train_split.targets.to(device)
    validation_tokens = validation_split.tokens.to(device)
    validation_targets = validation_split.targets.to(device)
    _seed_training(seed, device)
    model = Transformer(config.model, modulus=config.data.modulus).to(device)
    optimizer = build_optimizer(model, config, 1.0)
    before_loss, before_accuracy = evaluate(
        model, validation_tokens, validation_targets
    )
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(train_tokens)[:, -1, :]
        loss = F.cross_entropy(logits, train_targets)
        loss.backward()
        optimizer.step()
    train_loss, train_accuracy = evaluate(model, train_tokens, train_targets)
    validation_loss, validation_accuracy = evaluate(
        model, validation_tokens, validation_targets
    )
    result = {
        "status": "ok",
        "device": str(device),
        "environment": environment_info(device),
        "parameters": trainable_parameter_count(model),
        "steps": steps,
        "seed": seed,
        "data_digest": data_digest,
        "before_validation_loss": before_loss,
        "before_validation_accuracy": before_accuracy,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
        "weight_norm": weight_norm(model),
    }
    if not all(
        math.isfinite(float(value))
        for value in (train_loss, train_accuracy, validation_loss, validation_accuracy)
    ):
        raise RuntimeError(f"smoke test produced a non-finite metric: {result}")
    if verbose:
        print(
            f"smoke OK | device={device} | params={result['parameters']} | "
            f"steps={steps} | train_loss {train_loss:.4f} | val_loss {validation_loss:.4f} | "
            f"val_acc {validation_accuracy:.4f}",
            flush=True,
        )
    return result
