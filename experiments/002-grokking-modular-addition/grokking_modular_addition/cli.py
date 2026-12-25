"""Typer command-line interface for Experiment 002.

Every parameter that affects training lives in the TOML configuration files;
the CLI only chooses a command, a config file, and (optionally) a device.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer

from .analysis import AnalysisError, analyze_batch
from .config import (
    ConfigError,
    load_config,
    validate_protocol,
)
from .final_test import FinalTestError, final_test
from .formal import BatchError, run_batch
from .train import CheckpointError, smoke_test

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help=(
        "Experiment 002 — grokking on modular addition. "
        "Paths in configs are resolved from the experiment root; run this "
        "command from the experiment directory."
    ),
)


def _fail(error: Exception) -> None:
    typer.echo(f"error: {error}", err=True)
    raise typer.Exit(code=1)


def _print_overview(result: dict[str, Any]) -> None:
    typer.echo(f"batch status: {result['status']}")
    typer.echo(f"batch directory: {result['batch_dir']}")
    typer.echo(
        "run_id              status     steps   T_mem    T_grok   delay   final_val"
    )
    for run in result.get("runs", []):
        events = run.get("events") or {}
        final = run.get("final_metrics") or {}
        memorize = events.get("memorize_step")
        grok = events.get("grok_step")
        delay = run.get("delay_steps")
        final_val = final.get("validation_accuracy")
        typer.echo(
            f"{run['run_id']:<19} {run['status']:<10} "
            f"{run.get('steps_completed', 0):>6} "
            f"{'—' if memorize is None else memorize:>7} "
            f"{'—' if grok is None else grok:>8} "
            f"{'—' if delay is None else delay:>6} "
            f"{'—' if final_val is None else f'{final_val:.4f}':>9}"
        )


@app.command()
def smoke(
    config: Annotated[
        Path,
        typer.Option(
            "--config", "-c", help="TOML configuration file (pilot config is fine)."
        ),
    ] = Path("configs/pilot.toml"),
    device: Annotated[
        str | None,
        typer.Option("--device", help="auto, xpu, or cpu; overrides runtime.device."),
    ] = None,
    steps: Annotated[
        int,
        typer.Option(
            "--steps", min=1, help="Number of real-data optimizer steps to run."
        ),
    ] = 3,
) -> None:
    """Run a few real-data steps on CPU/XPU without writing any artifacts."""

    try:
        project_config = load_config(config)
        result = smoke_test(
            project_config,
            device_requested=device or project_config.runtime.device,
            steps=steps,
        )
        typer.echo(json.dumps(result, indent=2, ensure_ascii=False))
    except (ConfigError, RuntimeError, ValueError) as error:
        _fail(error)


@app.command()
def pilot(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Pilot TOML configuration."),
    ] = Path("configs/pilot.toml"),
    device: Annotated[
        str | None,
        typer.Option("--device", help="auto, xpu, or cpu; overrides runtime.device."),
    ] = None,
) -> None:
    """Run (or resume) the single pilot run with validation-only decisions."""

    try:
        project_config = load_config(config)
        if project_config.experiment.kind != "pilot":
            raise ConfigError("the pilot command needs a config with kind = 'pilot'")
        validate_protocol(project_config)
        result = run_batch(
            project_config,
            device_requested=device or project_config.runtime.device,
            require_clean_worktree=False,
            verbose=True,
        )
        _print_overview(result)
    except (
        ConfigError,
        BatchError,
        CheckpointError,
        RuntimeError,
        ValueError,
    ) as error:
        _fail(error)


@app.command()
def formal(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Formal TOML configuration."),
    ] = Path("configs/formal.toml"),
    device: Annotated[
        str | None,
        typer.Option("--device", help="auto, xpu, or cpu; overrides runtime.device."),
    ] = None,
) -> None:
    """Run (or resume) the frozen 2x3 formal matrix from a clean Git worktree."""

    try:
        project_config = load_config(config)
        if project_config.experiment.kind != "formal":
            raise ConfigError("the formal command needs a config with kind = 'formal'")
        validate_protocol(project_config)
        result = run_batch(
            project_config,
            device_requested=device or project_config.runtime.device,
            require_clean_worktree=True,
            verbose=True,
        )
        _print_overview(result)
    except (
        ConfigError,
        BatchError,
        CheckpointError,
        RuntimeError,
        ValueError,
    ) as error:
        _fail(error)


@app.command("final-test")
def final_test_command(
    batch_dir: Annotated[
        Path,
        typer.Option("--batch-dir", help="Completed formal batch directory."),
    ],
    device: Annotated[
        str | None,
        typer.Option(
            "--device",
            help="Device override; default is the device recorded by the batch.",
        ),
    ] = None,
) -> None:
    """Evaluate every M/F checkpoint once on the test split, then refuse repeats."""

    try:
        result = final_test(
            batch_dir,
            device_requested=device,
            require_clean_worktree=True,
            verbose=True,
        )
        typer.echo(f"Wrote {result['test_metrics']} and {result['test_manifest']}")
    except (
        FinalTestError,
        CheckpointError,
        ConfigError,
        RuntimeError,
        ValueError,
    ) as error:
        _fail(error)


@app.command()
def analyze(
    batch_dir: Annotated[
        Path,
        typer.Option("--batch-dir", help="Formal batch directory after final-test."),
    ],
) -> None:
    """Regenerate summary tables and figures from committed artifacts."""

    try:
        result = analyze_batch(batch_dir)
        typer.echo(f"Analysis directory: {result['analysis_dir']}")
        typer.echo(f"Summary: {result['summary_markdown']}")
    except (AnalysisError, FileNotFoundError, KeyError, ValueError) as error:
        _fail(error)
