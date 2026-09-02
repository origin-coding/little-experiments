"""Typer command-line interface for experiment workflows."""

from dataclasses import replace
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from label_noise_memorization.analysis import generate_formal_analysis
from label_noise_memorization.config import (
    PROJECT_ROOT,
    ExperimentConfig,
    FormalPlanConfig,
    load_experiment_config,
    load_formal_plan_config,
)
from label_noise_memorization.data import download_fashion_mnist
from label_noise_memorization.device import DevicePreference
from label_noise_memorization.final_test import FinalTestMetrics, run_final_test
from label_noise_memorization.formal import run_formal_batch
from label_noise_memorization.metrics import EpochMetrics
from label_noise_memorization.train import run_training, run_training_smoke

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "development.toml"
DEFAULT_FORMAL_CONFIG_PATH = PROJECT_ROOT / "configs" / "formal.toml"

app = typer.Typer(
    no_args_is_help=True,
    help="Run the label-noise memorization experiment.",
)


class DeviceOption(StrEnum):
    AUTO = "auto"
    CPU = "cpu"
    XPU = "xpu"


_DEVICE_PREFERENCES: dict[DeviceOption, DevicePreference] = {
    DeviceOption.AUTO: "auto",
    DeviceOption.CPU: "cpu",
    DeviceOption.XPU: "xpu",
}


ConfigPath = Annotated[
    Path,
    typer.Option("--config", "-c", help="Path to a TOML run configuration."),
]
DeviceOverride = Annotated[
    DeviceOption | None,
    typer.Option(help="Override the configured runtime device."),
]
BatchPath = Annotated[
    Path,
    typer.Option("--batch", help="Completed formal batch directory."),
]


def _load_config(path: Path, device: DeviceOption | None) -> ExperimentConfig:
    config = load_experiment_config(path)
    if device is None:
        return config

    preference = _DEVICE_PREFERENCES[device]
    return replace(
        config,
        train=replace(config.train, device=preference),
    )


def _load_formal_plan(path: Path, device: DeviceOption | None) -> FormalPlanConfig:
    plan = load_formal_plan_config(path)
    if device is None:
        return plan
    return replace(plan, device=_DEVICE_PREFERENCES[device])


@app.command("prepare-data")
def prepare_data(config: ConfigPath = DEFAULT_CONFIG_PATH) -> None:
    """Download the untouched Fashion-MNIST files."""

    experiment = load_experiment_config(config)
    download_fashion_mnist(experiment.data.data_root)
    typer.echo(f"Fashion-MNIST is ready at {experiment.data.data_root}")


@app.command()
def smoke(
    config: ConfigPath = DEFAULT_CONFIG_PATH,
    device: DeviceOverride = None,
) -> None:
    """Run one real-data optimization step without saving results."""

    result = run_training_smoke(_load_config(config, device))
    typer.echo(
        f"Smoke test passed: device={result.device}, "
        f"batch_size={result.batch_size}, loss={result.loss:.6f}"
    )


@app.command()
def train(
    config: ConfigPath = DEFAULT_CONFIG_PATH,
    device: DeviceOverride = None,
) -> None:
    """Run all configured epochs using training and validation data only."""

    experiment = _load_config(config, device)
    result = run_training(experiment, on_epoch_end=_show_epoch)
    typer.echo(f"Run artifacts written to {result.run_directory}")


@app.command("formal")
def formal_run(
    config: ConfigPath = DEFAULT_FORMAL_CONFIG_PATH,
    device: DeviceOverride = None,
) -> None:
    """Run the locked four-ratio by three-seed formal comparison."""

    result = run_formal_batch(
        _load_formal_plan(config, device),
        on_run_start=_show_formal_run_start,
        on_epoch_end=_show_formal_epoch,
    )
    typer.echo(f"Formal batch written to {result.batch_directory}")


@app.command("final-test")
def final_test(
    batch: BatchPath,
    device: DeviceOverride = None,
) -> None:
    """Evaluate all validation-selected checkpoints on the official test set once."""

    preference = "auto" if device is None else _DEVICE_PREFERENCES[device]
    result = run_final_test(
        batch,
        device_preference=preference,
        on_checkpoint_end=_show_final_test_checkpoint,
    )
    typer.echo(f"Final test artifacts written to {result.batch_directory}")


@app.command()
def analyze(batch: BatchPath) -> None:
    """Aggregate the completed formal batch and generate final figures."""

    result = generate_formal_analysis(batch)
    typer.echo(f"Formal analysis written to {result.analysis_directory}")


def _show_epoch(metrics: EpochMetrics) -> None:
    typer.echo(_format_epoch(metrics))


def _show_formal_run_start(
    run_index: int,
    total_runs: int,
    config: ExperimentConfig,
) -> None:
    typer.echo(
        f"Starting run {run_index:02d}/{total_runs:02d}: "
        f"noise={config.data.noise_ratio:.1f}, seed={config.train.train_seed}"
    )


def _show_formal_epoch(
    run_index: int,
    total_runs: int,
    config: ExperimentConfig,
    metrics: EpochMetrics,
) -> None:
    typer.echo(
        f"[{run_index:02d}/{total_runs:02d}] "
        f"noise={config.data.noise_ratio:.1f} "
        f"seed={config.train.train_seed} "
        f"{_format_epoch(metrics)}"
    )


def _show_final_test_checkpoint(
    run_index: int,
    total_runs: int,
    metrics: FinalTestMetrics,
) -> None:
    typer.echo(
        f"[{run_index:02d}/{total_runs:02d}] "
        f"noise={metrics.noise_ratio:.1f} "
        f"seed={metrics.train_seed} "
        f"checkpoint_epoch={metrics.checkpoint_epoch:03d} "
        f"test_loss={metrics.test_loss:.4f} "
        f"test_acc={metrics.test_accuracy:.4f}"
    )


def _format_epoch(metrics: EpochMetrics) -> str:
    return (
        f"epoch={metrics.epoch:03d} "
        f"train_loss={metrics.training_loss:.4f} "
        f"clean_acc={metrics.clean_training_accuracy:.4f} "
        f"original_acc={metrics.corrupted_original_accuracy:.4f} "
        f"noisy_acc={metrics.corrupted_noisy_accuracy:.4f} "
        f"val_loss={metrics.validation_loss:.4f} "
        f"val_acc={metrics.validation_accuracy:.4f}"
    )
