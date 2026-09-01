"""Typer command-line interface for development experiment workflows."""

from dataclasses import replace
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from label_noise_memorization.config import (
    PROJECT_ROOT,
    ExperimentConfig,
    load_experiment_config,
)
from label_noise_memorization.data import download_fashion_mnist
from label_noise_memorization.device import DevicePreference
from label_noise_memorization.metrics import EpochMetrics
from label_noise_memorization.train import run_training, run_training_smoke

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "development.toml"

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


def _load_config(path: Path, device: DeviceOption | None) -> ExperimentConfig:
    config = load_experiment_config(path)
    if device is None:
        return config

    preference = _DEVICE_PREFERENCES[device]
    return replace(
        config,
        train=replace(config.train, device=preference),
    )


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


def _show_epoch(metrics: EpochMetrics) -> None:
    typer.echo(
        f"epoch={metrics.epoch:03d} "
        f"train_loss={metrics.training_loss:.4f} "
        f"clean_acc={metrics.clean_training_accuracy:.4f} "
        f"original_acc={metrics.corrupted_original_accuracy:.4f} "
        f"noisy_acc={metrics.corrupted_noisy_accuracy:.4f} "
        f"val_loss={metrics.validation_loss:.4f} "
        f"val_acc={metrics.validation_accuracy:.4f}"
    )
