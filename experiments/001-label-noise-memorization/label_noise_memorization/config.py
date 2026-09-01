"""Typed configuration and strict TOML loading for experiment runs."""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from label_noise_memorization.device import DevicePreference

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / ".data"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "results" / "debug"

FASHION_MNIST_TRAINING_SIZE = 60_000
TRAIN_SIZE = 50_000
VALIDATION_SIZE = 10_000
TEST_SIZE = 10_000
NUM_CLASSES = 10
PRIMARY_NOISE_RATIOS = (0.0, 0.1, 0.2, 0.4)

RunKind = Literal["development", "formal"]
OptimizerName = Literal["adam"]


class ConfigurationError(ValueError):
    """Raised when a TOML experiment configuration has an invalid schema."""


def _default_data_root() -> Path:
    return DEFAULT_DATA_ROOT


def _default_output_root() -> Path:
    return DEFAULT_OUTPUT_ROOT


@dataclass(frozen=True, slots=True)
class DataConfig:
    """Inputs that determine the dataset split and fixed label corruption."""

    data_root: Path = field(default_factory=_default_data_root)
    data_seed: int = 2025
    noise_ratio: float = 0.0
    download: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_root", Path(self.data_root))

        if isinstance(self.data_seed, bool) or not isinstance(self.data_seed, int):
            raise TypeError("data_seed must be an integer")
        if self.data_seed < 0:
            raise ValueError("data_seed must be non-negative")

        if isinstance(self.noise_ratio, bool) or not isinstance(
            self.noise_ratio, (int, float)
        ):
            raise TypeError("noise_ratio must be a number")
        noise_ratio = float(self.noise_ratio)
        object.__setattr__(self, "noise_ratio", noise_ratio)
        if noise_ratio not in PRIMARY_NOISE_RATIOS:
            raise ValueError(
                f"noise_ratio must be one of {PRIMARY_NOISE_RATIOS}, got {noise_ratio}"
            )
        if not isinstance(self.download, bool):
            raise TypeError("download must be a boolean")


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Identity of the fixed primary model."""

    name: str = "small_cnn"

    def __post_init__(self) -> None:
        if self.name != "small_cnn":
            raise ValueError("the primary experiment model must be small_cnn")


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Training randomness and DataLoader behavior.

    ``train_seed`` is intentionally separate from ``DataConfig.data_seed`` so
    model initialization and sample order can vary without changing the split
    or corrupted labels.
    """

    train_seed: int = 0
    epochs: int = 5
    batch_size: int = 128
    num_workers: int = 0
    pin_memory: bool = False
    device: DevicePreference = "auto"

    def __post_init__(self) -> None:
        if isinstance(self.train_seed, bool) or not isinstance(self.train_seed, int):
            raise TypeError("train_seed must be an integer")
        if self.train_seed < 0:
            raise ValueError("train_seed must be non-negative")
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int):
            raise TypeError("epochs must be an integer")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int):
            raise TypeError("batch_size must be an integer")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if isinstance(self.num_workers, bool) or not isinstance(self.num_workers, int):
            raise TypeError("num_workers must be an integer")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        if not isinstance(self.pin_memory, bool):
            raise TypeError("pin_memory must be a boolean")
        if self.device not in ("auto", "cpu", "xpu"):
            raise ValueError("device must be auto, cpu, or xpu")


@dataclass(frozen=True, slots=True)
class OptimizationConfig:
    """The fixed optimizer family and its controlled learning rate."""

    name: OptimizerName = "adam"
    learning_rate: float = 0.001

    def __post_init__(self) -> None:
        if self.name != "adam":
            raise ValueError("the development optimizer must be adam")
        if isinstance(self.learning_rate, bool) or not isinstance(
            self.learning_rate, (int, float)
        ):
            raise TypeError("learning_rate must be a number")
        learning_rate = float(self.learning_rate)
        object.__setattr__(self, "learning_rate", learning_rate)
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")


@dataclass(frozen=True, slots=True)
class OutputConfig:
    """Location for generated development or formal run artifacts."""

    root: Path = field(default_factory=_default_output_root)

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Fully resolved configuration for one development or formal run."""

    run_kind: RunKind
    data: DataConfig
    model: ModelConfig
    train: TrainConfig
    optimization: OptimizationConfig
    output: OutputConfig

    def __post_init__(self) -> None:
        if self.run_kind not in ("development", "formal"):
            raise ValueError("run_kind must be development or formal")


_EXPECTED_KEYS = {
    "experiment": {"run_kind"},
    "data": {"root", "data_seed", "noise_ratio", "download"},
    "model": {"name"},
    "loader": {"batch_size", "num_workers", "pin_memory"},
    "training": {"train_seed", "epochs"},
    "optimization": {"name", "learning_rate"},
    "runtime": {"device"},
    "output": {"root"},
}


def _validate_schema(raw: dict[str, Any]) -> None:
    expected_sections = set(_EXPECTED_KEYS)
    sections = set(raw)
    missing_sections = expected_sections - sections
    unknown_sections = sections - expected_sections
    if missing_sections:
        raise ConfigurationError(f"missing TOML sections: {sorted(missing_sections)}")
    if unknown_sections:
        raise ConfigurationError(f"unknown TOML sections: {sorted(unknown_sections)}")

    for section_name, expected_keys in _EXPECTED_KEYS.items():
        section = raw[section_name]
        if not isinstance(section, dict):
            raise ConfigurationError(f"TOML section [{section_name}] must be a table")

        keys = set(section)
        missing_keys = expected_keys - keys
        unknown_keys = keys - expected_keys
        if missing_keys:
            raise ConfigurationError(
                f"missing keys in [{section_name}]: {sorted(missing_keys)}"
            )
        if unknown_keys:
            raise ConfigurationError(
                f"unknown keys in [{section_name}]: {sorted(unknown_keys)}"
            )


def load_experiment_config(path: Path | str) -> ExperimentConfig:
    """Load one strictly validated run configuration from TOML."""

    config_path = Path(path)
    with config_path.open("rb") as file:
        raw = tomllib.load(file)

    _validate_schema(raw)

    experiment_table = raw["experiment"]
    data_table = raw["data"]
    model_table = raw["model"]
    loader_table = raw["loader"]
    training_table = raw["training"]
    optimization_table = raw["optimization"]
    runtime_table = raw["runtime"]
    output_table = raw["output"]

    data_root_value = data_table["root"]
    if not isinstance(data_root_value, str):
        raise ConfigurationError("[data].root must be a string path")
    data_root = Path(data_root_value)
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root

    output_root_value = output_table["root"]
    if not isinstance(output_root_value, str):
        raise ConfigurationError("[output].root must be a string path")
    output_root = Path(output_root_value)
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root

    return ExperimentConfig(
        run_kind=experiment_table["run_kind"],
        data=DataConfig(
            data_root=data_root,
            data_seed=data_table["data_seed"],
            noise_ratio=data_table["noise_ratio"],
            download=data_table["download"],
        ),
        model=ModelConfig(name=model_table["name"]),
        train=TrainConfig(
            train_seed=training_table["train_seed"],
            epochs=training_table["epochs"],
            batch_size=loader_table["batch_size"],
            num_workers=loader_table["num_workers"],
            pin_memory=loader_table["pin_memory"],
            device=runtime_table["device"],
        ),
        optimization=OptimizationConfig(
            name=optimization_table["name"],
            learning_rate=optimization_table["learning_rate"],
        ),
        output=OutputConfig(root=output_root),
    )
