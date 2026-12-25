"""Typed configuration for Experiment 002.

The TOML files in ``configs/`` are the human-editable entry point. This module
parses them, validates the frozen protocol, and produces stable fingerprints
used by checkpoints and run manifests.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]


class ConfigError(ValueError):
    """Raised when a configuration file is malformed or violates the protocol."""


@dataclass(frozen=True)
class ExperimentConfig:
    kind: str
    output_root: Path
    checkpoint_root: Path


@dataclass(frozen=True)
class DataConfig:
    root: Path
    modulus: int
    data_seed: int
    train_file: str
    validation_file: str
    test_file: str
    manifest_file: str


@dataclass(frozen=True)
class ModelConfig:
    d_model: int
    n_heads: int
    d_mlp: int
    n_layers: int
    dropout: float
    max_seq_len: int


@dataclass(frozen=True)
class OptimizationConfig:
    optimizer: str
    learning_rate: float
    betas: tuple[float, float]
    eps: float


@dataclass(frozen=True)
class TrainingConfig:
    train_seeds: tuple[int, ...]
    weight_decays: tuple[float, ...]
    max_steps: int
    eval_every: int
    memorize_threshold: float
    grok_threshold: float
    grok_consecutive_evals: int
    early_stop_threshold: float
    early_stop_patience: int


@dataclass(frozen=True)
class RuntimeConfig:
    device: str


@dataclass(frozen=True)
class ProjectConfig:
    experiment: ExperimentConfig
    data: DataConfig
    model: ModelConfig
    optimization: OptimizationConfig
    training: TrainingConfig
    runtime: RuntimeConfig


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name)
    if not isinstance(value, dict):
        raise ConfigError(f"missing or invalid [{name}] section")
    return value


def _check_keys(section: dict[str, Any], name: str, keys: tuple[str, ...]) -> None:
    unknown = sorted(set(section) - set(keys))
    missing = sorted(set(keys) - set(section))
    if unknown or missing:
        details = []
        if missing:
            details.append(f"missing keys: {missing}")
        if unknown:
            details.append(f"unknown keys: {unknown}")
        raise ConfigError(f"[{name}] " + "; ".join(details))


def _string(section: dict[str, Any], key: str, where: str) -> str:
    value = section.get(key)
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{where}.{key} must be a non-empty string")
    return value


def _integer(section: dict[str, Any], key: str, where: str) -> int:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where}.{key} must be an integer")
    return value


def _number(section: dict[str, Any], key: str, where: str) -> float:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where}.{key} must be a number")
    return float(value)


def _int_list(section: dict[str, Any], key: str, where: str) -> tuple[int, ...]:
    value = section.get(key)
    if not isinstance(value, list) or any(
        isinstance(item, bool) or not isinstance(item, int) for item in value
    ):
        raise ConfigError(f"{where}.{key} must be a list of integers")
    return tuple(value)


def _float_list(section: dict[str, Any], key: str, where: str) -> tuple[float, ...]:
    value = section.get(key)
    if not isinstance(value, list) or any(
        isinstance(item, bool) or not isinstance(item, (int, float)) for item in value
    ):
        raise ConfigError(f"{where}.{key} must be a list of numbers")
    return tuple(float(item) for item in value)


def _float_pair(section: dict[str, Any], key: str, where: str) -> tuple[float, float]:
    values = _float_list(section, key, where)
    if len(values) != 2:
        raise ConfigError(f"{where}.{key} must contain exactly two numbers")
    return values[0], values[1]


def _path(section: dict[str, Any], key: str, where: str) -> Path:
    text = _string(section, key, where)
    path = Path(text)
    if not path.is_absolute():
        path = EXPERIMENT_DIR / path
    return path.resolve()


def _path_text(path: Path) -> str:
    """Store project paths relative to the experiment root when possible."""

    resolved = path.resolve()
    try:
        return resolved.relative_to(EXPERIMENT_DIR).as_posix()
    except ValueError:
        return resolved.as_posix()


def _config_from_mapping(raw: dict[str, Any]) -> ProjectConfig:
    exp = _section(raw, "experiment")
    data = _section(raw, "data")
    model = _section(raw, "model")
    opt = _section(raw, "optimization")
    training = _section(raw, "training")
    runtime = _section(raw, "runtime")

    _check_keys(exp, "experiment", ("kind", "output_root", "checkpoint_root"))
    _check_keys(
        data,
        "data",
        (
            "root",
            "modulus",
            "data_seed",
            "train_file",
            "validation_file",
            "test_file",
            "manifest_file",
        ),
    )
    _check_keys(
        model,
        "model",
        ("d_model", "n_heads", "d_mlp", "n_layers", "dropout", "max_seq_len"),
    )
    _check_keys(opt, "optimization", ("optimizer", "learning_rate", "betas", "eps"))
    _check_keys(
        training,
        "training",
        (
            "train_seeds",
            "weight_decays",
            "max_steps",
            "eval_every",
            "memorize_threshold",
            "grok_threshold",
            "grok_consecutive_evals",
            "early_stop_threshold",
            "early_stop_patience",
        ),
    )
    _check_keys(runtime, "runtime", ("device",))

    config = ProjectConfig(
        experiment=ExperimentConfig(
            kind=_string(exp, "kind", "experiment"),
            output_root=_path(exp, "output_root", "experiment"),
            checkpoint_root=_path(exp, "checkpoint_root", "experiment"),
        ),
        data=DataConfig(
            root=_path(data, "root", "data"),
            modulus=_integer(data, "modulus", "data"),
            data_seed=_integer(data, "data_seed", "data"),
            train_file=_string(data, "train_file", "data"),
            validation_file=_string(data, "validation_file", "data"),
            test_file=_string(data, "test_file", "data"),
            manifest_file=_string(data, "manifest_file", "data"),
        ),
        model=ModelConfig(
            d_model=_integer(model, "d_model", "model"),
            n_heads=_integer(model, "n_heads", "model"),
            d_mlp=_integer(model, "d_mlp", "model"),
            n_layers=_integer(model, "n_layers", "model"),
            dropout=_number(model, "dropout", "model"),
            max_seq_len=_integer(model, "max_seq_len", "model"),
        ),
        optimization=OptimizationConfig(
            optimizer=_string(opt, "optimizer", "optimization"),
            learning_rate=_number(opt, "learning_rate", "optimization"),
            betas=_float_pair(opt, "betas", "optimization"),
            eps=_number(opt, "eps", "optimization"),
        ),
        training=TrainingConfig(
            train_seeds=_int_list(training, "train_seeds", "training"),
            weight_decays=_float_list(training, "weight_decays", "training"),
            max_steps=_integer(training, "max_steps", "training"),
            eval_every=_integer(training, "eval_every", "training"),
            memorize_threshold=_number(training, "memorize_threshold", "training"),
            grok_threshold=_number(training, "grok_threshold", "training"),
            grok_consecutive_evals=_integer(
                training, "grok_consecutive_evals", "training"
            ),
            early_stop_threshold=_number(training, "early_stop_threshold", "training"),
            early_stop_patience=_integer(training, "early_stop_patience", "training"),
        ),
        runtime=RuntimeConfig(device=_string(runtime, "device", "runtime")),
    )
    _validate_basic(config)
    return config


def _validate_basic(config: ProjectConfig) -> None:
    exp = config.experiment
    data = config.data
    model = config.model
    opt = config.optimization
    training = config.training

    if exp.kind not in ("pilot", "formal"):
        raise ConfigError("experiment.kind must be 'pilot' or 'formal'")
    if exp.output_root == exp.checkpoint_root:
        raise ConfigError("output_root and checkpoint_root must be different")
    if data.modulus <= 1:
        raise ConfigError("data.modulus must be greater than 1")
    if data.data_seed < 0:
        raise ConfigError("data.data_seed must be non-negative")
    if model.d_model <= 0 or model.d_mlp <= 0 or model.n_layers <= 0:
        raise ConfigError("model widths and depth must be positive")
    if model.n_heads <= 0 or model.d_model % model.n_heads != 0:
        raise ConfigError("model.d_model must be divisible by model.n_heads")
    if model.dropout != 0.0:
        raise ConfigError("model.dropout is frozen at 0.0 and is not implemented")
    if model.max_seq_len <= 0:
        raise ConfigError("model.max_seq_len must be positive")
    if opt.optimizer.lower() != "adamw":
        raise ConfigError("optimization.optimizer must be 'adamw'")
    if opt.learning_rate <= 0 or opt.eps <= 0:
        raise ConfigError("optimization learning_rate and eps must be positive")
    if any(not (0.0 <= beta < 1.0) for beta in opt.betas):
        raise ConfigError("optimization.betas must each lie in [0, 1)")
    if not training.train_seeds:
        raise ConfigError("training.train_seeds must not be empty")
    if len(set(training.train_seeds)) != len(training.train_seeds):
        raise ConfigError("training.train_seeds must not contain duplicates")
    if not training.weight_decays:
        raise ConfigError("training.weight_decays must not be empty")
    if len(set(training.weight_decays)) != len(training.weight_decays):
        raise ConfigError("training.weight_decays must not contain duplicates")
    if any(value < 0.0 for value in training.weight_decays):
        raise ConfigError("training.weight_decays must be non-negative")
    if training.max_steps <= 0 or training.eval_every <= 0:
        raise ConfigError("training.max_steps and training.eval_every must be positive")
    if training.max_steps % training.eval_every != 0:
        raise ConfigError("training.max_steps must be divisible by training.eval_every")
    for key in ("memorize_threshold", "grok_threshold", "early_stop_threshold"):
        if not 0.0 <= getattr(training, key) <= 1.0:
            raise ConfigError(f"training.{key} must lie in [0, 1]")
    if training.grok_consecutive_evals < 1:
        raise ConfigError("training.grok_consecutive_evals must be at least 1")
    if training.early_stop_patience < 1:
        raise ConfigError("training.early_stop_patience must be at least 1")
    if config.runtime.device not in ("auto", "xpu", "cpu"):
        raise ConfigError("runtime.device must be one of: auto, xpu, cpu")


def load_config(path: str | Path) -> ProjectConfig:
    """Read and validate a TOML configuration file."""

    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path
    try:
        raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ConfigError(f"configuration file not found: {config_path}") from error
    return _config_from_mapping(raw)


def config_to_dict(config: ProjectConfig) -> dict[str, Any]:
    """Return a JSON-serialisable representation with project-relative paths."""

    exp = config.experiment
    data = config.data
    model = config.model
    opt = config.optimization
    training = config.training
    return {
        "experiment": {
            "kind": exp.kind,
            "output_root": _path_text(exp.output_root),
            "checkpoint_root": _path_text(exp.checkpoint_root),
        },
        "data": {
            "root": _path_text(data.root),
            "modulus": data.modulus,
            "data_seed": data.data_seed,
            "train_file": data.train_file,
            "validation_file": data.validation_file,
            "test_file": data.test_file,
            "manifest_file": data.manifest_file,
        },
        "model": {
            "d_model": model.d_model,
            "n_heads": model.n_heads,
            "d_mlp": model.d_mlp,
            "n_layers": model.n_layers,
            "dropout": model.dropout,
            "max_seq_len": model.max_seq_len,
        },
        "optimization": {
            "optimizer": opt.optimizer,
            "learning_rate": opt.learning_rate,
            "betas": list(opt.betas),
            "eps": opt.eps,
        },
        "training": {
            "train_seeds": list(training.train_seeds),
            "weight_decays": list(training.weight_decays),
            "max_steps": training.max_steps,
            "eval_every": training.eval_every,
            "memorize_threshold": training.memorize_threshold,
            "grok_threshold": training.grok_threshold,
            "grok_consecutive_evals": training.grok_consecutive_evals,
            "early_stop_threshold": training.early_stop_threshold,
            "early_stop_patience": training.early_stop_patience,
        },
        "runtime": {"device": config.runtime.device},
    }


def config_from_dict(raw: dict[str, Any]) -> ProjectConfig:
    """Rebuild a ProjectConfig from a manifest's JSON representation."""

    return _config_from_mapping(raw)


def config_fingerprint(config: ProjectConfig, resolved_device: str) -> str:
    """Hash everything that affects training results, plus the actual device."""

    payload = config_to_dict(config)
    payload_from_training = {
        "kind": payload["experiment"]["kind"],
        "data": payload["data"],
        "model": payload["model"],
        "optimization": payload["optimization"],
        "training": payload["training"],
        "runtime": {"device": resolved_device},
    }
    encoded = json.dumps(
        payload_from_training, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_protocol(config: ProjectConfig) -> None:
    """Enforce the frozen protocol values.

    Output/checkpoint roots and ``runtime.device`` are intentionally left free:
    they locate artifacts or pick the actual compute device. Everything that can
    change the scientific result is checked against protocol version 1.0.
    """

    checks: list[tuple[str, Any, Any]] = [
        ("data.modulus", config.data.modulus, 97),
        ("data.data_seed", config.data.data_seed, 2025),
        ("data.train_file", config.data.train_file, "train.csv"),
        ("data.validation_file", config.data.validation_file, "validation.csv"),
        ("data.test_file", config.data.test_file, "test.csv"),
        ("data.manifest_file", config.data.manifest_file, "manifest.json"),
        ("model.d_model", config.model.d_model, 128),
        ("model.n_heads", config.model.n_heads, 4),
        ("model.d_mlp", config.model.d_mlp, 512),
        ("model.n_layers", config.model.n_layers, 1),
        ("model.dropout", config.model.dropout, 0.0),
        ("model.max_seq_len", config.model.max_seq_len, 3),
        ("optimization.optimizer", config.optimization.optimizer, "adamw"),
        ("optimization.learning_rate", config.optimization.learning_rate, 0.001),
        ("optimization.betas", config.optimization.betas, (0.9, 0.98)),
        ("optimization.eps", config.optimization.eps, 1e-8),
        ("training.eval_every", config.training.eval_every, 100),
        ("training.memorize_threshold", config.training.memorize_threshold, 0.999),
        ("training.grok_threshold", config.training.grok_threshold, 0.99),
        (
            "training.grok_consecutive_evals",
            config.training.grok_consecutive_evals,
            2,
        ),
        (
            "training.early_stop_threshold",
            config.training.early_stop_threshold,
            0.999,
        ),
        ("training.early_stop_patience", config.training.early_stop_patience, 5),
    ]
    if config.experiment.kind == "pilot":
        checks += [
            ("training.train_seeds", config.training.train_seeds, (100,)),
            ("training.weight_decays", config.training.weight_decays, (1.0,)),
            ("training.max_steps", config.training.max_steps, 10_000),
        ]
    elif config.experiment.kind == "formal":
        checks += [
            ("training.train_seeds", config.training.train_seeds, (0, 1, 2)),
            ("training.weight_decays", config.training.weight_decays, (0.0, 1.0)),
            ("training.max_steps", config.training.max_steps, 25_000),
        ]

    mismatches = [
        f"{name}: configured {actual!r}, frozen {expected!r}"
        for name, actual, expected in checks
        if actual != expected
    ]
    if mismatches:
        raise ConfigError(
            "configuration differs from frozen protocol v1.0: "
            + "; ".join(mismatches)
            + ". Record an amendment in the README before changing protocol fields."
        )
