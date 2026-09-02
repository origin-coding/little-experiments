"""Aggregate formal metrics and generate the final static figures."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from label_noise_memorization.config import PRIMARY_NOISE_RATIOS

_EXPECTED_RUN_COUNT = 12
_METRIC_COLUMNS = (
    "epoch",
    "training_loss",
    "clean_training_accuracy",
    "corrupted_original_accuracy",
    "corrupted_noisy_accuracy",
    "validation_loss",
    "validation_accuracy",
)
_TEST_COLUMNS = (
    "noise_ratio",
    "train_seed",
    "run_directory",
    "checkpoint_epoch",
    "test_loss",
    "test_accuracy",
)
_ACCURACY_METRICS = (
    "clean_training_accuracy",
    "corrupted_original_accuracy",
    "corrupted_noisy_accuracy",
    "validation_accuracy",
)

_INK = "#2F3540"
_MUTED_INK = "#667085"
_GRID = "#D9DEE5"
_NEUTRAL = "#7A828E"
LineStyle = Literal["-", "--", "-.", ":"]
MarkerStyle = Literal["o", "s", "^", "D"]


@dataclass(frozen=True, slots=True)
class _PlotStyle:
    color: str
    linestyle: LineStyle
    marker: MarkerStyle
    label: str | None = None


_NOISE_STYLES = {
    0.0: _PlotStyle(color="#4C78A8", linestyle="-", marker="o"),
    0.1: _PlotStyle(color="#5F8F86", linestyle="--", marker="s"),
    0.2: _PlotStyle(color="#C4933F", linestyle="-.", marker="^"),
    0.4: _PlotStyle(color="#A86464", linestyle=":", marker="D"),
}
_TRANSITION_STYLES = {
    "corrupted_original_accuracy": _PlotStyle(
        label="Original-label accuracy",
        color="#4C78A8",
        linestyle="-",
        marker="o",
    ),
    "corrupted_noisy_accuracy": _PlotStyle(
        label="Noisy-label accuracy",
        color="#B8793D",
        linestyle="--",
        marker="s",
    ),
    "validation_accuracy": _PlotStyle(
        label="Validation accuracy",
        color="#5F8F86",
        linestyle="-.",
        marker="^",
    ),
}


class FormalAnalysisError(RuntimeError):
    """Raised when formal results are incomplete or internally inconsistent."""


@dataclass(frozen=True, slots=True)
class FormalAnalysisResult:
    analysis_directory: Path
    epoch_summary_path: Path
    run_summary_path: Path
    condition_summary_path: Path
    figure_paths: tuple[Path, ...]
    manifest_path: Path


def generate_formal_analysis(batch_directory: Path | str) -> FormalAnalysisResult:
    """Build deterministic summaries and figures from saved formal metrics."""

    batch_path = Path(batch_directory).resolve()
    batch_manifest = _read_json_object(batch_path / "batch_manifest.json")
    completed_runs, expected_epochs = _validate_batch_manifest(batch_manifest)
    all_metrics, run_summary = _load_formal_metrics(
        batch_path,
        completed_runs,
        expected_epochs=expected_epochs,
    )
    test_metrics, test_manifest = _load_final_test_metrics(batch_path, run_summary)

    epoch_summary = _aggregate_epochs(all_metrics)
    condition_summary = _aggregate_conditions(run_summary, test_metrics)

    analysis_directory = batch_path / "analysis"
    figures_directory = analysis_directory / "figures"
    figures_directory.mkdir(parents=True, exist_ok=True)

    epoch_summary_path = analysis_directory / "epoch_summary.csv"
    run_summary_path = analysis_directory / "run_summary.csv"
    condition_summary_path = analysis_directory / "condition_summary.csv"
    epoch_summary.to_csv(epoch_summary_path, index=False, float_format="%.10g")
    run_summary.to_csv(run_summary_path, index=False, float_format="%.10g")
    condition_summary.to_csv(
        condition_summary_path,
        index=False,
        float_format="%.10g",
    )

    _configure_matplotlib()
    figure_paths = (
        figures_directory / "training_dynamics.png",
        figures_directory / "memorization_transition.png",
        figures_directory / "generalization_summary.png",
    )
    _plot_training_dynamics(epoch_summary, figure_paths[0])
    _plot_memorization_transition(epoch_summary, run_summary, figure_paths[1])
    _plot_generalization_summary(run_summary, condition_summary, figure_paths[2])

    manifest_path = analysis_directory / "analysis_manifest.json"
    analysis_manifest = {
        "schema_version": 1,
        "batch_id": batch_manifest["batch_id"],
        "source_training_git": batch_manifest["git"],
        "source_evaluation_git": test_manifest["evaluation_git"],
        "inputs": {
            "formal_runs": _EXPECTED_RUN_COUNT,
            "epochs_per_run": int(all_metrics["epoch"].max()),
            "training_seeds_per_condition": 3,
            "test_samples_per_run": test_manifest["dataset"]["sample_count"],
        },
        "aggregation": {
            "center": "arithmetic_mean",
            "uncertainty": "sample_standard_deviation",
            "standard_deviation_ddof": 1,
            "checkpoint_selection": "best_validation_accuracy",
        },
        "figures": {
            "training_dynamics": str(figure_paths[0].relative_to(analysis_directory)),
            "memorization_transition": str(
                figure_paths[1].relative_to(analysis_directory)
            ),
            "generalization_summary": str(
                figure_paths[2].relative_to(analysis_directory)
            ),
        },
        "tables": {
            "epoch_summary": epoch_summary_path.name,
            "run_summary": run_summary_path.name,
            "condition_summary": condition_summary_path.name,
        },
        "visual_policy": {
            "language": "English",
            "font_family": "sans-serif with Unicode-capable fallbacks",
            "palette": "muted explicit colors with redundant line and marker styles",
            "accuracy_scale": "0 to 100 percent",
        },
    }
    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(analysis_manifest, file, indent=2, sort_keys=True)
        file.write("\n")

    return FormalAnalysisResult(
        analysis_directory=analysis_directory,
        epoch_summary_path=epoch_summary_path,
        run_summary_path=run_summary_path,
        condition_summary_path=condition_summary_path,
        figure_paths=figure_paths,
        manifest_path=manifest_path,
    )


def _validate_batch_manifest(
    batch_manifest: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    if (
        batch_manifest.get("run_kind") != "formal"
        or batch_manifest.get("status") != "completed"
    ):
        raise FormalAnalysisError("analysis requires a completed formal batch")

    planned = _object_list(batch_manifest.get("planned_runs"), "planned_runs")
    completed = _object_list(batch_manifest.get("completed_runs"), "completed_runs")
    if len(planned) != _EXPECTED_RUN_COUNT or len(completed) != _EXPECTED_RUN_COUNT:
        raise FormalAnalysisError("formal analysis requires exactly 12 completed runs")

    planned_identities = {_run_identity(run) for run in planned}
    completed_identities = {_run_identity(run) for run in completed}
    seeds = {seed for _, seed in planned_identities}
    expected = {
        (noise_ratio, seed) for noise_ratio in PRIMARY_NOISE_RATIOS for seed in seeds
    }
    if (
        len(planned_identities) != _EXPECTED_RUN_COUNT
        or len(completed_identities) != _EXPECTED_RUN_COUNT
        or len(seeds) != 3
        or planned_identities != expected
        or completed_identities != expected
    ):
        raise FormalAnalysisError(
            "formal batch is not the locked four-ratio by three-seed matrix"
        )

    plan = batch_manifest.get("plan")
    if not isinstance(plan, dict):
        raise FormalAnalysisError("formal batch plan must be an object")
    training = plan.get("training")
    if not isinstance(training, dict):
        raise FormalAnalysisError("formal training plan must be an object")
    expected_epochs = _required_positive_int(training, "epochs")
    return completed, expected_epochs


def _load_formal_metrics(
    batch_path: Path,
    completed_runs: list[dict[str, Any]],
    *,
    expected_epochs: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    run_rows: list[dict[str, str | int | float]] = []

    for run in completed_runs:
        noise_ratio, train_seed = _run_identity(run)
        run_name = _required_string(run, "run_directory")
        if Path(run_name).name != run_name:
            raise FormalAnalysisError(f"invalid run directory name: {run_name!r}")
        best_epoch = _required_positive_int(run, "best_validation_epoch")
        metrics = pd.read_csv(batch_path / run_name / "metrics.csv")
        _validate_epoch_metrics(
            metrics,
            noise_ratio=noise_ratio,
            run_name=run_name,
            expected_epoch_count=expected_epochs,
        )

        best_row = metrics.loc[metrics["validation_accuracy"].idxmax()]
        if int(best_row["epoch"]) != best_epoch:
            raise FormalAnalysisError(
                f"{run_name} best validation epoch does not match metrics.csv"
            )
        final_row = metrics.iloc[-1]
        noisy_threshold_epoch = _first_epoch(
            metrics,
            metrics["corrupted_noisy_accuracy"] >= 0.1,
        )
        noisy_crossover_epoch = _first_epoch(
            metrics,
            metrics["corrupted_noisy_accuracy"]
            > metrics["corrupted_original_accuracy"],
        )

        enriched = metrics.copy()
        enriched.insert(0, "run_directory", run_name)
        enriched.insert(0, "train_seed", train_seed)
        enriched.insert(0, "noise_ratio", noise_ratio)
        frames.append(enriched)
        run_rows.append(
            {
                "noise_ratio": noise_ratio,
                "train_seed": train_seed,
                "run_directory": run_name,
                "best_validation_epoch": best_epoch,
                "best_validation_loss": float(best_row["validation_loss"]),
                "best_validation_accuracy": float(best_row["validation_accuracy"]),
                "final_training_loss": float(final_row["training_loss"]),
                "final_clean_training_accuracy": float(
                    final_row["clean_training_accuracy"]
                ),
                "final_corrupted_original_accuracy": float(
                    final_row["corrupted_original_accuracy"]
                ),
                "final_corrupted_noisy_accuracy": float(
                    final_row["corrupted_noisy_accuracy"]
                ),
                "final_validation_loss": float(final_row["validation_loss"]),
                "final_validation_accuracy": float(final_row["validation_accuracy"]),
                "first_noisy_accuracy_at_least_0p1_epoch": noisy_threshold_epoch,
                "first_noisy_over_original_epoch": noisy_crossover_epoch,
            }
        )

    all_metrics = pd.concat(frames, ignore_index=True)
    run_summary = pd.DataFrame(run_rows).sort_values(
        ["noise_ratio", "train_seed"], ignore_index=True
    )
    return all_metrics, run_summary


def _load_final_test_metrics(
    batch_path: Path,
    run_summary: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    test_manifest = _read_json_object(batch_path / "test_manifest.json")
    if (
        test_manifest.get("status") != "completed"
        or test_manifest.get("checkpoint_selection") != "best_validation"
    ):
        raise FormalAnalysisError(
            "analysis requires completed validation-selected final test results"
        )

    test_metrics = pd.read_csv(batch_path / "test_metrics.csv")
    if tuple(test_metrics.columns) != _TEST_COLUMNS:
        raise FormalAnalysisError("test_metrics.csv has an unexpected schema")
    if len(test_metrics) != _EXPECTED_RUN_COUNT:
        raise FormalAnalysisError("test_metrics.csv must contain exactly 12 rows")
    if test_metrics.duplicated(["noise_ratio", "train_seed"]).any():
        raise FormalAnalysisError("test_metrics.csv contains duplicate conditions")
    if not test_metrics["test_accuracy"].between(0.0, 1.0).all():
        raise FormalAnalysisError("test accuracies must be between zero and one")
    if not (test_metrics["test_loss"] >= 0.0).all():
        raise FormalAnalysisError("test losses must be non-negative")

    expected = run_summary[
        [
            "noise_ratio",
            "train_seed",
            "run_directory",
            "best_validation_epoch",
        ]
    ].rename(columns={"best_validation_epoch": "checkpoint_epoch"})
    observed = test_metrics[
        ["noise_ratio", "train_seed", "run_directory", "checkpoint_epoch"]
    ]
    merged = expected.merge(
        observed,
        how="outer",
        on=["noise_ratio", "train_seed", "run_directory", "checkpoint_epoch"],
        indicator=True,
    )
    if not (merged["_merge"] == "both").all():
        raise FormalAnalysisError(
            "final test rows do not match validation-selected formal checkpoints"
        )
    return test_metrics.sort_values(
        ["noise_ratio", "train_seed"], ignore_index=True
    ), test_manifest


def _validate_epoch_metrics(
    metrics: pd.DataFrame,
    *,
    noise_ratio: float,
    run_name: str,
    expected_epoch_count: int,
) -> None:
    if tuple(metrics.columns) != _METRIC_COLUMNS:
        raise FormalAnalysisError(f"{run_name} metrics.csv has an unexpected schema")
    expected_epochs = np.arange(1, len(metrics) + 1)
    if len(metrics) != expected_epoch_count or not np.array_equal(
        metrics["epoch"], expected_epochs
    ):
        raise FormalAnalysisError(f"{run_name} epochs must be consecutive from one")

    required = [
        "training_loss",
        "clean_training_accuracy",
        "validation_loss",
        "validation_accuracy",
    ]
    if not np.isfinite(metrics[required].to_numpy(dtype=float)).all():
        raise FormalAnalysisError(f"{run_name} contains undefined core metrics")
    if not (metrics[["training_loss", "validation_loss"]] >= 0.0).all().all():
        raise FormalAnalysisError(f"{run_name} contains a negative loss")
    if (
        not metrics[["clean_training_accuracy", "validation_accuracy"]]
        .apply(lambda column: column.between(0.0, 1.0).all())
        .all()
    ):
        raise FormalAnalysisError(f"{run_name} contains an invalid accuracy")

    corrupted = metrics[["corrupted_original_accuracy", "corrupted_noisy_accuracy"]]
    if noise_ratio == 0.0:
        if not corrupted.isna().all().all():
            raise FormalAnalysisError(
                f"{run_name} must have undefined corrupted-sample metrics"
            )
    elif (
        not np.isfinite(corrupted.to_numpy(dtype=float)).all()
        or not corrupted.apply(lambda column: column.between(0.0, 1.0).all()).all()
    ):
        raise FormalAnalysisError(f"{run_name} has invalid corrupted-sample metrics")


def _aggregate_epochs(all_metrics: pd.DataFrame) -> pd.DataFrame:
    aggregations: dict[str, tuple[str, str]] = {}
    for metric in _METRIC_COLUMNS[1:]:
        aggregations[f"{metric}_mean"] = (metric, "mean")
        aggregations[f"{metric}_sample_std"] = (metric, "std")
    return (
        all_metrics.groupby(["noise_ratio", "epoch"], as_index=False)
        .agg(**aggregations)
        .sort_values(["noise_ratio", "epoch"], ignore_index=True)
    )


def _aggregate_conditions(
    run_summary: pd.DataFrame,
    test_metrics: pd.DataFrame,
) -> pd.DataFrame:
    fields = (
        "best_validation_epoch",
        "best_validation_loss",
        "best_validation_accuracy",
        "final_training_loss",
        "final_clean_training_accuracy",
        "final_corrupted_original_accuracy",
        "final_corrupted_noisy_accuracy",
        "final_validation_loss",
        "final_validation_accuracy",
        "first_noisy_accuracy_at_least_0p1_epoch",
        "first_noisy_over_original_epoch",
    )
    aggregations: dict[str, tuple[str, str]] = {}
    for field in fields:
        aggregations[f"{field}_mean"] = (field, "mean")
        aggregations[f"{field}_sample_std"] = (field, "std")
    condition_summary = run_summary.groupby("noise_ratio", as_index=False).agg(
        **aggregations
    )
    test_summary = test_metrics.groupby("noise_ratio", as_index=False).agg(
        test_loss_mean=("test_loss", "mean"),
        test_loss_sample_std=("test_loss", "std"),
        test_accuracy_mean=("test_accuracy", "mean"),
        test_accuracy_sample_std=("test_accuracy", "std"),
    )
    return condition_summary.merge(
        test_summary, on="noise_ratio", validate="one_to_one"
    )


def _configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "DejaVu Sans",
                "Microsoft YaHei",
                "Noto Sans CJK SC",
                "SimHei",
                "Arial",
            ],
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "text.color": _INK,
            "axes.labelcolor": _INK,
            "axes.edgecolor": _MUTED_INK,
            "xtick.color": _MUTED_INK,
            "ytick.color": _MUTED_INK,
            "axes.titlecolor": _INK,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "lines.linewidth": 2.0,
            "axes.linewidth": 0.8,
        }
    )


def _plot_training_dynamics(summary: pd.DataFrame, output_path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), sharex=True, sharey=True)
    panels = (
        ("clean_training_accuracy", "Clean training accuracy"),
        ("corrupted_original_accuracy", "Original-label accuracy on corrupted samples"),
        ("corrupted_noisy_accuracy", "Noisy-label accuracy on corrupted samples"),
        ("validation_accuracy", "Validation accuracy"),
    )

    for axis, (metric, title) in zip(axes.flat, panels, strict=True):
        ratios = (
            PRIMARY_NOISE_RATIOS
            if metric
            not in {
                "corrupted_original_accuracy",
                "corrupted_noisy_accuracy",
            }
            else PRIMARY_NOISE_RATIOS[1:]
        )
        for noise_ratio in ratios:
            condition = _condition(summary, noise_ratio)
            style = _NOISE_STYLES[noise_ratio]
            _plot_mean_band(
                axis,
                condition,
                metric,
                color=style.color,
                linestyle=style.linestyle,
                marker=style.marker,
            )
        axis.set_title(title, loc="left", pad=10)
        _style_epoch_accuracy_axis(axis)

    axes[1, 0].set_xlabel("Epoch")
    axes[1, 1].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Accuracy")
    axes[1, 0].set_ylabel("Accuracy")
    figure.suptitle(
        "Training dynamics across label-noise conditions",
        x=0.07,
        y=0.985,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    figure.text(
        0.07,
        0.946,
        "Mean across 3 training seeds; shaded bands show ±1 sample SD; 30 epochs.",
        color=_MUTED_INK,
        fontsize=10,
    )
    figure.legend(
        handles=_noise_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=4,
        frameon=False,
    )
    figure.tight_layout(rect=(0.045, 0.045, 0.985, 0.875), h_pad=2.0, w_pad=1.6)
    _save_figure(figure, output_path)


def _plot_memorization_transition(
    summary: pd.DataFrame,
    run_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(14.4, 5.2), sharex=True, sharey=True)

    for axis, noise_ratio in zip(axes, PRIMARY_NOISE_RATIOS[1:], strict=True):
        condition = _condition(summary, noise_ratio)
        for metric, style in _TRANSITION_STYLES.items():
            _plot_mean_band(
                axis,
                condition,
                metric,
                color=style.color,
                linestyle=style.linestyle,
                marker=style.marker,
            )

        peak_epochs = run_summary.loc[
            run_summary["noise_ratio"] == noise_ratio,
            "best_validation_epoch",
        ]
        peak_mean = float(peak_epochs.mean())
        peak_std = float(peak_epochs.std(ddof=1))
        axis.axvspan(
            max(1.0, peak_mean - peak_std),
            min(30.0, peak_mean + peak_std),
            color=_NEUTRAL,
            alpha=0.09,
            linewidth=0,
        )
        axis.axvline(peak_mean, color=_NEUTRAL, linewidth=1.2, linestyle=(0, (3, 3)))
        axis.text(
            peak_mean + 0.35,
            0.58,
            f"Val. peak\n{peak_mean:.1f} ± {peak_std:.1f}",
            color=_MUTED_INK,
            fontsize=8,
            va="top",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.5},
        )
        axis.set_title(f"{noise_ratio:.0%} label noise", loc="left", pad=10)
        axis.set_xlabel("Epoch")
        _style_epoch_accuracy_axis(axis)

    axes[0].set_ylabel("Accuracy")
    figure.suptitle(
        "Transition from original patterns to noisy-label memorization",
        x=0.055,
        y=0.985,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    figure.text(
        0.055,
        0.925,
        "Mean across 3 seeds; bands show ±1 sample SD. Grey markers show the validation-selected epoch.",
        color=_MUTED_INK,
        fontsize=10,
    )
    figure.legend(
        handles=_transition_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.875),
        ncol=3,
        frameon=False,
    )
    figure.tight_layout(rect=(0.04, 0.05, 0.99, 0.82), w_pad=1.6)
    _save_figure(figure, output_path)


def _plot_generalization_summary(
    run_summary: pd.DataFrame,
    condition_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13.2, 5.5))
    positions = np.arange(len(PRIMARY_NOISE_RATIOS), dtype=float)
    accuracy_series = (
        (
            "Best validation",
            "best_validation_accuracy",
            "#4C78A8",
            "-",
            "o",
            -0.08,
        ),
        (
            "Final validation",
            "final_validation_accuracy",
            "#A86464",
            "--",
            "s",
            0.0,
        ),
        (
            "Official test (best checkpoint)",
            "test_accuracy",
            "#5F8F86",
            "-.",
            "D",
            0.08,
        ),
    )
    for label, field, color, linestyle, marker, offset in accuracy_series:
        axes[0].errorbar(
            positions + offset,
            condition_summary[f"{field}_mean"],
            yerr=condition_summary[f"{field}_sample_std"],
            label=label,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=5,
            markerfacecolor="white",
            markeredgewidth=1.2,
            capsize=3,
            elinewidth=1.1,
        )
    axes[0].set_title("Generalization at selected and final states", loc="left", pad=10)
    axes[0].set_ylabel("Accuracy")
    _style_condition_accuracy_axis(axes[0], positions)
    axes[0].legend(loc="lower left", frameon=False)

    seeds = sorted(int(seed) for seed in run_summary["train_seed"].unique())
    seed_offsets = dict(zip(seeds, np.linspace(-0.13, 0.13, len(seeds)), strict=True))
    for position, noise_ratio in zip(positions, PRIMARY_NOISE_RATIOS, strict=True):
        condition = run_summary.loc[run_summary["noise_ratio"] == noise_ratio]
        for _, row in condition.iterrows():
            train_seed = int(row["train_seed"])
            axes[1].scatter(
                position + seed_offsets[train_seed],
                row["best_validation_epoch"],
                s=42,
                color=_NOISE_STYLES[noise_ratio].color,
                marker=_NOISE_STYLES[noise_ratio].marker,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
        mean_epoch = float(condition["best_validation_epoch"].mean())
        axes[1].plot(
            [position - 0.23, position + 0.23],
            [mean_epoch, mean_epoch],
            color=_INK,
            linewidth=2.2,
            solid_capstyle="round",
            zorder=4,
        )
    axes[1].set_title("Validation-selected checkpoint epochs", loc="left", pad=10)
    axes[1].set_ylabel("Epoch")
    axes[1].set_ylim(0, 30.5)
    axes[1].set_yticks(np.arange(0, 31, 5))
    _style_condition_axis(axes[1], positions)
    axes[1].text(
        0.02,
        0.04,
        "Points are individual seeds; dark bars are means.",
        transform=axes[1].transAxes,
        color=_MUTED_INK,
        fontsize=8.5,
    )

    figure.suptitle(
        "Generalization summary and checkpoint timing",
        x=0.06,
        y=0.985,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    figure.text(
        0.06,
        0.925,
        "Mean ±1 sample SD across 3 seeds; official test uses validation-selected checkpoints only.",
        color=_MUTED_INK,
        fontsize=10,
    )
    figure.tight_layout(rect=(0.045, 0.055, 0.985, 0.86), w_pad=2.6)
    _save_figure(figure, output_path)


def _plot_mean_band(
    axis: Axes,
    condition: pd.DataFrame,
    metric: str,
    *,
    color: str,
    linestyle: LineStyle,
    marker: MarkerStyle,
) -> None:
    epochs = condition["epoch"].to_numpy(dtype=float)
    mean = condition[f"{metric}_mean"].to_numpy(dtype=float)
    standard_deviation = condition[f"{metric}_sample_std"].to_numpy(dtype=float)
    axis.plot(
        epochs,
        mean,
        color=color,
        linestyle=linestyle,
        marker=marker,
        markevery=5,
        markersize=4,
        markerfacecolor="white",
        markeredgewidth=1.0,
    )
    axis.fill_between(
        epochs,
        np.clip(mean - standard_deviation, 0.0, 1.0),
        np.clip(mean + standard_deviation, 0.0, 1.0),
        color=color,
        alpha=0.10,
        linewidth=0,
    )


def _style_epoch_accuracy_axis(axis: Axes) -> None:
    axis.set_xlim(1, 30)
    axis.set_xticks([1, 5, 10, 15, 20, 25, 30])
    axis.set_ylim(0, 1.0)
    axis.set_yticks(np.linspace(0.0, 1.0, 6))
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    _quiet_axis(axis)


def _style_condition_accuracy_axis(axis: Axes, positions: np.ndarray) -> None:
    axis.set_ylim(0, 1.0)
    axis.set_yticks(np.linspace(0.0, 1.0, 6))
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    _style_condition_axis(axis, positions)


def _style_condition_axis(axis: Axes, positions: np.ndarray) -> None:
    axis.set_xlim(-0.45, len(positions) - 0.55)
    axis.set_xticks(positions, [f"{ratio:.0%}" for ratio in PRIMARY_NOISE_RATIOS])
    axis.set_xlabel("Training-label noise ratio")
    _quiet_axis(axis)


def _quiet_axis(axis: Axes) -> None:
    axis.grid(axis="y", color=_GRID, linewidth=0.8, alpha=0.75)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color(_GRID)
    axis.spines["bottom"].set_color(_GRID)


def _noise_legend_handles() -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            label=f"{noise_ratio:.0%} noise",
            color=style.color,
            linestyle=style.linestyle,
            marker=style.marker,
            markerfacecolor="white",
            markersize=5,
        )
        for noise_ratio, style in _NOISE_STYLES.items()
    ]


def _transition_legend_handles() -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            label=style.label,
            color=style.color,
            linestyle=style.linestyle,
            marker=style.marker,
            markerfacecolor="white",
            markersize=5,
        )
        for style in _TRANSITION_STYLES.values()
    ]


def _condition(summary: pd.DataFrame, noise_ratio: float) -> pd.DataFrame:
    return summary.loc[summary["noise_ratio"] == noise_ratio].sort_values("epoch")


def _save_figure(figure: Figure, output_path: Path) -> None:
    figure.savefig(output_path, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)


def _first_epoch(metrics: pd.DataFrame, mask: pd.Series) -> float:
    matching = metrics.loc[mask, "epoch"]
    return float(matching.iloc[0]) if not matching.empty else float("nan")


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as file:
            value = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise FormalAnalysisError(f"cannot read required JSON file: {path}") from error
    if not isinstance(value, dict):
        raise FormalAnalysisError(f"{path} must contain a JSON object")
    return cast(dict[str, Any], value)


def _object_list(value: Any, field_name: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise FormalAnalysisError(f"{field_name} must be an array of objects")
    return cast(list[dict[str, Any]], value)


def _run_identity(run: dict[str, Any]) -> tuple[float, int]:
    ratio = run.get("noise_ratio")
    seed = run.get("train_seed")
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
        raise FormalAnalysisError("run noise_ratio must be numeric")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise FormalAnalysisError("run train_seed must be an integer")
    return float(ratio), seed


def _required_string(value: dict[str, Any], key: str) -> str:
    item = value.get(key)
    if not isinstance(item, str) or not item:
        raise FormalAnalysisError(f"{key} must be a non-empty string")
    return item


def _required_positive_int(value: dict[str, Any], key: str) -> int:
    item = value.get(key)
    if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
        raise FormalAnalysisError(f"{key} must be a positive integer")
    return item
