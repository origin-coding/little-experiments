"""Aggregate a completed formal batch into tables and figures.

Everything here is regenerated from committed per-step metrics, manifests, and
the one-time test metrics; no model is trained or loaded for plotting.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .formal import BATCH_MANIFEST_FILENAME
from .runtime import display_path
from .train import atomic_write_text

SeedLineStyle = Literal["-", "--", ":", "-."]

ANALYSIS_DIRNAME = "analysis"
ANALYSIS_MANIFEST_FILENAME = "analysis_manifest.json"
RUN_SUMMARY_FILENAME = "run_summary.csv"
CONDITION_SUMMARY_FILENAME = "condition_summary.csv"
SUMMARY_MARKDOWN_FILENAME = "summary.md"

RUN_SUMMARY_COLUMNS = [
    "run_id",
    "weight_decay",
    "train_seed",
    "steps_completed",
    "memorize_step",
    "grok_step",
    "grok_censored",
    "delay_steps",
    "val_accuracy_at_memorize",
    "best_validation_accuracy",
    "best_validation_step",
    "final_train_loss",
    "final_train_accuracy",
    "final_validation_loss",
    "final_validation_accuracy",
    "final_weight_norm",
    "memorize_test_accuracy",
    "final_test_accuracy",
]


class AnalysisError(RuntimeError):
    """Raised when a batch is not ready for final analysis."""


def atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def _figure_bytes(fig: Any) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=150,
        bbox_inches="tight",
        metadata={"Software": None},
    )
    plt.close(fig)
    return buffer.getvalue()


def _style_step_axis(axis: Any, max_step: int) -> None:
    """Show early grokking steps and the 25k right-censored region together."""

    axis.set_xscale("symlog", linthresh=100, linscale=1.0)
    # Sparse ticks keep labels readable in the two-panel accuracy figure.
    ticks = sorted({100, 1000, 5000, max_step})
    ticks = [tick for tick in ticks if tick <= max_step]
    axis.set_xticks([0, *ticks])
    axis.set_xticklabels([str(value) for value in [0, *ticks]])
    axis.minorticks_off()
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)


def _colors_for(weight_decays: list[float]) -> dict[float, str]:
    palette = {
        0.0: "#c77c2b",
        1.0: "#2f6f9f",
    }
    fallback = ["#4c936f", "#7b5ea7", "#b54d6f"]
    colors: dict[float, str] = {}
    for index, value in enumerate(sorted(weight_decays)):
        colors[value] = palette.get(value, fallback[index % len(fallback)])
    return colors


def _seed_styles(seeds: list[int]) -> dict[int, SeedLineStyle]:
    styles: list[SeedLineStyle] = ["-", "--", ":", "-."]
    return {
        seed: styles[index % len(styles)] for index, seed in enumerate(sorted(seeds))
    }


def _summary_row(
    *,
    entry: dict[str, Any],
    metrics: pd.DataFrame,
    manifest: dict[str, Any],
    test_lookup: dict[tuple[str, str], float],
) -> dict[str, Any]:
    run_id = str(entry["run_id"])
    events = manifest["events"]
    memorize_step = events.get("memorize_step")
    grok_step = events.get("grok_step")
    delay_steps = manifest.get("delay_steps")
    if delay_steps is None and memorize_step is not None and grok_step is not None:
        delay_steps = int(grok_step) - int(memorize_step)

    val_at_memorize = np.nan
    if memorize_step is not None:
        matched = metrics.loc[metrics["step"] == memorize_step, "validation_accuracy"]
        if len(matched):
            val_at_memorize = float(matched.iloc[0])
    best_index = metrics["validation_accuracy"].idxmax()
    best_row = metrics.loc[best_index]
    final_row = metrics.iloc[-1]
    return {
        "run_id": run_id,
        "weight_decay": float(entry["weight_decay"]),
        "train_seed": int(entry["train_seed"]),
        "steps_completed": int(manifest["steps_completed"]),
        "memorize_step": np.nan if memorize_step is None else int(memorize_step),
        "grok_step": np.nan if grok_step is None else int(grok_step),
        "grok_censored": grok_step is None,
        "delay_steps": np.nan if delay_steps is None else int(delay_steps),
        "val_accuracy_at_memorize": val_at_memorize,
        "best_validation_accuracy": float(best_row["validation_accuracy"]),
        "best_validation_step": int(best_row["step"]),
        "final_train_loss": float(final_row["train_loss"]),
        "final_train_accuracy": float(final_row["train_accuracy"]),
        "final_validation_loss": float(final_row["validation_loss"]),
        "final_validation_accuracy": float(final_row["validation_accuracy"]),
        "final_weight_norm": float(final_row["weight_norm"]),
        "memorize_test_accuracy": test_lookup.get((run_id, "memorize"), np.nan),
        "final_test_accuracy": test_lookup.get((run_id, "final"), np.nan),
    }


def _range_stats(series: pd.Series) -> dict[str, float]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {"median": np.nan, "min": np.nan, "max": np.nan}
    return {
        "median": float(values.median()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def build_condition_summary(run_summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for weight_decay_value in sorted(run_summary["weight_decay"].unique()):
        weight_decay = float(weight_decay_value)
        group = run_summary[run_summary["weight_decay"] == weight_decay_value]
        row: dict[str, Any] = {
            "weight_decay": weight_decay,
            "n_runs": len(group),
            "n_memorized": int(group["memorize_step"].notna().sum()),
            "n_grokked": int(group["grok_step"].notna().sum()),
            "n_censored": int(group["grok_censored"].sum()),
        }
        for column in (
            "memorize_step",
            "grok_step",
            "delay_steps",
            "val_accuracy_at_memorize",
            "final_validation_accuracy",
            "final_test_accuracy",
            "memorize_test_accuracy",
        ):
            stats = _range_stats(group[column])
            row[f"{column}_median"] = stats["median"]
            row[f"{column}_min"] = stats["min"]
            row[f"{column}_max"] = stats["max"]
        rows.append(row)
    return pd.DataFrame(rows)


def _markdown_table(frame: pd.DataFrame, digits: int = 4) -> str:
    def cell(value: Any) -> str:
        if isinstance(value, (float, np.floating)):
            if pd.isna(value):
                return "—"
            if float(value).is_integer():
                return str(int(value))
            return f"{float(value):.{digits}g}"
        return str(value)

    lines = [
        "| " + " | ".join(map(str, frame.columns)) + " |",
        "| " + " | ".join("---" for _ in frame.columns) + " |",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(cell(value) for value in row.tolist()) + " |")
    return "\n".join(lines)


def _plot_accuracy_curves(
    records: list[dict[str, Any]],
    weight_decays: list[float],
    seeds: list[int],
    max_step: int,
) -> bytes:
    colors = _colors_for(weight_decays)
    styles = _seed_styles(seeds)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for record in records:
        metrics = record["metrics"]
        wd = float(record["weight_decay"])
        seed = int(record["train_seed"])
        label = f"wd={wd:g} seed={seed}"
        line_style = styles[seed]
        axes[0].plot(
            metrics["step"],
            metrics["train_accuracy"],
            color=colors[wd],
            linestyle=line_style,
            linewidth=1.5,
            alpha=0.85,
            label=label,
        )
        axes[1].plot(
            metrics["step"],
            metrics["validation_accuracy"],
            color=colors[wd],
            linestyle=line_style,
            linewidth=1.5,
            alpha=0.85,
            label=label,
        )
        if record["memorize_step"] is not None:
            axes[0].scatter(
                [record["memorize_step"]],
                [record["train_accuracy_at_memorize"]],
                color=colors[wd],
                marker="o",
                s=26,
                zorder=4,
            )
        if record["grok_step"] is not None:
            axes[1].scatter(
                [record["grok_step"]],
                [0.99],
                color=colors[wd],
                marker="D",
                s=34,
                zorder=4,
            )
    axes[0].set_title("Training accuracy")
    axes[1].set_title("Validation accuracy (grokking uses this split)")
    axes[1].axhline(0.99, color="#555555", linestyle="--", linewidth=1.0)
    axes[1].text(
        0.995,
        0.992,
        "threshold = 0.99",
        transform=axes[1].transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="#444444",
    )
    for axis in axes:
        axis.set_ylim(0.0, 1.03)
        axis.set_xlabel("optimizer step (symlog axis)")
        _style_step_axis(axis, max_step)
    axes[0].set_ylabel("accuracy")
    legend_handles = [
        Line2D([0], [0], color=colors[wd], lw=2, label=f"weight_decay={wd:g}")
        for wd in sorted(weight_decays)
    ]
    legend_handles += [
        Line2D(
            [0],
            [0],
            color="#333333",
            lw=1.5,
            linestyle=styles[seed],
            label=f"seed {seed}",
        )
        for seed in sorted(seeds)
    ]
    legend_handles += [
        Line2D(
            [0],
            [0],
            color="#333333",
            marker="o",
            linestyle="None",
            label="T_mem (train ≥ 0.999)",
        ),
        Line2D(
            [0],
            [0],
            color="#333333",
            marker="D",
            linestyle="None",
            label="T_grok (first of two val evals ≥ 0.99)",
        ),
    ]
    fig.suptitle("Training and validation accuracy by condition and seed", fontsize=13)
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 0.96))
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=4,
        fontsize=8,
        frameon=False,
    )
    return _figure_bytes(fig)


def _plot_loss_curves(
    records: list[dict[str, Any]],
    weight_decays: list[float],
    seeds: list[int],
    max_step: int,
) -> bytes:
    colors = _colors_for(weight_decays)
    styles = _seed_styles(seeds)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for record in records:
        metrics = record["metrics"]
        wd = float(record["weight_decay"])
        seed = int(record["train_seed"])
        label = f"wd={wd:g} seed={seed}"
        axes[0].plot(
            metrics["step"],
            metrics["train_loss"],
            color=colors[wd],
            linestyle=styles[seed],
            linewidth=1.5,
            alpha=0.85,
            label=label,
        )
        axes[1].plot(
            metrics["step"],
            metrics["validation_loss"],
            color=colors[wd],
            linestyle=styles[seed],
            linewidth=1.5,
            alpha=0.85,
            label=label,
        )
    axes[0].set_title("Training cross-entropy")
    axes[1].set_title("Validation cross-entropy")
    for axis in axes:
        axis.set_yscale("log")
        axis.set_xlabel("optimizer step (symlog axis)")
        _style_step_axis(axis, max_step)
    axes[0].set_ylabel("loss (log scale)")
    legend_handles = [
        Line2D([0], [0], color=colors[wd], lw=2, label=f"weight_decay={wd:g}")
        for wd in sorted(weight_decays)
    ] + [
        Line2D(
            [0],
            [0],
            color="#333333",
            lw=1.5,
            linestyle=styles[seed],
            label=f"seed {seed}",
        )
        for seed in sorted(seeds)
    ]
    axes[1].legend(
        handles=legend_handles, loc="upper right", fontsize=8, framealpha=0.9
    )
    fig.suptitle("Training and validation loss by condition and seed", fontsize=13)
    fig.tight_layout()
    return _figure_bytes(fig)


def _plot_weight_norm(
    records: list[dict[str, Any]],
    weight_decays: list[float],
    seeds: list[int],
    max_step: int,
) -> bytes:
    colors = _colors_for(weight_decays)
    styles = _seed_styles(seeds)
    fig, axis = plt.subplots(figsize=(10, 4.8))
    for record in records:
        metrics = record["metrics"]
        wd = float(record["weight_decay"])
        seed = int(record["train_seed"])
        axis.plot(
            metrics["step"],
            metrics["weight_norm"],
            color=colors[wd],
            linestyle=styles[seed],
            linewidth=1.5,
            alpha=0.85,
            label=f"wd={wd:g} seed={seed}",
        )
    axis.set_title("Total parameter L2 norm (secondary diagnostic)")
    axis.set_xlabel("optimizer step (symlog axis)")
    axis.set_ylabel("L2 norm")
    _style_step_axis(axis, max_step)
    axis.legend(fontsize=8, loc="best", ncol=2)
    fig.tight_layout()
    return _figure_bytes(fig)


def _plot_event_timeline(
    records: list[dict[str, Any]], weight_decays: list[float], max_step: int
) -> bytes:
    colors = _colors_for(weight_decays)
    ordered = sorted(
        records, key=lambda r: (r["weight_decay"], r["train_seed"]), reverse=True
    )
    fig, axis = plt.subplots(figsize=(11, 0.65 * len(ordered) + 1.8))
    for y, record in enumerate(ordered):
        wd = float(record["weight_decay"])
        end_step = int(record["metrics"]["step"].iloc[-1])
        axis.plot(
            [0, end_step],
            [y, y],
            color="#cccccc",
            linewidth=4,
            solid_capstyle="round",
            zorder=1,
        )
        if record["memorize_step"] is not None:
            axis.scatter(
                [record["memorize_step"]],
                [y],
                marker="o",
                s=46,
                color="#35618a",
                zorder=4,
            )
        if record["grok_step"] is not None:
            axis.scatter(
                [record["grok_step"]], [y], marker="D", s=55, color=colors[wd], zorder=5
            )
            axis.annotate(
                f"D={int(record['grok_step'] - record['memorize_step'])}",
                (record["grok_step"], y),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color="#333333",
            )
        else:
            axis.annotate(
                f"not grokked; final val={record['final_validation_accuracy']:.3f}",
                (end_step, y),
                xytext=(-8, 10),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=8,
                color="#7a4c12",
            )
    axis.set_yticks(range(len(ordered)))
    axis.set_yticklabels(
        [f"wd={r['weight_decay']:g}  seed={r['train_seed']}" for r in ordered]
    )
    axis.set_ylim(-0.6, len(ordered) - 0.4)
    axis.set_xlabel("optimizer step (symlog axis)")
    axis.set_title(
        "Event timeline: T_mem (circle) and T_grok (diamond); D = T_grok − T_mem"
    )
    _style_step_axis(axis, max_step)
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="#35618a",
            linestyle="None",
            markersize=7,
            label="T_mem",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="#333333",
            linestyle="None",
            markersize=7,
            label="T_grok",
        ),
        Line2D([0], [0], color="#cccccc", lw=4, label="observed trajectory"),
    ]
    axis.legend(handles=handles, loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    return _figure_bytes(fig)


def analyze_batch(batch_dir: Path | str, *, verbose: bool = True) -> dict[str, Any]:
    """Build all committed summary tables, figures, and the Markdown digest."""

    batch_path = Path(batch_dir).resolve()
    batch_manifest_path = batch_path / BATCH_MANIFEST_FILENAME
    if not batch_manifest_path.exists():
        raise AnalysisError(f"batch manifest not found: {batch_manifest_path}")
    batch_manifest = json.loads(batch_manifest_path.read_text(encoding="utf-8"))
    if batch_manifest.get("kind") != "formal":
        raise AnalysisError("analysis is defined for a completed formal batch")
    entries = batch_manifest.get("runs", [])
    if not entries or any(entry.get("status") != "completed" for entry in entries):
        raise AnalysisError("all formal runs must be completed before analysis")
    test_metrics_path = batch_path / "test_metrics.csv"
    test_manifest_path = batch_path / "test_manifest.json"
    if not test_metrics_path.exists() or not test_manifest_path.exists():
        raise AnalysisError(
            "test_metrics.csv/test_manifest.json missing; run final-test first"
        )

    test_metrics = pd.read_csv(test_metrics_path)
    test_lookup: dict[tuple[str, str], float] = {}
    for _, test_row in test_metrics.iterrows():
        test_lookup[(str(test_row["run_id"]), str(test_row["checkpoint"]))] = float(
            test_row["test_accuracy"]
        )

    config = batch_manifest["config"]
    decisions = config["training"]
    max_step = int(decisions["max_steps"])
    weight_decays = [float(value) for value in decisions["weight_decays"]]
    seeds = [int(value) for value in decisions["train_seeds"]]

    records: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for entry in entries:
        run_id = str(entry["run_id"])
        run_dir = batch_path / run_id
        metrics = pd.read_csv(run_dir / "metrics.csv")
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        if int(metrics["step"].iloc[-1]) != int(manifest["steps_completed"]):
            raise AnalysisError(f"{run_id}: metrics.csv and manifest steps disagree")
        row = _summary_row(
            entry=entry, metrics=metrics, manifest=manifest, test_lookup=test_lookup
        )
        summary_rows.append(row)
        events = manifest["events"]
        train_at_mem = np.nan
        if events.get("memorize_step") is not None:
            matched = metrics.loc[
                metrics["step"] == events["memorize_step"], "train_accuracy"
            ]
            if len(matched):
                train_at_mem = float(matched.iloc[0])
        records.append(
            {
                "weight_decay": float(entry["weight_decay"]),
                "train_seed": int(entry["train_seed"]),
                "metrics": metrics,
                "memorize_step": events.get("memorize_step"),
                "grok_step": events.get("grok_step"),
                "train_accuracy_at_memorize": train_at_mem,
                "final_validation_accuracy": row["final_validation_accuracy"],
            }
        )

    run_summary = pd.DataFrame(summary_rows)[RUN_SUMMARY_COLUMNS]
    condition_summary = build_condition_summary(run_summary)

    out_dir = batch_path / ANALYSIS_DIRNAME
    figures_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    csv_outputs = {
        out_dir / RUN_SUMMARY_FILENAME: run_summary.to_csv(
            index=False, lineterminator="\n"
        ),
        out_dir / CONDITION_SUMMARY_FILENAME: condition_summary.to_csv(
            index=False, lineterminator="\n"
        ),
    }
    for path, content in csv_outputs.items():
        atomic_write_text(path, content)

    figure_outputs = {
        figures_dir / "accuracy_curves.png": _plot_accuracy_curves(
            records, weight_decays, seeds, max_step
        ),
        figures_dir / "loss_curves.png": _plot_loss_curves(
            records, weight_decays, seeds, max_step
        ),
        figures_dir / "weight_norm.png": _plot_weight_norm(
            records, weight_decays, seeds, max_step
        ),
        figures_dir / "event_timeline.png": _plot_event_timeline(
            records, weight_decays, max_step
        ),
    }
    for path, content in figure_outputs.items():
        atomic_write_bytes(path, content)

    summary_lines = [
        "# Formal batch summary",
        "",
        (
            f"Batch: `{batch_manifest['batch_id']}` — device `{batch_manifest['device']}`; "
            f"Git revision `{(batch_manifest.get('git') or {}).get('revision')}`."
        ),
        "",
        "All numbers below come from committed per-step metrics and the one-time",
        "`test_metrics.csv`. Report every seed; median/range summaries at n = 3 are",
        "descriptive only and are not significance tests.",
        "",
        "## Per-run summary",
        "",
        _markdown_table(run_summary),
        "",
        "`memorize_step` is T_mem (first train accuracy >= 0.999); `grok_step` is T_grok",
        "(first of two consecutive validation evaluations >= 0.99). A missing `grok_step`",
        "with `grok_censored=True` means the threshold was not reached within the budget.",
        "",
        "## Per-condition summary",
        "",
        _markdown_table(condition_summary),
        "",
        "For `n_grokked < n_runs`, the grok/delay median/min/max use observed values only;",
        "`n_censored` counts runs that never reached the validation grok criterion.",
        "",
        "## Figures",
        "",
        "![Accuracy curves](figures/accuracy_curves.png)",
        "",
        "![Loss curves](figures/loss_curves.png)",
        "",
        "![Weight norm](figures/weight_norm.png)",
        "",
        "![Event timeline](figures/event_timeline.png)",
        "",
    ]
    atomic_write_text(out_dir / SUMMARY_MARKDOWN_FILENAME, "\n".join(summary_lines))

    generated = [*csv_outputs, *figure_outputs, out_dir / SUMMARY_MARKDOWN_FILENAME]
    analysis_manifest = {
        "batch_id": batch_manifest["batch_id"],
        "source_batch_manifest": BATCH_MANIFEST_FILENAME,
        "source_test_manifest_sha256": hashlib.sha256(
            test_manifest_path.read_bytes()
        ).hexdigest(),
        "files": {
            display_path(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in generated
        },
    }
    atomic_write_text(
        out_dir / ANALYSIS_MANIFEST_FILENAME,
        json.dumps(analysis_manifest, indent=2, ensure_ascii=False) + "\n",
    )
    if verbose:
        print(f"Analysis written to {out_dir}", flush=True)
        print(_markdown_table(condition_summary), flush=True)
    return {
        "analysis_dir": str(out_dir),
        "run_summary": str(out_dir / RUN_SUMMARY_FILENAME),
        "condition_summary": str(out_dir / CONDITION_SUMMARY_FILENAME),
        "summary_markdown": str(out_dir / SUMMARY_MARKDOWN_FILENAME),
    }
