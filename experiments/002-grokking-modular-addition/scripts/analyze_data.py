"""Lightweight exploratory analysis of the fixed modular-addition CSV files.

Reads the three split files in ``data/``, computes descriptive statistics, and
renders a small report and figure under ``analysis/``. This is data profiling
only: it does not change the split, tune anything, or inspect any model output.

Usage (from the experiment directory):

    uv run python scripts/analyze_data.py
    uv run python scripts/analyze_data.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODULUS = 97
SPLIT_ORDER = ("train", "validation", "test")
SPLIT_COLUMNS = ("id", "a", "b", "target")
TARGETS = tuple(range(MODULUS))
EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = EXPERIMENT_DIR / "data"
DEFAULT_OUTPUT_DIR = EXPERIMENT_DIR / "analysis"


def load_splits(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Read the three split CSVs with an explicit integer schema."""

    splits: dict[str, pd.DataFrame] = {}
    for name in SPLIT_ORDER:
        path = data_dir / f"{name}.csv"
        frame = pd.read_csv(
            path,
            dtype={"id": "int64", "a": "int64", "b": "int64", "target": "int64"},
        )
        if tuple(frame.columns) != SPLIT_COLUMNS:
            raise ValueError(f"unexpected columns in {path}: {list(frame.columns)}")
        if bool(frame.isna().any().any()):
            raise ValueError(f"missing values in {path}")
        splits[name] = frame
    return splits


def _pair_set(frame: pd.DataFrame) -> set[tuple[int, int]]:
    return set(zip(frame["a"].tolist(), frame["b"].tolist(), strict=True))


def _count_vector(
    values: np.ndarray[Any, np.dtype[np.integer[Any]]],
) -> np.ndarray[Any, np.dtype[np.int64]]:
    counts = np.bincount(values.astype(np.int64), minlength=MODULUS)
    if len(counts) != MODULUS:
        raise ValueError("value outside the modulus range")
    return counts


def check_integrity(splits: dict[str, pd.DataFrame]) -> dict[str, bool]:
    """Return structural checks for the fixed dataset; any failure is an error."""

    all_rows = pd.concat([splits[name] for name in SPLIT_ORDER], ignore_index=True)
    pair_sets = {name: _pair_set(splits[name]) for name in SPLIT_ORDER}
    universe = {(a, b) for a in TARGETS for b in TARGETS}
    target_values = all_rows["target"].to_numpy(dtype=np.int64)
    a_values = all_rows["a"].to_numpy(dtype=np.int64)
    b_values = all_rows["b"].to_numpy(dtype=np.int64)
    id_values = all_rows["id"].to_numpy(dtype=np.int64)

    checks = {
        "rows_total_9409": len(all_rows) == MODULUS * MODULUS,
        "split_sizes_match_protocol": {name: len(splits[name]) for name in SPLIT_ORDER}
        == {"train": 2823, "validation": 941, "test": 5645},
        "ids_unique_and_contiguous": sorted(id_values.tolist())
        == list(range(MODULUS * MODULUS)),
        "ids_match_a_p_plus_b": bool(
            np.array_equal(id_values, a_values * MODULUS + b_values)
        ),
        "pairs_unique_and_exhaustive": len(all_rows.drop_duplicates(["a", "b"]))
        == len(universe)
        and set(zip(a_values.tolist(), b_values.tolist(), strict=True)) == universe,
        "targets_match_formula": bool(
            np.array_equal(target_values, (a_values + b_values) % MODULUS)
        ),
        "splits_pairwise_disjoint": (
            pair_sets["train"].isdisjoint(pair_sets["validation"])
            and pair_sets["train"].isdisjoint(pair_sets["test"])
            and pair_sets["validation"].isdisjoint(pair_sets["test"])
        ),
        "all_targets_present_in_each_split": all(
            set(splits[name]["target"].tolist()) == set(TARGETS) for name in SPLIT_ORDER
        ),
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise ValueError(f"dataset integrity checks failed: {failed}")
    return checks


def profile_frame(
    frame: pd.DataFrame, train_pairs: set[tuple[int, int]]
) -> dict[str, Any]:
    """Compute descriptive statistics for one split (or the full universe)."""

    rows = len(frame)
    if rows == 0:
        raise ValueError("cannot profile an empty frame")
    a_values = frame["a"].to_numpy(dtype=np.int64)
    b_values = frame["b"].to_numpy(dtype=np.int64)
    target_values = frame["target"].to_numpy(dtype=np.int64)

    target_counts = _count_vector(target_values)
    a_counts = _count_vector(a_values)
    b_counts = _count_vector(b_values)
    least = np.flatnonzero(target_counts == target_counts.min()).tolist()
    most = np.flatnonzero(target_counts == target_counts.max()).tolist()

    off_diagonal = a_values != b_values
    own_pairs = set(zip(a_values.tolist(), b_values.tolist(), strict=True))
    off_diagonal_reverse_in_train = np.array(
        [
            (int(b), int(a)) in train_pairs
            for a, b in zip(a_values, b_values, strict=True)
        ],
        dtype=bool,
    )
    both_in_own_split = (
        sum(1 for a, b in own_pairs if a != b and (b, a) in own_pairs) // 2
    )

    return {
        "rows": int(rows),
        "unique_ids": int(frame["id"].nunique()),
        "unique_pairs": len(own_pairs),
        "duplicate_rows": int(frame.duplicated(subset=list(SPLIT_COLUMNS)).sum()),
        "missing_values": int(frame.isna().sum().sum()),
        "target_counts": target_counts.tolist(),
        "target_count_min": int(target_counts.min()),
        "target_count_max": int(target_counts.max()),
        "target_count_mean": round(float(target_counts.mean()), 4),
        "target_count_std": round(float(target_counts.std(ddof=0)), 4),
        "least_frequent_targets": least,
        "most_frequent_targets": most,
        "majority_class_accuracy": round(float(target_counts.max() / rows), 6),
        "random_guess_accuracy": round(1.0 / MODULUS, 6),
        "a_counts": a_counts.tolist(),
        "b_counts": b_counts.tolist(),
        "distinct_operand_a": int(np.count_nonzero(a_counts)),
        "distinct_operand_b": int(np.count_nonzero(b_counts)),
        "operand_a_count_min": int(a_counts.min()),
        "operand_a_count_max": int(a_counts.max()),
        "operand_b_count_min": int(b_counts.min()),
        "operand_b_count_max": int(b_counts.max()),
        "diagonal_examples": int((a_values == b_values).sum()),
        "off_diagonal_examples": int(off_diagonal.sum()),
        "off_diagonal_examples_reverse_in_train": int(
            off_diagonal_reverse_in_train[off_diagonal].sum()
        ),
        "off_diagonal_fraction_reverse_in_train": round(
            float(off_diagonal_reverse_in_train[off_diagonal].mean()), 6
        ),
        "off_diagonal_unordered_pairs_both_in_split": int(both_in_own_split),
    }


def profile_dataset(splits: dict[str, pd.DataFrame]) -> dict[str, Any]:
    checks = check_integrity(splits)
    combined = pd.concat([splits[name] for name in SPLIT_ORDER], ignore_index=True)
    train_pairs = _pair_set(splits["train"])
    profiles = {name: profile_frame(splits[name], train_pairs) for name in SPLIT_ORDER}
    profiles["all"] = profile_frame(combined, train_pairs)
    return {
        "dataset": "modular_addition_p97",
        "modulus": MODULUS,
        "split_order": list(SPLIT_ORDER),
        "integrity_checks": checks,
        "splits": profiles,
    }


def render_target_distribution_figure(profile: dict[str, Any]) -> bytes:
    """Render one small figure: target-class counts for each split."""

    splits = profile["splits"]
    max_count = max(splits[name]["target_count_max"] for name in SPLIT_ORDER)
    x_values = np.arange(MODULUS)
    colors = {"train": "#2f6f9f", "validation": "#c77c2b", "test": "#4c936f"}
    fig, axes = plt.subplots(
        len(SPLIT_ORDER), 1, figsize=(11, 8), sharex=True, sharey=True
    )
    for axis, name in zip(axes, SPLIT_ORDER, strict=True):
        stats = splits[name]
        counts = np.asarray(stats["target_counts"], dtype=np.int64)
        axis.bar(x_values, counts, color=colors[name], width=0.85)
        mean = stats["rows"] / MODULUS
        axis.axhline(mean, color="#444444", linewidth=1.2, linestyle="--")
        axis.text(
            0.995,
            0.93,
            f"mean = {mean:.2f}",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=9,
        )
        axis.set_title(
            f"{name.capitalize()} (n = {stats['rows']:,})",
            loc="left",
            fontsize=11,
        )
        axis.set_ylabel("examples")
        axis.set_ylim(0, max_count * 1.15)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    axes[-1].set_xlabel("target class  c = (a + b) mod 97")
    axes[-1].set_xticks(np.arange(0, MODULUS, 4))
    fig.suptitle(
        "Target-class counts by split (random split, data_seed = 2025)",
        fontsize=13,
    )
    fig.tight_layout()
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


def _format_targets(targets: list[int]) -> str:
    shown = [f"`{target}`" for target in targets[:12]]
    suffix = ", ..." if len(targets) > 12 else ""
    return ", ".join(shown) + suffix


def _percent(fraction: float) -> str:
    return f"{100.0 * fraction:.2f}%"


def build_markdown(profile: dict[str, Any]) -> str:
    stats = profile["splits"]
    all_stats = stats["all"]
    total = all_stats["rows"]
    lines = [
        "# Dataset profile — Modular Addition (p = 97)",
        "",
        "Generated from the CSV files in `data/` by `scripts/analyze_data.py`. This is a",
        "descriptive, reproducible data profile; it does not change the split or tune any",
        "model setting. Regenerate with `uv run python scripts/analyze_data.py`; verify",
        "freshness with `uv run python scripts/analyze_data.py --check`.",
        "",
        "## Dataset and split",
        "",
        "The task is the finite residue table `c = (a + b) mod 97`: all 9,409 ordered pairs",
        "`(a, b)` in `{0, ..., 96}^2` appear once. `id = a * 97 + b`; the three split files",
        "share the same field layout (`id, a, b, target`) and the merged file adds `split`.",
        "",
        "| Split | Rows | Share | Unique ids | Duplicate rows | Missing values |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| All | {all_stats['rows']:,} | 100.00% | {all_stats['unique_ids']:,} | "
            f"{all_stats['duplicate_rows']} | {all_stats['missing_values']} |"
        ),
    ]
    for name in SPLIT_ORDER:
        row = stats[name]
        lines.append(
            f"| {name.capitalize()} | {row['rows']:,} | {_percent(row['rows'] / total)} | "
            f"{row['unique_ids']:,} | {row['duplicate_rows']} | {row['missing_values']} |"
        )

    lines += [
        "",
        "## Target-class distribution",
        "",
        "| Split | Min count | Max count | Mean | Std (ddof=0) | Max / min | Majority-class baseline |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in (*SPLIT_ORDER, "all"):
        row = stats[name]
        lines.append(
            f"| {name.capitalize() if name != 'all' else 'All'} | {row['target_count_min']} | "
            f"{row['target_count_max']} | {row['target_count_mean']:.2f} | "
            f"{row['target_count_std']:.2f} | {row['target_count_max'] / row['target_count_min']:.2f} | "
            f"{_percent(row['majority_class_accuracy'])} |"
        )

    lines += [
        "",
        f"Random guessing is 1/97 = {_percent(stats['all']['random_guess_accuracy'])} for every split.",
        "The full 9,409-row universe is exactly balanced: every target class occurs 97 times.",
        "The random split introduces finite-sample variation:",
        "",
    ]
    for name in SPLIT_ORDER:
        row = stats[name]
        lines.append(
            f"- **{name.capitalize()}:** {row['target_count_min']}–{row['target_count_max']} examples per target "
            f"(least frequent: {_format_targets(row['least_frequent_targets'])} at {row['target_count_min']}; "
            f"most frequent: {_format_targets(row['most_frequent_targets'])} at {row['target_count_max']})."
        )
    lines += [
        "",
        "![Target-class counts by split](figures/target_distribution.png)",
        "",
        "The validation set is the smallest split and has visibly uneven per-class denominators.",
        "The primary metric is overall accuracy over all pairs in a split; per-class validation",
        "accuracy would be very noisy and is not part of the experiment.",
        "",
        "## Operand coverage",
        "",
        "| Split | Distinct a | a count min–max | Distinct b | b count min–max |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in (*SPLIT_ORDER, "all"):
        row = stats[name]
        label = name.capitalize() if name != "all" else "All"
        lines.append(
            f"| {label} | {row['distinct_operand_a']} | {row['operand_a_count_min']}–{row['operand_a_count_max']} | "
            f"{row['distinct_operand_b']} | {row['operand_b_count_min']}–{row['operand_b_count_max']} |"
        )

    lines += [
        "",
        "## Commutativity: reversed pairs in training",
        "",
        "Modular addition is commutative, so `(a, b)` and `(b, a)` always share a target.",
        "The table counts diagonal examples (`a = b`) and, among off-diagonal examples, how",
        "many have their reversed pair `(b, a)` present in the training split. This is not",
        "train/test overlap; it describes how often the symmetry partner is available as data.",
        "",
        "| Split | Diagonal (a = b) | Off-diagonal examples | Off-diagonal with reverse in train | Fraction |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in (*SPLIT_ORDER, "all"):
        row = stats[name]
        label = name.capitalize() if name != "all" else "All"
        lines.append(
            f"| {label} | {row['diagonal_examples']} | {row['off_diagonal_examples']:,} | "
            f"{row['off_diagonal_examples_reverse_in_train']:,} | "
            f"{_percent(row['off_diagonal_fraction_reverse_in_train'])} |"
        )
    train = stats["train"]
    lines += [
        "",
        (
            f"In the training split alone, "
            f"{train['off_diagonal_unordered_pairs_both_in_split']:,} of 4,656 "
            "unordered off-diagonal pairs have both orientations present."
        ),
        "",
        "## Integrity checks",
        "",
        "| Check | Result |",
        "| --- | --- |",
    ]
    for name, passed in profile["integrity_checks"].items():
        lines.append(f"| `{name}` | {'pass' if passed else 'FAIL'} |")
    lines += [
        "",
        "These checks and the byte-level `generate_data.py --check` verify structural",
        "correctness of the dataset. The distribution tables above describe the consequences",
        "of the fixed random split rather than a defect.",
        "",
    ]
    return "\n".join(lines)


def render_outputs(data_dir: Path) -> dict[str, bytes]:
    splits = load_splits(data_dir)
    profile = profile_dataset(splits)
    json_bytes = (json.dumps(profile, indent=2, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )
    return {
        "data_profile.json": json_bytes,
        "data_profile.md": build_markdown(profile).encode("utf-8"),
        "figures/target_distribution.png": render_target_distribution_figure(profile),
    }


def _write_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify existing artifacts against a fresh deterministic render; write nothing",
    )
    args = parser.parse_args()
    outputs = render_outputs(args.data_dir)

    if args.check:
        mismatches: list[str] = []
        for relative, expected in outputs.items():
            path = args.output_dir / relative
            if not path.exists():
                mismatches.append(f"missing: {path}")
            elif path.read_bytes() != expected:
                mismatches.append(f"content differs: {path}")
        if mismatches:
            print("\n".join(mismatches))
            return 1
        print(
            f"OK: {len(outputs)} EDA artifacts match a fresh render in {args.output_dir}"
        )
        return 0

    for relative, content in outputs.items():
        path = args.output_dir / relative
        _write_atomic(path, content)
        digest = hashlib.sha256(content).hexdigest()[:12]
        print(f"wrote {path} ({len(content)} bytes, sha256:{digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
