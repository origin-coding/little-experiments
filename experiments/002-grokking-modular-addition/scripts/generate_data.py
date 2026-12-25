"""Generate the deterministic modular-addition CSVs for Experiment 002.

The task has 97 * 97 = 9,409 ordered input pairs. Each pair is represented by
``id = a * 97 + b`` and has target ``(a + b) % 97``. The train / validation /
test assignment is a deterministic function of ``data_seed`` and never changes
between runs.

Usage (from the experiment directory):

    python scripts/generate_data.py
    python scripts/generate_data.py --check
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
from pathlib import Path
from typing import Any

MODULUS = 97
DATA_SEED = 2025
TRAIN_SIZE = 2823
VALIDATION_SIZE = 941
TEST_SIZE = 5645
TOTAL_SIZE = MODULUS * MODULUS
SPLIT_ORDER = ("train", "validation", "test")
SPLIT_SIZES = {
    "train": TRAIN_SIZE,
    "validation": VALIDATION_SIZE,
    "test": TEST_SIZE,
}
SPLIT_COLUMNS = ("id", "a", "b", "target")
COMBINED_COLUMNS = ("id", "a", "b", "target", "split")
COMBINED_FILENAME = "modular_addition_p97.csv"
MANIFEST_FILENAME = "manifest.json"
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def build_split_ids() -> dict[str, list[int]]:
    """Return the fixed train / validation / test splits in shuffled order."""

    ids = list(range(TOTAL_SIZE))
    random.Random(DATA_SEED).shuffle(ids)
    train_end = TRAIN_SIZE
    validation_end = train_end + VALIDATION_SIZE
    split_ids = {
        "train": ids[:train_end],
        "validation": ids[train_end:validation_end],
        "test": ids[validation_end:],
    }
    assert {name: len(values) for name, values in split_ids.items()} == SPLIT_SIZES
    return split_ids


def target_for(a: int, b: int) -> int:
    return (a + b) % MODULUS


def row_for(example_id: int) -> dict[str, int]:
    a, b = divmod(example_id, MODULUS)
    return {"id": example_id, "a": a, "b": b, "target": target_for(a, b)}


def render_csv(columns: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def build_files() -> dict[str, str]:
    """Build and validate all CSV contents as deterministic text."""

    split_ids = build_split_ids()
    all_assigned = [
        example_id for name in SPLIT_ORDER for example_id in split_ids[name]
    ]
    assert len(all_assigned) == TOTAL_SIZE
    assert len(set(all_assigned)) == TOTAL_SIZE
    assert set(all_assigned) == set(range(TOTAL_SIZE))

    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    for name in SPLIT_ORDER:
        rows = []
        for example_id in sorted(split_ids[name]):
            row = row_for(example_id)
            assert row["a"] == example_id // MODULUS
            assert row["b"] == example_id % MODULUS
            assert 0 <= row["target"] < MODULUS
            assert row["target"] == target_for(row["a"], row["b"])
            rows.append(row)
        assert len(rows) == SPLIT_SIZES[name]
        assert len({row["target"] for row in rows}) == MODULUS
        rows_by_split[name] = rows

    files: dict[str, str] = {}
    for name in SPLIT_ORDER:
        files[f"{name}.csv"] = render_csv(SPLIT_COLUMNS, rows_by_split[name])

    combined_rows = [
        {**row, "split": name} for name in SPLIT_ORDER for row in rows_by_split[name]
    ]
    assert len(combined_rows) == TOTAL_SIZE
    files[COMBINED_FILENAME] = render_csv(COMBINED_COLUMNS, combined_rows)
    return files


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_manifest(files: dict[str, str]) -> str:
    file_entries: dict[str, dict[str, Any]] = {}
    for name in [*(f"{split}.csv" for split in SPLIT_ORDER), COMBINED_FILENAME]:
        columns = COMBINED_COLUMNS if name == COMBINED_FILENAME else SPLIT_COLUMNS
        row_count = (
            TOTAL_SIZE
            if name == COMBINED_FILENAME
            else SPLIT_SIZES[name.removesuffix(".csv")]
        )
        file_entries[name] = {
            "rows": row_count,
            "columns": list(columns),
            "sha256": sha256_text(files[name]),
        }

    manifest = {
        "name": "modular_addition_p97",
        "description": "All ordered pairs (a, b) in {0, ..., 96}^2 with target (a + b) mod 97.",
        "modulus": MODULUS,
        "task": "c = (a + b) mod 97",
        "id_rule": "id = a * 97 + b",
        "data_seed": DATA_SEED,
        "split": {
            "method": "random.Random(data_seed).shuffle(list(range(97 * 97))); contiguous slices in order",
            "order": list(SPLIT_ORDER),
            "sizes": dict(SPLIT_SIZES),
        },
        "columns": {
            "split_files": list(SPLIT_COLUMNS),
            "combined": list(COMBINED_COLUMNS),
        },
        "row_order": {
            "split_files": "id ascending",
            "combined": "split in train, validation, test order; then id ascending",
        },
        "files": file_entries,
    }
    return json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"


def write_atomic(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8", newline="")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"output directory (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify existing files against a fresh deterministic render; write nothing",
    )
    args = parser.parse_args()
    data_dir: Path = args.data_dir

    files = build_files()
    manifest = build_manifest(files)
    expected = {**files, MANIFEST_FILENAME: manifest}

    if args.check:
        mismatches = []
        for name, content in expected.items():
            path = data_dir / name
            if not path.exists():
                mismatches.append(f"missing: {path}")
            elif path.read_text(encoding="utf-8", newline="") != content:
                mismatches.append(f"content differs: {path}")
        if mismatches:
            print("\n".join(mismatches))
            return 1
        print(
            f"OK: {len(expected)} files match the deterministic generator in {data_dir}"
        )
        return 0

    data_dir.mkdir(parents=True, exist_ok=True)
    for name, content in expected.items():
        write_atomic(data_dir / name, content)
        print(f"wrote {data_dir / name} ({len(content)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
