from __future__ import annotations

import csv
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODULUS = 97
SPLIT_NAMES = ("train", "validation", "test")
SPLIT_SIZES = {"train": 2823, "validation": 941, "test": 5645}
SPLIT_COLUMNS = ["id", "a", "b", "target"]
COMBINED_FILENAME = "modular_addition_p97.csv"
COMBINED_COLUMNS = [*SPLIT_COLUMNS, "split"]

IntRow = dict[str, int]


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    return fieldnames, rows


@pytest.fixture(scope="module")
def split_rows() -> dict[str, list[IntRow]]:
    tables: dict[str, list[IntRow]] = {}
    for name in SPLIT_NAMES:
        fieldnames, raw_rows = read_csv_rows(DATA_DIR / f"{name}.csv")
        assert fieldnames == SPLIT_COLUMNS
        tables[name] = [
            {column: int(row[column]) for column in SPLIT_COLUMNS} for row in raw_rows
        ]
    return tables


def test_split_files_have_expected_sizes_and_integer_ranges(
    split_rows: dict[str, list[IntRow]],
) -> None:
    for name in SPLIT_NAMES:
        rows = split_rows[name]
        assert len(rows) == SPLIT_SIZES[name]
        for row in rows:
            assert 0 <= row["id"] < MODULUS * MODULUS
            assert 0 <= row["a"] < MODULUS
            assert 0 <= row["b"] < MODULUS
            assert 0 <= row["target"] < MODULUS


def test_every_pair_appears_once_with_the_correct_target(
    split_rows: dict[str, list[IntRow]],
) -> None:
    rows = [row for name in SPLIT_NAMES for row in split_rows[name]]
    assert len(rows) == MODULUS * MODULUS
    assert sorted(row["id"] for row in rows) == list(range(MODULUS * MODULUS))
    assert len({(row["a"], row["b"]) for row in rows}) == MODULUS * MODULUS
    assert {(row["a"], row["b"]) for row in rows} == {
        (a, b) for a in range(MODULUS) for b in range(MODULUS)
    }
    for row in rows:
        assert row["id"] == row["a"] * MODULUS + row["b"]
        assert row["target"] == (row["a"] + row["b"]) % MODULUS


def test_split_membership_is_fixed_by_data_seed(
    split_rows: dict[str, list[IntRow]],
) -> None:
    shuffled_ids = list(range(MODULUS * MODULUS))
    random.Random(2025).shuffle(shuffled_ids)
    train_end = SPLIT_SIZES["train"]
    validation_end = train_end + SPLIT_SIZES["validation"]
    expected_ids = {
        "train": set(shuffled_ids[:train_end]),
        "validation": set(shuffled_ids[train_end:validation_end]),
        "test": set(shuffled_ids[validation_end:]),
    }
    for name in SPLIT_NAMES:
        assert {row["id"] for row in split_rows[name]} == expected_ids[name]
    sets = [set(expected_ids[name]) for name in SPLIT_NAMES]
    assert all(
        sets[i].isdisjoint(sets[j])
        for i in range(len(sets))
        for j in range(i + 1, len(sets))
    )
    assert set().union(*sets) == set(range(MODULUS * MODULUS))


def test_each_split_contains_all_target_classes(
    split_rows: dict[str, list[IntRow]],
) -> None:
    for name in SPLIT_NAMES:
        assert {row["target"] for row in split_rows[name]} == set(range(MODULUS))


def test_split_files_are_sorted_and_combined_file_is_exact_merge(
    split_rows: dict[str, list[IntRow]],
) -> None:
    for name in SPLIT_NAMES:
        ids = [row["id"] for row in split_rows[name]]
        assert ids == sorted(ids)

    fieldnames, raw_combined = read_csv_rows(DATA_DIR / COMBINED_FILENAME)
    assert fieldnames == COMBINED_COLUMNS
    assert len(raw_combined) == MODULUS * MODULUS

    split_rank = {name: rank for rank, name in enumerate(SPLIT_NAMES)}
    labels = [row["split"] for row in raw_combined]
    assert set(labels) == set(SPLIT_NAMES)
    assert [split_rank[label] for label in labels] == sorted(
        split_rank[label] for label in labels
    )

    combined: list[dict[str, Any]] = [
        {
            **{column: int(row[column]) for column in SPLIT_COLUMNS},
            "split": row["split"],
        }
        for row in raw_combined
    ]
    expected = [
        {**row, "split": name} for name in SPLIT_NAMES for row in split_rows[name]
    ]
    assert combined == expected


def test_manifest_matches_the_generated_csv_bytes() -> None:
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["modulus"] == MODULUS
    assert manifest["data_seed"] == 2025
    assert manifest["split"]["order"] == list(SPLIT_NAMES)
    assert manifest["split"]["sizes"] == SPLIT_SIZES
    expected_files = {
        *(f"{name}.csv" for name in SPLIT_NAMES),
        COMBINED_FILENAME,
    }
    assert set(manifest["files"]) == expected_files

    for name, entry in manifest["files"].items():
        raw = (DATA_DIR / name).read_bytes()
        assert b"\r\n" not in raw
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
        assert raw.count(b"\n") - 1 == entry["rows"]
        expected_columns = (
            COMBINED_COLUMNS if name == COMBINED_FILENAME else SPLIT_COLUMNS
        )
        assert entry["columns"] == expected_columns


def test_generator_check_passes() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "generate_data.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
