from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = ROOT / "analysis"
MODULUS = 97
SPLIT_NAMES = ("train", "validation", "test")


def test_eda_artifacts_are_up_to_date() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "analyze_data.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (ANALYSIS_DIR / "data_profile.json").is_file()
    assert (ANALYSIS_DIR / "data_profile.md").is_file()
    assert (ANALYSIS_DIR / "figures" / "target_distribution.png").stat().st_size > 0


def test_profile_is_internally_consistent() -> None:
    profile = json.loads(
        (ANALYSIS_DIR / "data_profile.json").read_text(encoding="utf-8")
    )
    assert profile["dataset"] == "modular_addition_p97"
    assert profile["modulus"] == MODULUS
    assert profile["split_order"] == list(SPLIT_NAMES)
    assert all(profile["integrity_checks"].values())

    splits = profile["splits"]
    assert splits["all"]["rows"] == MODULUS * MODULUS
    assert sum(splits[name]["rows"] for name in SPLIT_NAMES) == MODULUS * MODULUS
    assert splits["all"]["target_counts"] == [MODULUS] * MODULUS
    assert splits["all"]["target_count_std"] == 0.0
    assert splits["all"]["missing_values"] == 0
    assert splits["all"]["duplicate_rows"] == 0

    for name in (*SPLIT_NAMES, "all"):
        stats = splits[name]
        assert stats["rows"] == stats["unique_ids"] == stats["unique_pairs"]
        assert len(stats["target_counts"]) == MODULUS
        assert sum(stats["target_counts"]) == stats["rows"]
        assert min(stats["target_counts"]) == stats["target_count_min"]
        assert max(stats["target_counts"]) == stats["target_count_max"]
        assert len(stats["a_counts"]) == MODULUS
        assert len(stats["b_counts"]) == MODULUS
        assert sum(stats["a_counts"]) == stats["rows"]
        assert sum(stats["b_counts"]) == stats["rows"]
        assert stats["distinct_operand_a"] == MODULUS
        assert stats["distinct_operand_b"] == MODULUS
        assert (
            stats["diagonal_examples"] + stats["off_diagonal_examples"] == stats["rows"]
        )

    report = (ANALYSIS_DIR / "data_profile.md").read_text(encoding="utf-8")
    assert "## Target-class distribution" in report
    assert "figures/target_distribution.png" in report
    assert "| Validation |" in report
