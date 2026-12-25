from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from grokking_modular_addition.analysis import analyze_batch
from grokking_modular_addition.config import ProjectConfig
from grokking_modular_addition.final_test import FinalTestError, final_test
from grokking_modular_addition.formal import run_batch

TinyConfigFactory = Callable[..., ProjectConfig]


def test_tiny_formal_pipeline_from_training_through_analysis(
    tmp_path: Path, make_tiny_config: TinyConfigFactory
) -> None:
    config = make_tiny_config(
        kind="formal",
        max_steps=2,
        eval_every=1,
        weight_decays=(0.0, 1.0),
        train_seeds=(0, 1),
        output_root=tmp_path / "results",
        checkpoint_root=tmp_path / "checkpoints",
    )
    batch = run_batch(config, device_requested="cpu", verbose=False)
    assert batch["status"] == "completed"
    batch_dir = Path(batch["batch_dir"])
    assert len(batch["runs"]) == 4
    assert all(run["status"] == "completed" for run in batch["runs"])
    assert all(run["events"]["memorize_step"] == 0 for run in batch["runs"])
    batch_manifest = json.loads(
        (batch_dir / "batch_manifest.json").read_text(encoding="utf-8")
    )
    assert batch_manifest["status"] == "completed"

    # A second invocation is idempotent: every completed run is skipped.
    repeated = run_batch(config, device_requested="cpu", verbose=False)
    assert repeated["status"] == "completed"
    assert repeated["batch_id"] == batch["batch_id"]

    result = final_test(
        batch_dir,
        device_requested="cpu",
        require_clean_worktree=False,
        verbose=False,
    )
    test_metrics = pd.read_csv(result["test_metrics"])
    assert len(test_metrics) == 8  # 4 runs x (memorize + final)
    assert set(test_metrics["checkpoint"]) == {"memorize", "final"}
    assert test_metrics["test_accuracy"].between(0.0, 1.0).all()
    assert (batch_dir / "test_manifest.json").exists()

    with pytest.raises(FinalTestError, match="already evaluated once|already exist"):
        final_test(
            batch_dir,
            device_requested="cpu",
            require_clean_worktree=False,
            verbose=False,
        )

    analysis = analyze_batch(batch_dir, verbose=False)
    analysis_dir = Path(analysis["analysis_dir"])
    for filename in (
        "run_summary.csv",
        "condition_summary.csv",
        "summary.md",
        "analysis_manifest.json",
    ):
        assert (analysis_dir / filename).exists()
    for filename in (
        "accuracy_curves.png",
        "loss_curves.png",
        "weight_norm.png",
        "event_timeline.png",
    ):
        assert (analysis_dir / "figures" / filename).stat().st_size > 0

    run_summary = pd.read_csv(analysis_dir / "run_summary.csv")
    condition_summary = pd.read_csv(analysis_dir / "condition_summary.csv")
    assert len(run_summary) == 4
    assert len(condition_summary) == 2
    assert set(run_summary["weight_decay"]) == {0.0, 1.0}
    assert run_summary["final_test_accuracy"].notna().all()
    assert run_summary["memorize_test_accuracy"].notna().all()
    summary_text = (analysis_dir / "summary.md").read_text(encoding="utf-8")
    assert "Per-run summary" in summary_text
    assert "accuracy_curves.png" in summary_text
