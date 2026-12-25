from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import nn

from grokking_modular_addition.config import ProjectConfig, TrainingConfig
from grokking_modular_addition.metrics import (
    EventState,
    evaluate,
    update_events,
    weight_norm,
)
from grokking_modular_addition.model import Transformer


def _training_config() -> TrainingConfig:
    return TrainingConfig(
        train_seeds=(0,),
        weight_decays=(1.0,),
        max_steps=1000,
        eval_every=100,
        memorize_threshold=0.999,
        grok_threshold=0.99,
        grok_consecutive_evals=2,
        early_stop_threshold=0.999,
        early_stop_patience=5,
    )


def test_evaluate_matches_manual_calculation(pilot_config: ProjectConfig) -> None:
    torch.manual_seed(0)
    model = Transformer(pilot_config.model, modulus=pilot_config.data.modulus)
    tokens = torch.tensor([[1, 2, 97], [5, 6, 97], [7, 8, 97]], dtype=torch.int64)
    targets = torch.tensor([3, 11, 15], dtype=torch.int64)
    loss, accuracy = evaluate(model, tokens, targets)
    with torch.no_grad():
        logits = model(tokens)[:, -1, :]
        expected_loss = float(F.cross_entropy(logits, targets).item())
        expected_accuracy = float(
            (logits.argmax(dim=-1) == targets).float().mean().item()
        )
    assert loss == expected_loss
    assert accuracy == expected_accuracy


def test_weight_norm_of_known_weights() -> None:
    layer = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[3.0, 4.0]]))
    assert weight_norm(layer) == 5.0


def test_event_sequence_memorise_then_grok_then_delay() -> None:
    config = _training_config()
    events = EventState()
    update_events(
        events,
        step=0,
        eval_every=100,
        train_accuracy=0.5,
        validation_accuracy=0.10,
        config=config,
    )
    assert events.memorize_step is None
    update_events(
        events,
        step=100,
        eval_every=100,
        train_accuracy=0.999,
        validation_accuracy=0.50,
        config=config,
    )
    assert events.memorize_step == 100
    assert events.grok_step is None
    update_events(
        events,
        step=200,
        eval_every=100,
        train_accuracy=0.9995,
        validation_accuracy=0.991,
        config=config,
    )
    assert events.grok_step is None  # only one eval above threshold so far
    update_events(
        events,
        step=300,
        eval_every=100,
        train_accuracy=0.9998,
        validation_accuracy=0.992,
        config=config,
    )
    assert events.grok_step == 200
    assert events.delay_steps == 100


def test_grok_streak_must_start_at_or_after_memorisation() -> None:
    config = _training_config()
    events = EventState()
    # Validation is already high before the train-accuracy threshold is reached.
    update_events(
        events,
        step=0,
        eval_every=100,
        train_accuracy=0.5,
        validation_accuracy=0.995,
        config=config,
    )
    update_events(
        events,
        step=100,
        eval_every=100,
        train_accuracy=0.999,
        validation_accuracy=0.995,
        config=config,
    )
    assert events.memorize_step == 100
    # The pair (step 0, step 100) cannot be used because its first element is
    # before T_mem; the pair starting at step 100 is confirmed at step 200.
    assert events.grok_step is None
    update_events(
        events,
        step=200,
        eval_every=100,
        train_accuracy=0.999,
        validation_accuracy=0.995,
        config=config,
    )
    assert events.grok_step == 100
    assert events.delay_steps == 0


def test_streaks_reset_and_early_stop_counts_consecutive_evals() -> None:
    config = _training_config()
    events = EventState()
    for step in (0, 100, 200):
        update_events(
            events,
            step=step,
            eval_every=100,
            train_accuracy=0.9999,
            validation_accuracy=0.9995,
            config=config,
        )
    assert events.early_stop_streak == 3
    update_events(
        events,
        step=300,
        eval_every=100,
        train_accuracy=0.9999,
        validation_accuracy=0.5,
        config=config,
    )
    assert events.early_stop_streak == 0
    assert events.grok_consecutive_evals == 0
    assert config.early_stop_patience == 5
    assert replace(config, early_stop_patience=5) == config
