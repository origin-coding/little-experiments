"""Loss/accuracy evaluation, weight norm, and event-state bookkeeping."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import TrainingConfig


@torch.no_grad()
def evaluate(model: nn.Module, tokens: Tensor, targets: Tensor) -> tuple[float, float]:
    """Cross-entropy loss and accuracy using logits at the final ``=`` slot."""

    was_training = model.training
    model.eval()
    try:
        logits = model(tokens)[:, -1, :]
        loss = F.cross_entropy(logits, targets)
        accuracy = (logits.argmax(dim=-1) == targets).float().mean()
        return float(loss.item()), float(accuracy.item())
    finally:
        model.train(was_training)


@torch.no_grad()
def weight_norm(model: nn.Module) -> float:
    """Total L2 norm of all trainable parameters (a secondary diagnostic)."""

    total = torch.zeros((), dtype=torch.float64, device=next(model.parameters()).device)
    for parameter in model.parameters():
        total = total + parameter.detach().double().pow(2).sum()
    return float(torch.sqrt(total).item())


@dataclass
class EventState:
    """Step markers and streaks derived only from train/validation evaluations."""

    memorize_step: int | None = None
    grok_step: int | None = None
    grok_consecutive_evals: int = 0
    early_stop_streak: int = 0

    @property
    def delay_steps(self) -> int | None:
        if self.memorize_step is None or self.grok_step is None:
            return None
        return self.grok_step - self.memorize_step

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EventState:
        return cls(
            memorize_step=data.get("memorize_step"),
            grok_step=data.get("grok_step"),
            grok_consecutive_evals=int(data.get("grok_consecutive_evals", 0)),
            early_stop_streak=int(data.get("early_stop_streak", 0)),
        )


def update_events(
    events: EventState,
    *,
    step: int,
    eval_every: int,
    train_accuracy: float,
    validation_accuracy: float,
    config: TrainingConfig,
) -> None:
    """Advance ``events`` after one evaluation.

    T_mem: first evaluation with train accuracy >= memorize_threshold.
    T_grok: first of ``grok_consecutive_evals`` consecutive evaluations with
    validation accuracy >= grok_threshold, provided that first step is not
    before T_mem. A streak that began before memorisation therefore cannot
    backdate T_grok before T_mem.
    """

    if events.memorize_step is None and train_accuracy >= config.memorize_threshold:
        events.memorize_step = step

    if validation_accuracy >= config.grok_threshold:
        events.grok_consecutive_evals += 1
    else:
        events.grok_consecutive_evals = 0

    if events.grok_step is None and events.memorize_step is not None:
        needed = config.grok_consecutive_evals
        if events.grok_consecutive_evals >= needed:
            candidate = step - (needed - 1) * eval_every
            if candidate >= events.memorize_step:
                events.grok_step = candidate

    if validation_accuracy >= config.early_stop_threshold:
        events.early_stop_streak += 1
    else:
        events.early_stop_streak = 0
