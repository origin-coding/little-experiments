from __future__ import annotations

import torch

from grokking_modular_addition.config import ProjectConfig
from grokking_modular_addition.model import Transformer, trainable_parameter_count


def test_parameter_count_and_logit_shape(pilot_config: ProjectConfig) -> None:
    model = Transformer(pilot_config.model, modulus=pilot_config.data.modulus)
    assert trainable_parameter_count(model) == 223_360
    tokens = torch.tensor([[1, 2, 97], [5, 6, 97]], dtype=torch.int64)
    logits = model(tokens)
    assert logits.shape == (2, 3, 97)
    assert bool(torch.isfinite(logits).all())


def test_causal_mask_blocks_information_from_future_tokens(
    pilot_config: ProjectConfig,
) -> None:
    torch.manual_seed(0)
    model = Transformer(pilot_config.model, modulus=pilot_config.data.modulus)
    model.eval()
    tokens = torch.tensor([[1, 2, 97]], dtype=torch.int64)
    changed_operands = torch.tensor([[50, 70, 97]], dtype=torch.int64)
    changed_future = torch.tensor([[1, 2, 96]], dtype=torch.int64)
    with torch.no_grad():
        base = model(tokens)
        changed_early = model(changed_operands)
        changed_last = model(changed_future)
    # Changing tokens at position 0 or 1 may affect later positions, but the two
    # earlier queries cannot see position 2.
    assert torch.allclose(base[:, :2], changed_last[:, :2])
    # Changing an operand must change the answer position (the model is not constant).
    assert not torch.allclose(base[:, -1], changed_early[:, -1])
    # And the final logits can see the final token, so they do change here.
    assert not torch.allclose(base[:, -1], changed_last[:, -1])


def test_initialisation_is_seeded(pilot_config: ProjectConfig) -> None:
    torch.manual_seed(123)
    first = Transformer(pilot_config.model, modulus=pilot_config.data.modulus)
    torch.manual_seed(123)
    second = Transformer(pilot_config.model, modulus=pilot_config.data.modulus)
    for left, right in zip(
        first.state_dict().values(), second.state_dict().values(), strict=True
    ):
        assert torch.equal(left, right)
