"""A small decoder-only Transformer for modular addition.

The architecture follows the working reference configuration described in the
README: one pre-LayerNorm block, four causal attention heads, GELU MLP, learned
token/position embeddings, and a linear output head over the 97 answers.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import ModelConfig


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention using PyTorch's scaled dot-product attention."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.max_seq_len = config.max_seq_len
        self.n_heads = config.n_heads
        self.d_head = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        batch, seq_len, width = x.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"sequence length {seq_len} exceeds configured max {self.max_seq_len}"
            )
        qkv = self.qkv(x)
        q, k, v = qkv.split(width, dim=-1)
        q = q.view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        # PyTorch builds the causal mask, applies 1/sqrt(d_head) scaling, softmax
        # and the value-weighted sum; is_causal=True blocks all future tokens.
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True
        )
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, width)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.up = nn.Linear(config.d_model, config.d_mlp)
        self.down = nn.Linear(config.d_mlp, config.d_model)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.gelu(self.up(x)))


class Block(nn.Module):
    """Pre-LayerNorm residual block: attention then MLP."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class Transformer(nn.Module):
    """Token + position embeddings -> blocks -> LayerNorm -> 97-class logits."""

    def __init__(self, config: ModelConfig, modulus: int = 97) -> None:
        super().__init__()
        self.config = config
        # The task fixes p = 97; token IDs are 0..96 for digits and 97 for "=".
        self.modulus = modulus
        vocab_size = modulus + 1
        if config.max_seq_len != 3:
            # The output head indexes the final position; a different length
            # would be a different task/protocol and is not implemented.
            raise ValueError("this experiment requires max_seq_len == 3")
        self.tok_emb = nn.Embedding(vocab_size, config.d_model)
        self.pos_emb = nn.Parameter(torch.empty(config.max_seq_len, config.d_model))
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        self.ln_f = nn.LayerNorm(config.d_model)
        self.unembed = nn.Linear(config.d_model, modulus, bias=False)
        self.apply(self._init_weights)
        nn.init.normal_(self.pos_emb, std=0.02)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, tokens: Tensor) -> Tensor:
        """Return logits for every position: (batch, seq_len, 97)."""

        seq_len = tokens.shape[1]
        x = self.tok_emb(tokens) + self.pos_emb[:seq_len]
        for block in self.blocks:
            x = block(x)
        return self.unembed(self.ln_f(x))


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
