"""Compact dense RankMixer building blocks adapted from arXiv:2507.15551.

This module implements the paper's parameter-free multi-head token mixing and
independent per-token GELU FFNs. It intentionally excludes Sparse-MoE and the
industrial serving optimizations that cannot be validated on KuaiRand-Pure.
"""

from __future__ import annotations

import torch
from torch import nn


class RankMixerTokenMixing(nn.Module):
    """Shape-preserving parameter-free token mixing with H equal to T."""

    def __init__(self, num_tokens: int, token_dim: int) -> None:
        super().__init__()
        if num_tokens <= 1:
            raise ValueError("RankMixer requires at least two tokens")
        if token_dim % num_tokens != 0:
            raise ValueError(
                f"token_dim={token_dim} must be divisible by num_tokens={num_tokens}"
            )
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.head_dim = token_dim // num_tokens

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3:
            raise ValueError(f"expected [batch, tokens, dim], got {tuple(inputs.shape)}")
        batch, tokens, dimension = inputs.shape
        if tokens != self.num_tokens or dimension != self.token_dim:
            raise ValueError(
                f"expected [batch, {self.num_tokens}, {self.token_dim}], got {tuple(inputs.shape)}"
            )
        split = inputs.reshape(batch, tokens, self.num_tokens, self.head_dim)
        return split.transpose(1, 2).contiguous().reshape(batch, self.num_tokens, self.token_dim)


class PerTokenFFN(nn.Module):
    """A separate two-layer GELU FFN for every semantic token."""

    def __init__(self, num_tokens: int, token_dim: int, expansion: int = 2) -> None:
        super().__init__()
        if expansion <= 0:
            raise ValueError("expansion must be positive")
        hidden_dim = token_dim * expansion
        self.weight_up = nn.Parameter(torch.empty(num_tokens, token_dim, hidden_dim))
        self.bias_up = nn.Parameter(torch.zeros(num_tokens, hidden_dim))
        self.weight_down = nn.Parameter(torch.empty(num_tokens, hidden_dim, token_dim))
        self.bias_down = nn.Parameter(torch.zeros(num_tokens, token_dim))
        self.activation = nn.GELU()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for token in range(self.weight_up.shape[0]):
            nn.init.xavier_uniform_(self.weight_up[token])
            nn.init.xavier_uniform_(self.weight_down[token])

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        token_major = inputs.transpose(0, 1)
        hidden = torch.bmm(token_major, self.weight_up).transpose(0, 1) + self.bias_up
        hidden = self.activation(hidden)
        outputs = torch.bmm(hidden.transpose(0, 1), self.weight_down).transpose(0, 1)
        return outputs + self.bias_down


class CompactRankMixerBlock(nn.Module):
    """Post-norm RankMixer block following equations 1 and 6–9 of the paper."""

    def __init__(
        self,
        num_tokens: int,
        token_dim: int,
        expansion: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.token_mixing = RankMixerTokenMixing(num_tokens, token_dim)
        self.per_token_ffn = PerTokenFFN(num_tokens, token_dim, expansion)
        self.norm_mixing = nn.LayerNorm(token_dim)
        self.norm_ffn = nn.LayerNorm(token_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        mixed = self.norm_mixing(inputs + self.dropout(self.token_mixing(inputs)))
        return self.norm_ffn(mixed + self.dropout(self.per_token_ffn(mixed)))
