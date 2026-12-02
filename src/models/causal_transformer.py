"""Causal temporal attention with absolute arrival indices and right padding."""

import math

import torch
from torch import nn

from .config import ModelConfig


def arrival_positions(steps, width, device, dtype):
    positions = torch.arange(1, steps + 1, device=device, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(torch.arange(0, width, 2, device=device, dtype=torch.float32)
                            * (-math.log(10000.0) / width))
    values = torch.zeros(steps, width, device=device, dtype=torch.float32)
    values[:, 0::2] = torch.sin(positions * frequencies)
    values[:, 1::2] = torch.cos(positions * frequencies)
    return values.to(dtype=dtype)


class TemporalBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.temporal_dim
        self.attention_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, config.temporal_heads,
                                                dropout=config.dropout, batch_first=True)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, config.temporal_feedforward), nn.GELU(), nn.Dropout(config.dropout),
            nn.Linear(config.temporal_feedforward, width), nn.Dropout(config.dropout),
        )

    def forward(self, values, causal_mask, valid_steps):
        normalized = self.attention_norm(values)
        attended, _ = self.attention(normalized, normalized, normalized,
                                     attn_mask=causal_mask, key_padding_mask=~valid_steps,
                                     need_weights=False)
        values = values + self.attention_dropout(attended)
        values = values + self.feedforward(self.feedforward_norm(values))
        return values.masked_fill(~valid_steps.unsqueeze(-1), 0)


class CausalStrokeTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.input_projection = nn.Linear(2 * config.feature_dim, config.temporal_dim)
        self.layers = nn.ModuleList(TemporalBlock(config) for _ in range(config.temporal_layers))
        self.output_norm = nn.LayerNorm(config.temporal_dim)

    def forward(self, features, blank_features, valid_steps):
        if features.ndim != 3 or features.shape[-1] != self.config.feature_dim:
            raise ValueError("Expected frame features [B,T,feature_dim].")
        if blank_features.shape != (features.shape[0], self.config.feature_dim):
            raise ValueError("Expected encoded blank features [B,feature_dim].")
        previous = torch.cat((blank_features.unsqueeze(1), features[:, :-1]), dim=1)
        observed_delta = (features - previous).masked_fill(~valid_steps.unsqueeze(-1), 0)
        values = self.input_projection(torch.cat((features, observed_delta), dim=-1))
        values = values + arrival_positions(features.shape[1], self.config.temporal_dim,
                                             values.device, values.dtype)
        values = values.masked_fill(~valid_steps.unsqueeze(-1), 0)
        # PyTorch MultiheadAttention: True means this key is forbidden.
        causal_mask = torch.ones(features.shape[1], features.shape[1], device=features.device,
                                 dtype=torch.bool).triu(diagonal=1)
        for layer in self.layers:
            values = layer(values, causal_mask, valid_steps)
        states = self.output_norm(values).masked_fill(~valid_steps.unsqueeze(-1), 0)
        return states, observed_delta
