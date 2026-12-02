"""Trainable CNN + causal Transformer + future-difference decoder and classifier."""

from dataclasses import dataclass

import torch
from torch import nn

from .causal_transformer import CausalStrokeTransformer
from .config import ModelConfig
from .frame_encoder import build_frame_encoder, encode_sequence
from .target_encoder import FrozenTargetEncoder


@dataclass
class SketchOutput:
    features: torch.Tensor
    observed_delta: torch.Tensor
    states: torch.Tensor
    logits: torch.Tensor
    future_deltas: torch.Tensor | None
    state_features: torch.Tensor | None = None


class FutureDeltaDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.max_horizon = config.max_horizon
        self.horizon_embedding = nn.Embedding(config.max_horizon, config.horizon_embedding_dim)
        self.network = nn.Sequential(
            nn.Linear(config.temporal_dim + config.horizon_embedding_dim, config.decoder_hidden),
            nn.GELU(), nn.Linear(config.decoder_hidden, config.feature_dim),
        )

    def forward(self, states):
        horizons = self.horizon_embedding.weight.reshape(1, 1, self.max_horizon, -1)
        horizons = horizons.expand(*states.shape[:2], -1, -1)
        current = states.unsqueeze(2).expand(-1, -1, self.max_horizon, -1)
        # No output activation: signed future differences are required.
        return self.network(torch.cat((current, horizons), dim=-1))


class SketchModel(nn.Module):
    def __init__(self, config=ModelConfig(), *, initialize_pretrained=True):
        super().__init__()
        self.config = config
        self.frame_encoder = build_frame_encoder(config,initialize_pretrained=initialize_pretrained)
        self.temporal = CausalStrokeTransformer(config)
        self.future_decoder = FutureDeltaDecoder(config)
        self.classifier = nn.Sequential(nn.LayerNorm(config.temporal_dim),
                                        nn.Linear(config.temporal_dim, config.num_classes))
        self.warmup_classifier = nn.Sequential(nn.LayerNorm(config.feature_dim),
                                               nn.Linear(config.feature_dim, config.num_classes))
        # A readout into the fixed visual target coordinates anchors temporal
        # continuity; smoothing an unanchored latent could collapse its scale.
        self.state_readout = nn.Sequential(nn.LayerNorm(config.temporal_dim),
                                           nn.Linear(config.temporal_dim, config.feature_dim))
        self.target = FrozenTargetEncoder(self.frame_encoder)

    def image_logits(self, frames, valid_steps):
        features = encode_sequence(self.frame_encoder, frames, valid_steps)
        return self.warmup_classifier(features).masked_fill(~valid_steps.unsqueeze(-1), 0)

    def forward(self, frames, valid_steps=None, *, predict_future=True, readout_state=None):
        if valid_steps is None:
            valid_steps = torch.ones(frames.shape[:2], dtype=torch.bool, device=frames.device)
        features = encode_sequence(self.frame_encoder, frames, valid_steps)
        # The first observed difference starts from E_theta(blank), never a zero vector.
        blank = frames.new_zeros(1, self.config.in_channels, self.config.image_size, self.config.image_size)
        blank_features = self.frame_encoder(blank).expand(frames.shape[0], -1)
        states, observed_delta = self.temporal(features, blank_features, valid_steps)
        logits = self.classifier(states).masked_fill(~valid_steps.unsqueeze(-1), 0)
        future = self.future_decoder(states) if predict_future else None
        if future is not None:
            future = future.masked_fill(~valid_steps[:, :, None, None], 0)
        if readout_state is None:
            readout_state = predict_future
        state_features = (self.state_readout(states).masked_fill(~valid_steps.unsqueeze(-1), 0)
                          if readout_state else None)
        return SketchOutput(features, observed_delta, states, logits, future, state_features)

    def optimizer_groups(self, stage, learning_rate, head_learning_rate=None, *, backbone_learning_rate=None):
        pretrained = self.frame_encoder.pretrained_parameters()
        new_encoder = self.frame_encoder.new_parameters()
        groups = ([{"params":pretrained,"lr":backbone_learning_rate or learning_rate}]
                  if pretrained else [])
        if stage == "warmup":
            return groups + [{"params":new_encoder + list(self.warmup_classifier.parameters()),
                              "lr":head_learning_rate or learning_rate}]
        shared = new_encoder + list(self.temporal.parameters())
        if stage == "pretrain":
            return groups + [{"params": shared + list(self.future_decoder.parameters()) + list(self.state_readout.parameters()),
                     "lr": learning_rate}]
        if stage == "finetune":
            return groups + [{"params": shared, "lr": learning_rate},
                    {"params": list(self.classifier.parameters()) + list(self.future_decoder.parameters())
                               + list(self.state_readout.parameters()),
                     "lr": head_learning_rate or learning_rate}]
        raise ValueError(f"Unknown stage: {stage}")
