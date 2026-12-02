"""Independent frozen target space, calibrated on clean model_train prefixes."""

from copy import deepcopy
import hashlib

import torch
from torch import nn

from .frame_encoder import check_sequence


class FrozenTargetEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = deepcopy(encoder).requires_grad_(False).eval()
        channels = encoder.config.spatial_channels
        self.register_buffer("channel_mean", torch.zeros(1, channels, 1, 1))
        self.register_buffer("channel_std", torch.ones(1, channels, 1, 1))
        self.register_buffer("statistics_ready", torch.tensor(False))

    def train(self, mode=True):
        # Calling the enclosing model.train() must never unfreeze target behavior.
        super().train(False)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def freeze_from(self, online_encoder):
        self.encoder.load_state_dict(online_encoder.state_dict())
        self.encoder.requires_grad_(False).eval()
        self.channel_mean.zero_()
        self.channel_std.fill_(1)
        self.statistics_ready.fill_(False)

    @torch.no_grad()
    def calibrate(self, loader, device):
        self.eval()
        channels = self.channel_mean.shape[1]
        first = torch.zeros(channels, dtype=torch.float64, device=device)
        second = torch.zeros_like(first)
        parent_count = 0
        for batch in loader:
            if any(split != "model_train" for split in batch["split"]):
                raise ValueError("Target statistics must use only clean model_train drawings.")
            frames = batch["frames"].to(device)
            valid = batch["valid_steps"].to(device)
            check_sequence(frames, valid)
            maps = self.encoder.forward_map(frames[valid]).double()
            weights = (1.0 / valid.sum(1).double()).unsqueeze(1).expand_as(valid)[valid]
            first += (maps.mean(dim=(2, 3)) * weights.unsqueeze(1)).sum(0)
            second += (maps.square().mean(dim=(2, 3)) * weights.unsqueeze(1)).sum(0)
            parent_count += frames.shape[0]
        if parent_count == 0:
            raise ValueError("Cannot calibrate on an empty loader.")
        mean = first / parent_count
        variance = (second / parent_count - mean.square()).clamp_min(0)
        std = variance.sqrt().clamp_min(self.encoder.config.target_std_floor)
        self.channel_mean.copy_(mean.reshape_as(self.channel_mean))
        self.channel_std.copy_(std.reshape_as(self.channel_std))
        self.statistics_ready.fill_(True)
        return parent_count

    @torch.no_grad()
    def forward(self, frames, valid_steps):
        if not bool(self.statistics_ready):
            raise RuntimeError("Warm up the CNN, freeze its target copy, and calibrate target statistics first.")
        check_sequence(frames, valid_steps)
        maps = self.encoder.forward_map(frames[valid_steps])
        normalized = ((maps - self.channel_mean) / self.channel_std).flatten(1)
        values = normalized.new_zeros(*frames.shape[:2], normalized.shape[-1])
        values[valid_steps] = normalized
        return values

    def fingerprint(self):
        checksum = hashlib.sha256()
        for name, tensor in sorted(self.state_dict().items()):
            checksum.update(name.encode("utf-8"))
            checksum.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return checksum.hexdigest()
