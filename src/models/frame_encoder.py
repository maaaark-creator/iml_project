"""Frame-local CNN: no batch or time statistics enter an individual prefix."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig


def check_sequence(frames, valid_steps):
    if frames.ndim != 5:
        raise ValueError("frames must have shape [B,T,C,H,W].")
    if valid_steps.dtype != torch.bool or tuple(valid_steps.shape) != tuple(frames.shape[:2]):
        raise ValueError("valid_steps must be a bool tensor with shape [B,T].")
    if frames.shape[1] == 0 or not bool(valid_steps[:, 0].all()):
        raise ValueError("Every drawing must contain at least one valid prefix.")
    if bool((valid_steps[:, 1:] & ~valid_steps[:, :-1]).any()):
        raise ValueError("Only right padding is supported; valid time steps must be contiguous.")


def encode_sequence(encoder, frames, valid_steps):
    check_sequence(frames, valid_steps)
    # Padding is never sent through the CNN, including nonfinite padding values.
    features = encoder(frames[valid_steps])
    output = features.new_zeros(*frames.shape[:2], features.shape[-1])
    output[valid_steps] = features
    return output


class CNNFrameEncoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        blocks = []
        previous = config.in_channels
        for channels in config.cnn_channels:
            blocks.append(nn.Sequential(
                nn.Conv2d(previous, channels, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(config.normalization_groups, channels),
                nn.GELU(),
            ))
            previous = channels
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((config.spatial_grid, config.spatial_grid))
        self.spatial_projection = nn.Conv2d(previous, config.spatial_channels, kernel_size=1)

    def forward_map(self, images):
        expected = (self.config.in_channels, self.config.image_size, self.config.image_size)
        if images.ndim != 4 or tuple(images.shape[1:]) != expected:
            raise ValueError(f"Expected image shape [N,{expected}], got {tuple(images.shape)}.")
        return self.spatial_projection(self.pool(self.blocks(images)))

    def forward(self, images):
        # Channel-first flattening keeps 32 channels x 4 x 4 positions = 512.
        return self.forward_map(images).flatten(1)

    def pretrained_parameters(self):
        return []

    def new_parameters(self):
        return list(self.parameters())


class ConvNeXtFrameEncoder(nn.Module):
    """Official ImageNet ConvNeXt features with a sketch-specific spatial head."""

    def __init__(self, config: ModelConfig, *, initialize_pretrained=True):
        super().__init__()
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

        self.config = config
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if initialize_pretrained else None
        # No row-wise stochastic depth: the same observed image must not depend
        # on how many future frames happen to be batched alongside it.
        network = convnext_tiny(weights=weights, progress=False, stochastic_depth_prob=0.0)
        self.backbone = network.features
        self.pool = nn.AdaptiveAvgPool2d((config.spatial_grid, config.spatial_grid))
        self.spatial_projection = nn.Conv2d(768, config.spatial_channels, kernel_size=1)
        self.register_buffer("input_mean", torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
        self.register_buffer("input_std", torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))

    def normalize_images(self, images):
        # Data stays black-background/white-ink for rendering and augmentation.
        # ConvNeXt receives white paper/dark ink, copied into the three original
        # pretrained channels and normalized without bbox cropping/resizing.
        rgb = (1 - images).expand(-1,3,-1,-1)
        return (rgb - self.input_mean) / self.input_std

    def _forward_chunk(self, images):
        return self.spatial_projection(self.pool(self.backbone(self.normalize_images(images))))

    def forward_map(self, images):
        expected = (self.config.in_channels,self.config.image_size,self.config.image_size)
        if images.ndim != 4 or tuple(images.shape[1:]) != expected:
            raise ValueError(f"Expected images [N,{expected}], got {tuple(images.shape)}.")
        result = []
        for chunk in images.split(self.config.encoder_frame_chunk_size):
            if self.training and torch.is_grad_enabled() and self.config.encoder_gradient_checkpointing:
                result.append(checkpoint(self._forward_chunk,chunk,use_reentrant=False))
            else:
                result.append(self._forward_chunk(chunk))
        return torch.cat(result,dim=0)

    def forward(self, images):
        return self.forward_map(images).flatten(1)

    def pretrained_parameters(self):
        return list(self.backbone.parameters())

    def new_parameters(self):
        return list(self.spatial_projection.parameters())


def build_frame_encoder(config, *, initialize_pretrained=True):
    if config.encoder_type == "convnext_tiny":
        return ConvNeXtFrameEncoder(config,initialize_pretrained=initialize_pretrained)
    return CNNFrameEncoder(config)
