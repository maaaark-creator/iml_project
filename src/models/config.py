from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    encoder_type: str = "small_cnn"
    pretrained_weights: str = "IMAGENET1K_V1"
    encoder_frame_chunk_size: int = 8
    encoder_gradient_checkpointing: bool = True
    image_size: int = 64
    in_channels: int = 1
    cnn_channels: tuple = (32, 64, 96, 128)
    normalization_groups: int = 8
    spatial_grid: int = 4
    spatial_channels: int = 32
    temporal_dim: int = 128
    temporal_layers: int = 3
    temporal_heads: int = 4
    temporal_feedforward: int = 512
    dropout: float = 0.1
    decoder_hidden: int = 256
    horizon_embedding_dim: int = 32
    max_horizon: int = 3
    num_classes: int = 15
    target_std_floor: float = 1e-4

    def __post_init__(self):
        if self.encoder_type not in ("small_cnn", "convnext_tiny"):
            raise ValueError("encoder_type must be small_cnn or convnext_tiny.")
        if self.encoder_frame_chunk_size < 1:
            raise ValueError("encoder_frame_chunk_size must be positive.")
        if self.encoder_type == "convnext_tiny" and (self.in_channels != 1 or self.image_size < 32):
            raise ValueError("ConvNeXt sketch input must be single-channel and at least 32x32.")
        if self.encoder_type == "convnext_tiny" and self.pretrained_weights != "IMAGENET1K_V1":
            raise ValueError("The verified ConvNeXt initialization is IMAGENET1K_V1.")
        if not self.cnn_channels or any(c % self.normalization_groups for c in self.cnn_channels):
            raise ValueError("Each CNN channel count must be divisible by normalization_groups.")
        if self.temporal_dim % self.temporal_heads or self.temporal_dim % 2:
            raise ValueError("temporal_dim must be even and divisible by temporal_heads.")
        if self.max_horizon < 1 or self.temporal_layers < 1 or self.target_std_floor <= 0:
            raise ValueError("Invalid horizon, depth, or target normalization floor.")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0,1).")

    @property
    def feature_dim(self):
        return self.spatial_channels * self.spatial_grid ** 2

    def to_dict(self):
        return asdict(self)

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
