"""CNN-based future-difference MAE and causal sketch classification."""

from .config import ModelConfig
from .sketch_model import SketchModel

__all__ = ["ModelConfig", "SketchModel"]
