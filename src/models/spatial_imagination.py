"""Multi-modal vector futures and an image classifier that can inspect their layout."""

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from .frame_encoder import build_frame_encoder


@dataclass(frozen=True)
class ImaginationConfig:
    num_candidates: int = 6
    future_strokes: int = 3
    points_per_stroke: int = 16
    context_dim: int = 256
    mode_dim: int = 32
    decoder_dim: int = 256
    raster_size: int = 32
    candidate_dim: int = 128
    coordinate_limit: float = 1.5
    min_std: float = 0.02
    max_std: float = 0.5
    raster_line_sigma: float = 0.045

    def __post_init__(self):
        if min(self.num_candidates, self.future_strokes, self.context_dim, self.mode_dim,
               self.decoder_dim, self.candidate_dim) < 1:
            raise ValueError("Candidate counts, horizons and network widths must be positive.")
        if self.points_per_stroke < 2 or self.raster_size < 8:
            raise ValueError("Use at least two stroke points and an 8x8 candidate raster.")
        if not 0 < self.min_std < self.max_std or self.coordinate_limit < 1 or self.raster_line_sigma <= 0:
            raise ValueError("Invalid coordinate, density, or rendering scale.")

    def to_dict(self):
        return asdict(self)


@dataclass
class SpatialPrediction:
    means: torch.Tensor                 # [observations, modes, future strokes, points, xy]
    log_stds: torch.Tensor              # One isotropic point scale per mode/stroke.
    mixture_logits: torch.Tensor
    count_logits: torch.Tensor          # 0, 1, ..., K-1, at least K future strokes.


@dataclass
class ImaginationOutput:
    logits: torch.Tensor
    base_logits: torch.Tensor
    prediction: SpatialPrediction | None
    candidate_weights: torch.Tensor | None = None
    candidate_images: torch.Tensor | None = None


class SpatialFutureDecoder(nn.Module):
    """Each categorical mode produces one coherent autoregressive stroke trajectory."""

    def __init__(self, feature_dim, config):
        super().__init__()
        self.config = config
        self.context = nn.Sequential(nn.LayerNorm(feature_dim + 1), nn.Linear(feature_dim + 1, config.context_dim), nn.GELU())
        self.modes = nn.Embedding(config.num_candidates, config.mode_dim)
        self.horizons = nn.Embedding(config.future_strokes, 16)
        self.initial = nn.Linear(config.context_dim + config.mode_dim, config.decoder_dim)
        self.recurrent = nn.GRUCell(config.points_per_stroke * 2 + 16, config.decoder_dim)
        self.coordinates = nn.Linear(config.decoder_dim, config.points_per_stroke * 2)
        self.scale = nn.Linear(config.decoder_dim, 1)
        self.count = nn.Linear(config.decoder_dim, config.future_strokes + 1)
        self.mixture = nn.Linear(config.context_dim, config.num_candidates)
        nn.init.zeros_(self.mixture.weight)
        nn.init.zeros_(self.mixture.bias)
        fraction = (math.log(0.3) - math.log(config.min_std)) / math.log(config.max_std / config.min_std)
        if 0 < fraction < 1:
            nn.init.zeros_(self.scale.weight)
            nn.init.constant_(self.scale.bias, math.log(fraction / (1 - fraction)))

    def forward(self, features, observed_steps):
        config, batch = self.config, len(features)
        arrival = observed_steps.to(features.dtype).log1p().unsqueeze(-1) / math.log(64)
        context = self.context(torch.cat((features, arrival), dim=-1))
        modes = self.modes.weight.unsqueeze(0).expand(batch, -1, -1)
        context_modes = context.unsqueeze(1).expand(-1, config.num_candidates, -1)
        hidden = self.initial(torch.cat((context_modes, modes), dim=-1)).tanh().flatten(0, 1)
        count_logits = self.count(hidden).reshape(batch, config.num_candidates, -1)
        previous = features.new_zeros(batch * config.num_candidates, config.points_per_stroke * 2)
        points, scales = [], []
        for horizon in range(config.future_strokes):
            index = self.horizons.weight[horizon].expand(batch * config.num_candidates, -1)
            # No true future points enter this rollout, even while training.
            hidden = self.recurrent(torch.cat((previous, index), dim=-1), hidden)
            previous = config.coordinate_limit * self.coordinates(hidden).tanh()
            points.append(previous.reshape(batch, config.num_candidates, config.points_per_stroke, 2))
            scale = math.log(config.min_std) + self.scale(hidden).sigmoid() * math.log(config.max_std / config.min_std)
            scales.append(scale.reshape(batch, config.num_candidates))
        return SpatialPrediction(torch.stack(points, dim=2), torch.stack(scales, dim=2),
                                 self.mixture(context), count_logits)


def rasterize_trajectories(points, *, size=32, sigma=0.045):
    """Render polylines in fixed [-1,1] canvas coordinates, clipping at its border.

    The grid uses the same pixel-center/margin convention as the observed image:
    endpoints are placed inside its fixed 4/128 margin. No predicted bbox fitting.
    """
    if points.ndim != 5 or points.shape[-1] != 2 or points.shape[-2] < 2:
        raise ValueError("Expected [B,M,K,P,2] vector trajectories.")
    if size < 2 or sigma <= 0:
        raise ValueError("Invalid raster size or line scale.")
    coordinate = torch.linspace(-1, 1, size, device=points.device, dtype=points.dtype)
    yy, xx = torch.meshgrid(coordinate, coordinate, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1).reshape(1, 1, 1, 1, size, size, 2)
    # At 128px, the original [0,255] canvas maps to pixel centers [4,123].
    mapped = points * (119 / 127)
    starts = mapped[..., :-1, None, None, :]
    segments = (mapped[..., 1:, :] - mapped[..., :-1, :])[..., None, None, :]
    delta = grid - starts
    along = (delta * segments).sum(-1) / segments.square().sum(-1).clamp_min(1e-12)
    distances = (delta - along.clamp(0, 1).unsqueeze(-1) * segments).square().sum(-1)
    return torch.exp(-distances.amin(dim=3) / (2 * sigma ** 2))


def imagined_canvases(images, prediction, config):
    """Use predicted existence probabilities, never target future lengths/masks."""
    # Classification cannot teach the generator to encode labels as arbitrary
    # coordinate patterns. The generator learns solely from real vector targets.
    points = prediction.means.detach()
    count_probs = prediction.count_logits.detach().softmax(-1)
    existence = torch.stack([count_probs[..., horizon + 1:].sum(-1)
                             for horizon in range(config.future_strokes)], dim=-1)
    strokes = rasterize_trajectories(points, size=config.raster_size, sigma=config.raster_line_sigma)
    cumulative = (strokes * existence[..., None, None]).cummax(dim=2).values
    observed = F.interpolate(images, size=(config.raster_size, config.raster_size), mode="area")
    observed = observed[:, None].expand(-1, config.num_candidates, -1, -1, -1)
    future = torch.maximum(observed, cumulative)
    return torch.cat((observed, future), dim=2)


class SpatialImaginationModel(nn.Module):
    def __init__(self, encoder_config, config=ImaginationConfig(), *, variant="imagination",
                 initialize_pretrained=False):
        super().__init__()
        if variant not in ("baseline", "auxiliary", "imagination"):
            raise ValueError("Unknown spatial imagination ablation.")
        self.encoder_config, self.config, self.variant = encoder_config, config, variant
        self.frame_encoder = build_frame_encoder(encoder_config, initialize_pretrained=initialize_pretrained)
        self.classifier = nn.Sequential(nn.LayerNorm(encoder_config.feature_dim),
                                        nn.Linear(encoder_config.feature_dim, encoder_config.num_classes))
        self.future_decoder = SpatialFutureDecoder(encoder_config.feature_dim, config)
        self.candidate_encoder = nn.Sequential(
            nn.Conv2d(config.future_strokes + 1, 16, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(256, config.candidate_dim), nn.GELU())
        self.query = nn.Linear(encoder_config.feature_dim, config.candidate_dim)
        self.correction = nn.Linear(config.candidate_dim, encoder_config.num_classes)
        # All variants exactly start with A's predictions, including imagination.
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)
        if variant == "baseline":
            self.future_decoder.requires_grad_(False)
        if variant != "imagination":
            self.candidate_encoder.requires_grad_(False)
            self.query.requires_grad_(False)
            self.correction.requires_grad_(False)

    def initialize_from_warmup(self, checkpoint):
        if checkpoint.get("stage") != "warmup" or not checkpoint.get("stage_complete"):
            raise ValueError("Initialize the new experiment from a completed A-stage best.pt.")
        state = checkpoint["model_state"]
        self.frame_encoder.load_state_dict({name.removeprefix("frame_encoder."): value for name, value in state.items()
                                            if name.startswith("frame_encoder.")}, strict=True)
        self.classifier.load_state_dict({name.removeprefix("warmup_classifier."): value for name, value in state.items()
                                         if name.startswith("warmup_classifier.")}, strict=True)

    def forward(self, images, observed_steps=None, *, return_images=False):
        if observed_steps is None:
            observed_steps = torch.ones(len(images), dtype=torch.long, device=images.device)
        if observed_steps.shape != (len(images),) or bool((observed_steps < 1).any()):
            raise ValueError("One positive observed arrival count is required per input image.")
        features = self.frame_encoder(images)
        base = self.classifier(features)
        if self.variant == "baseline":
            return ImaginationOutput(base, base, None)
        prediction = self.future_decoder(features, observed_steps)
        if self.variant == "auxiliary":
            return ImaginationOutput(base, base, prediction)
        canvases = imagined_canvases(images, prediction, self.config)
        encoded = self.candidate_encoder(canvases.flatten(0, 1)).reshape(len(images), self.config.num_candidates, -1)
        compatibility = (encoded * self.query(features).unsqueeze(1)).sum(-1) / math.sqrt(self.config.candidate_dim)
        weights = (compatibility + prediction.mixture_logits.detach().log_softmax(-1)).softmax(-1)
        imagined = (weights.unsqueeze(-1) * encoded).sum(1)
        return ImaginationOutput(base + self.correction(imagined), base, prediction, weights,
                                  canvases if return_images else None)

    def optimizer_groups(self, options):
        pretrained = self.frame_encoder.pretrained_parameters()
        existing = self.frame_encoder.new_parameters() + list(self.classifier.parameters())
        known = {id(parameter) for parameter in pretrained + existing}
        new = [parameter for parameter in self.parameters() if parameter.requires_grad and id(parameter) not in known]
        return ([{"params": pretrained, "lr": options["backbone_learning_rate"]}] if pretrained else []) + [
            {"params": existing, "lr": options["existing_learning_rate"]},
            {"params": new, "lr": options["new_learning_rate"]}]
