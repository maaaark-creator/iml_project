"""Parent-weighted early classification and a proper mixture likelihood for future vectors."""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass
class SpatialFutureLoss:
    nll_per_observation: torch.Tensor
    count_nll_per_observation: torch.Tensor
    best_mode_mse_per_observation: torch.Tensor
    posterior_mode: torch.Tensor


def spatial_future_loss(prediction, targets, valid):
    if targets.ndim != 4 or targets.shape[-1] != 2 or valid.shape != targets.shape[:2]:
        raise ValueError("Future coordinates and stroke masks must align.")
    if valid.dtype != torch.bool or bool((valid[:, 1:] & ~valid[:, :-1]).any()):
        raise ValueError("Future masks must be contiguous boolean prefixes.")
    if prediction.means.shape[0] != len(targets) or prediction.means.shape[2:] != targets.shape[1:]:
        raise ValueError("Prediction and target geometries differ.")
    target = targets.detach().masked_fill(~valid[..., None, None], 0)
    delta = prediction.means - target.unsqueeze(1)
    log_std = prediction.log_stds[..., None, None]
    log_density = -0.5 * ((delta * (-log_std).exp()).square() + 2 * log_std + math.log(2 * math.pi))
    mask = valid[:, None, :, None, None]
    coordinate_log_likelihood = log_density.masked_fill(~mask, 0).sum(dim=(2, 3, 4))
    counts = valid.sum(1)
    count_log_likelihood = prediction.count_logits.log_softmax(-1).gather(
        -1, counts[:, None, None].expand(-1, prediction.means.shape[1], 1)).squeeze(-1)
    log_prior = prediction.mixture_logits.log_softmax(-1)
    log_joint = log_prior + coordinate_log_likelihood + count_log_likelihood
    dimensions = (counts * targets.shape[-2] * 2).clamp_min(1)
    nll = -log_joint.logsumexp(dim=1) / dimensions
    count_nll = -(log_prior + count_log_likelihood).logsumexp(dim=1)
    squared = delta.square().masked_fill(~mask, 0).sum(dim=(2, 3, 4)) / dimensions[:, None]
    return SpatialFutureLoss(nll, count_nll, squared.amin(1), log_joint.argmax(1))


def imagination_objective(output, batch, config):
    """Every prefix/view is weighted within its parent, including EOS-only cases."""
    weights = batch["prefix_weights"]
    parents, observations = weights.shape
    if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
        raise ValueError("Prefix weights must be finite and nonnegative.")
    if not torch.allclose(weights.sum(1), torch.ones(parents, device=weights.device), atol=1e-6):
        raise ValueError("Each parent must have unit total prefix/view weight.")
    labels = batch["labels"][:, None].expand(-1, observations).reshape(-1)
    cross_entropy = F.cross_entropy(output.logits, labels, reduction="none").reshape(parents, observations)
    classification = (cross_entropy * weights).sum(1)
    zero = torch.zeros_like(classification)
    prediction, count = zero, zero
    best_mse = zero
    if output.prediction is not None:
        future = spatial_future_loss(output.prediction, batch["future_points"].flatten(0, 1),
                                     batch["future_valid"].flatten(0, 1))
        prediction = (future.nll_per_observation.reshape_as(weights) * weights).sum(1)
        count = (future.count_nll_per_observation.reshape_as(weights) * weights).sum(1)
        best_mse = (future.best_mode_mse_per_observation.reshape_as(weights) * weights).sum(1)
    total = classification + config["prediction_weight"] * prediction + config["count_weight"] * count
    return {"loss": total, "classification_loss": classification, "prediction_nll": prediction,
            "count_nll": count, "best_mode_mse": best_mse}
