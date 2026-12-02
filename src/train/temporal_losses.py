"""Evidence-aware temporal continuity in an anchored visual feature space.

The smoothness motivation comes from SliceWorld's anatomy-factor prior. The
readout alignment, motion matching, and evidence gate are project adaptations;
they do not claim anatomical/lesion factor labels for sketches.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .losses import drawing_mean


@dataclass
class TemporalLoss:
    alignment: torch.Tensor
    velocity: torch.Tensor
    smoothness: torch.Tensor
    valid_transitions: int
    mean_gate: float


def temporal_continuity_loss(state_features, targets, valid_steps, *, evidence_temperature=0.25):
    if evidence_temperature <= 0:
        raise ValueError("evidence_temperature must be positive.")
    if state_features.shape != targets.shape or state_features.shape[:2] != valid_steps.shape:
        raise ValueError("State readout, frozen targets, and time masks must align.")
    # No gradients into targets or evidence-based weights. Invalid padding is
    # sanitized before arithmetic, so even NaN padding cannot affect gradients.
    current = state_features.masked_fill(~valid_steps.unsqueeze(-1), 0)
    target = targets.detach().masked_fill(~valid_steps.unsqueeze(-1), 0)
    alignment = drawing_mean(F.huber_loss(current, target, reduction="none").mean(-1), valid_steps)
    transitions = valid_steps[:, 1:] & valid_steps[:, :-1]
    count = int(transitions.sum().item())
    if count == 0:
        zero = current.sum() * 0
        return TemporalLoss(alignment, zero, zero, 0, 0.0)
    movement = current[:, 1:] - current[:, :-1]
    observed_movement = target[:, 1:] - target[:, :-1]
    velocity = drawing_mean(F.huber_loss(movement, observed_movement, reduction="none").mean(-1), transitions)
    evidence_change = observed_movement.square().mean(-1)
    gate = torch.exp(-evidence_change / evidence_temperature).detach()
    # Average by transition count, not sum(gate): a large evidence change should
    # actually reduce the pressure to smooth, including in a two-frame drawing.
    smoothness = drawing_mean(gate * movement.square().mean(-1), transitions)
    mean_gate = float(drawing_mean(gate, transitions).detach())
    return TemporalLoss(alignment, velocity, smoothness, count, mean_gate)


def temporal_options(config):
    values = config.get("temporal_regularization", {})
    result = {name: float(values.get(name, 0))
              for name in ("alignment_weight", "velocity_weight", "smoothness_weight")}
    result["evidence_temperature"] = float(values.get("evidence_temperature", 0.25))
    if any(result[name] < 0 for name in ("alignment_weight", "velocity_weight", "smoothness_weight")):
        raise ValueError("Temporal regularization weights must be nonnegative.")
    if result["evidence_temperature"] <= 0:
        raise ValueError("Evidence temperature must be positive.")
    return result


def temporal_regularization(terms, options):
    return (options["alignment_weight"] * terms.alignment
            + options["velocity_weight"] * terms.velocity
            + options["smoothness_weight"] * terms.smoothness)
