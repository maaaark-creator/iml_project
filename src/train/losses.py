"""Per-drawing losses; longer sketches never receive extra parent weight."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def drawing_mean(values, mask):
    counts = mask.sum(1)
    active = counts > 0
    if not bool(active.any()):
        return values.sum() * 0
    means = values.masked_fill(~mask, 0).sum(1) / counts.clamp_min(1)
    return means[active].mean()


def classification_loss(logits, labels, valid_steps, *, label_smoothing=0):
    targets = labels.unsqueeze(1).expand(*logits.shape[:2])
    values = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none",
                              label_smoothing=label_smoothing)
    return drawing_mean(values, valid_steps)


@dataclass
class FutureLoss:
    loss: torch.Tensor
    valid_pairs: int
    active_drawings: int


def future_difference_loss(predictions, targets, valid_steps, horizons=(1,)):
    if not horizons or len(set(horizons)) != len(horizons):
        raise ValueError("horizons must be nonempty and unique.")
    if any(k < 1 or k > predictions.shape[2] for k in horizons):
        raise ValueError("horizon exceeds the decoder's supported range.")
    batch_size, steps = valid_steps.shape
    totals = predictions.new_zeros(batch_size)
    counts = torch.zeros(batch_size, dtype=torch.long, device=predictions.device)
    targets = targets.detach()
    for horizon in horizons:
        if horizon >= steps:
            continue
        # The k-step target is z[t+k]-z[t], not consecutive future differences.
        expected = targets[:, horizon:] - targets[:, :-horizon]
        values = F.huber_loss(predictions[:, :-horizon, horizon - 1], expected,
                              reduction="none", delta=1).mean(-1)
        valid = valid_steps[:, horizon:] & valid_steps[:, :-horizon]
        totals = totals + values.masked_fill(~valid, 0).sum(1)
        counts = counts + valid.sum(1)
    active = counts > 0
    loss = ((totals / counts.clamp_min(1))[active].mean()
            if bool(active.any()) else predictions.sum() * 0)
    return FutureLoss(loss, int(counts.sum().item()), int(active.sum().item()))
