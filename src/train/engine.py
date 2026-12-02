"""Runnable A/B/C training stages; labels stay outside the online model inputs."""

import itertools
import json
import math
import random
import time

import numpy as np
import torch

from .losses import classification_loss, future_difference_loss
from .temporal_losses import temporal_continuity_loss, temporal_options


def seed_everything(seed):
    """Set RNGs and strict FP32 math for consistent full/prefix computation."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # cuDNN otherwise uses TF32 for CUDA convolutions. Different frame batch
    # sizes can choose different reduced-precision kernels for the same image.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    return device


def move_tensors(batch, device):
    return {name: value.to(device) if isinstance(value, torch.Tensor) else value
            for name, value in batch.items()}


def _weights(stage, config, options):
    return {
        "classification_loss": 1.0 if stage in ("warmup", "finetune") else 0.0,
        "prediction_loss": (1.0 if stage == "pretrain" else
                            config["finetune"]["prediction_weight"] if stage == "finetune" else 0.0),
        "augmented_prediction_loss": (config.get("pretrain",{}).get("augmentation_prediction_weight",0.0)
                                        if stage == "pretrain" else 0.0),
        "augmentation_loss": config["finetune"]["augmentation_weight"] if stage == "finetune" else 0.0,
        "state_alignment_loss": options["alignment_weight"] if stage != "warmup" else 0.0,
        "temporal_velocity_loss": options["velocity_weight"] if stage != "warmup" else 0.0,
        "temporal_smoothness_loss": options["smoothness_weight"] if stage != "warmup" else 0.0,
    }


def _counts(batch, weights, horizons):
    valid = batch["valid_steps"]
    future = torch.zeros(valid.shape[0], dtype=torch.bool, device=valid.device)
    for horizon in horizons:
        if horizon < valid.shape[1]:
            future |= (valid[:,horizon:] & valid[:,:-horizon]).any(1)
    transitions = int((valid.sum(1) > 1).sum())
    augmented_future = 0
    if weights["augmented_prediction_loss"]:
        if "augmented_valid_steps" not in batch:
            raise ValueError("B-stage augmentation requires augmented frames and their own time masks.")
        augmented_valid = batch["augmented_valid_steps"]
        active = torch.zeros(augmented_valid.shape[0],dtype=torch.bool,device=augmented_valid.device)
        for horizon in horizons:
            if horizon < augmented_valid.shape[1]:
                active |= (augmented_valid[:,horizon:] & augmented_valid[:,:-horizon]).any(1)
        augmented_future = int(active.sum())
    return {
        "classification_loss": len(valid) if weights["classification_loss"] else 0,
        "prediction_loss": int(future.sum()) if weights["prediction_loss"] else 0,
        "augmented_prediction_loss": augmented_future,
        "augmentation_loss": int(batch["augmented_loss_mask"].any(1).sum()) if weights["augmentation_loss"] else 0,
        "state_alignment_loss": len(valid) if weights["state_alignment_loss"] else 0,
        "temporal_velocity_loss": transitions if weights["temporal_velocity_loss"] else 0,
        "temporal_smoothness_loss": transitions if weights["temporal_smoothness_loss"] else 0,
    }


def train_epoch(model, loader, optimizer, stage, config, device, *, max_steps=None):
    model.train()
    options = temporal_options(config)
    weights = _weights(stage, config, options)
    if any(value < 0 for value in weights.values()):
        raise ValueError("Training objective weights must be nonnegative.")
    totals = {name: 0.0 for name in weights}
    counts = {name: 0 for name in weights}
    temporal_enabled = any(weights[name] for name in
                           ("state_alignment_loss", "temporal_velocity_loss", "temporal_smoothness_loss"))
    accumulation = config.get("accumulation_steps", 1)
    if accumulation < 1:
        raise ValueError("accumulation_steps must be positive.")
    batches = iter(itertools.islice(loader, max_steps) if max_steps is not None else loader)
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    steps = micro_steps = seen_drawings = future_pairs = augmented_future_pairs = skipped = 0
    started = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    while window := list(itertools.islice(batches, accumulation)):
        # Normalize each objective by its own active parents across the entire
        # accumulation window. Short/skipped drawings and a final partial window
        # must not silently change the relative component weights.
        window_counts = [_counts(batch, weights, config["horizons"]) for batch in window]
        denominator = {name: sum(part[name] for part in window_counts) for name in weights}
        optimizer.zero_grad(set_to_none=True)
        has_gradients = False
        for raw, active in zip(window, window_counts):
            if any(split != "model_train" for split in raw.get("split", [])):
                raise ValueError("Training can only use model_train drawings.")
            batch = move_tensors(raw, device)
            frames, valid, labels = batch["frames"], batch["valid_steps"], batch["labels"]
            zero = frames.new_zeros(())
            components = {name: zero for name in weights}
            if stage == "warmup":
                components["classification_loss"] = classification_loss(model.image_logits(frames, valid), labels, valid)
            else:
                output = model(frames, valid, predict_future=bool(weights["prediction_loss"]), readout_state=temporal_enabled)
                targets = model.target(frames, valid) if weights["prediction_loss"] or temporal_enabled else None
                if weights["prediction_loss"]:
                    prediction = future_difference_loss(output.future_deltas, targets, valid, config["horizons"])
                    components["prediction_loss"] = prediction.loss
                    future_pairs += prediction.valid_pairs
                if temporal_enabled:
                    terms = temporal_continuity_loss(output.state_features, targets, valid,
                                                      evidence_temperature=options["evidence_temperature"])
                    components.update(state_alignment_loss=terms.alignment, temporal_velocity_loss=terms.velocity,
                                      temporal_smoothness_loss=terms.smoothness)
                if weights["augmented_prediction_loss"] and active["augmented_prediction_loss"]:
                    augmented_frames = batch["augmented_frames"]
                    augmented_valid = batch["augmented_valid_steps"]
                    augmented = model(augmented_frames,augmented_valid,predict_future=True,readout_state=False)
                    # The same frozen encoder/normalizer processes the actual
                    # retained and geometrically transformed trajectory. Never
                    # index the original future with the new time-step number.
                    augmented_targets = model.target(augmented_frames,augmented_valid)
                    augmented_prediction = future_difference_loss(augmented.future_deltas,augmented_targets,
                                                                   augmented_valid,config["horizons"])
                    components["augmented_prediction_loss"] = augmented_prediction.loss
                    augmented_future_pairs += augmented_prediction.valid_pairs
                if stage == "finetune":
                    components["classification_loss"] = classification_loss(output.logits, labels, valid)
                    if weights["augmentation_loss"]:
                        augmented = model(batch["augmented_frames"], batch["augmented_valid_steps"], predict_future=False)
                        components["augmentation_loss"] = classification_loss(
                            augmented.logits, labels, batch["augmented_loss_mask"],
                            label_smoothing=config["finetune"]["augmentation_label_smoothing"])
            loss = sum(components[name] * weights[name] * active[name] / max(denominator[name], 1)
                       for name in weights if weights[name])
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite training loss.")
            if any(active[name] and weights[name] for name in weights):
                loss.backward()
                has_gradients = True
            else:
                skipped += 1
            for name in weights:
                totals[name] += float(components[name].detach()) * active[name]
                counts[name] += active[name]
            seen_drawings += len(frames)
            micro_steps += 1
        if has_gradients:
            torch.nn.utils.clip_grad_norm_(parameters, config["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            every = config.get("log_every_steps", 0)
            if every and (steps == 1 or steps % every == 0):
                print(json.dumps({"event":"train_progress","stage":stage,"optimizer_steps":steps,
                                  "micro_batches":micro_steps,"drawings":seen_drawings,
                                  "elapsed_seconds":round(time.monotonic()-started,1)},ensure_ascii=False),flush=True)
    means = {name: totals[name] / max(counts[name],1) for name in weights}
    regularization = sum(weights[name] * means[name] for name in
                         ("state_alignment_loss", "temporal_velocity_loss", "temporal_smoothness_loss"))
    return {**means,"loss":sum(weights[name] * means[name] for name in weights),
            "temporal_regularization_loss":regularization,"optimizer_steps":steps,"micro_batches":micro_steps,
            "weighted_drawings":seen_drawings,"future_pairs":future_pairs,"skipped_no_future_batches":skipped,
            "augmented_future_pairs":augmented_future_pairs,
            "elapsed_seconds":round(time.monotonic()-started,2),
            "peak_cuda_allocated_mib":round(torch.cuda.max_memory_allocated(device)/2**20,1) if device.type=="cuda" else None}


@torch.no_grad()
def evaluate(model, loader, stage, config, device, *, max_steps=None):
    model.eval()
    loss_sum = loss_count = count = 0
    correct = {budget: 0 for budget in config["validation_budgets"]}
    full_correct = 0
    confusion = torch.zeros(model.config.num_classes, model.config.num_classes, dtype=torch.long)
    options = temporal_options(config)
    temporal_enabled = any(options[name] > 0 for name in
                           ("alignment_weight", "velocity_weight", "smoothness_weight"))
    component_totals = {name:0.0 for name in _weights(stage,config,options)}
    component_counts = {name:0 for name in component_totals}
    objective_weights = _weights(stage,config,options)
    # Validation stays on natural clean trajectories, regardless of B-stage
    # training augmentation. Select models against the unchanged validation task.
    objective_weights["augmented_prediction_loss"] = 0.0
    batches = itertools.islice(loader, max_steps) if max_steps is not None else loader
    for batch in batches:
        batch = move_tensors(batch, device)
        frames, valid, labels = batch["frames"], batch["valid_steps"], batch["labels"]
        if stage == "pretrain":
            output = model(frames, valid, readout_state=temporal_enabled)
            targets = model.target(frames, valid)
            objective = future_difference_loss(output.future_deltas, targets, valid,
                                                 config["horizons"])
            values = {name:frames.new_zeros(()) for name in component_totals}
            values["prediction_loss"] = objective.loss
            if temporal_enabled:
                temporal = temporal_continuity_loss(output.state_features, targets, valid,
                                                     evidence_temperature=options["evidence_temperature"])
                values.update(state_alignment_loss=temporal.alignment,temporal_velocity_loss=temporal.velocity,
                              temporal_smoothness_loss=temporal.smoothness)
            active = _counts(batch,objective_weights,config["horizons"])
            for name in component_totals:
                component_totals[name] += float(values[name]) * active[name]
                component_counts[name] += active[name]
            loss_count += frames.shape[0] if temporal_enabled else objective.active_drawings
            continue
        logits = (model.image_logits(frames, valid) if stage == "warmup"
                  else model(frames, valid, predict_future=False).logits)
        loss = classification_loss(logits, labels, valid)
        loss_sum += float(loss) * frames.shape[0]
        loss_count += frames.shape[0]
        lengths = valid.sum(1)
        rows = torch.arange(frames.shape[0], device=device)
        for budget in correct:
            predictions = logits[rows, lengths.clamp_max(budget) - 1].argmax(-1)
            correct[budget] += int((predictions == labels).sum())
        predictions = logits[rows, lengths - 1].argmax(-1)
        full_correct += int((predictions == labels).sum())
        confusion += torch.bincount((labels * model.config.num_classes + predictions).cpu(),
                                   minlength=model.config.num_classes ** 2).reshape_as(confusion)
        count += frames.shape[0]
    if loss_count == 0:
        raise ValueError("Validation contains no usable drawings for this stage.")
    result = {"loss": loss_sum / loss_count, "drawings": loss_count}
    if stage == "pretrain":
        means = {name:component_totals[name]/max(component_counts[name],1) for name in component_totals}
        result.update(means)
        result["loss"] = sum(objective_weights[name]*means[name] for name in means)
    if stage != "pretrain":
        accuracy = {str(budget): value / count for budget, value in correct.items()}
        true_positive = confusion.diag().float()
        denominator = confusion.sum(0) + confusion.sum(1)
        f1 = 2 * true_positive / denominator.clamp_min(1)
        result.update(budget_accuracy=accuracy, mean_budget_accuracy=sum(accuracy.values()) / len(accuracy),
                      full_accuracy=full_correct / count, macro_f1=float(f1.mean()))
    if not math.isfinite(result["loss"]):
        raise FloatingPointError("Nonfinite validation loss.")
    return result
