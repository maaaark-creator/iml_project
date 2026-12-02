"""First-stroke-focused training with whole-parent gradient accumulation."""

import itertools
import json
import time

import numpy as np
import torch

from .engine import move_tensors
from .imagination_losses import imagination_objective, spatial_future_loss


def forward_observations(model, batch):
    return model(batch["images"].flatten(0, 1), batch["observed_steps"].flatten())


def train_imagination_epoch(model, loader, optimizer, config, device, *, max_steps=None):
    model.train()
    started = time.monotonic()
    iterator = iter(itertools.islice(loader, max_steps) if max_steps is not None else loader)
    totals = {name: 0.0 for name in ("loss", "classification_loss", "prediction_nll", "count_nll", "best_mode_mse")}
    steps = micro_batches = parents_seen = 0
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    while window := list(itertools.islice(iterator, config["accumulation_steps"])):
        if any(split != "model_train" for batch in window for split in batch["split"]):
            raise ValueError("Only model_train parents may contribute training gradients.")
        parent_count = sum(len(batch["labels"]) for batch in window)
        optimizer.zero_grad(set_to_none=True)
        for raw in window:
            batch = move_tensors(raw, device)
            terms = imagination_objective(forward_observations(model, batch), batch, config)
            loss = terms["loss"].sum() / parent_count
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite spatial imagination training loss.")
            loss.backward()
            for name in totals:
                totals[name] += float(terms[name].detach().sum())
            parents_seen += len(batch["labels"])
            micro_batches += 1
        torch.nn.utils.clip_grad_norm_(parameters, config["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        steps += 1
        every = config.get("log_every_steps", 0)
        if every and (steps == 1 or steps % every == 0):
            print(json.dumps({"event": "train_progress", "variant": model.variant,
                "optimizer_steps": steps, "micro_batches": micro_batches, "drawings": parents_seen,
                "elapsed_seconds": round(time.monotonic() - started, 1)}), flush=True)
    if not parents_seen:
        raise ValueError("Training has no usable parent drawings.")
    return {**{name: value / parents_seen for name, value in totals.items()}, "drawings": parents_seen,
            "optimizer_steps": steps, "micro_batches": micro_batches,
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
            if device.type == "cuda" else None}


@torch.no_grad()
def evaluate_imagination(model, loader, config, device, *, max_steps=None):
    model.eval()
    budgets = [str(k) for k in config["prefix_budgets"]] + ["full"]
    correct = dict.fromkeys(budgets, 0)
    count = top3 = 0
    first_nll = 0.0
    confidence_parts, first_correct_parts = [], []
    confusion = torch.zeros(model.encoder_config.num_classes, model.encoder_config.num_classes, dtype=torch.long)
    nll_sum = future_count_correct = future_observations = 0
    mse_sum = mse_count = 0
    usage = torch.zeros(model.config.num_candidates, dtype=torch.long)
    separation_sum = separation_count = 0
    batches = itertools.islice(loader, max_steps) if max_steps is not None else loader
    for raw in batches:
        if raw["images"].shape[1] != len(budgets):
            raise ValueError("Validation must use clean budget snapshots followed by a full-image snapshot.")
        batch = move_tensors(raw, device)
        output = forward_observations(model, batch)
        probabilities = output.logits.softmax(-1).reshape(len(batch["labels"]), len(budgets), -1)
        if not bool(torch.isfinite(probabilities).all()):
            raise FloatingPointError("Nonfinite validation probabilities.")
        labels = batch["labels"]
        predictions = probabilities.argmax(-1)
        for column, budget in enumerate(budgets):
            correct[budget] += int((predictions[:, column] == labels).sum())
        top3 += int((probabilities[:, 0].topk(min(3, probabilities.shape[-1]), dim=-1).indices == labels[:, None]).any(1).sum())
        first_nll += float(-probabilities[:, 0].gather(1, labels[:, None]).clamp_min(1e-12).log().sum())
        confidence_parts.append(probabilities[:, 0].amax(-1).cpu())
        first_correct_parts.append((predictions[:, 0] == labels).cpu())
        confusion += torch.bincount((labels * model.encoder_config.num_classes + predictions[:, -1]).cpu(),
                                    minlength=model.encoder_config.num_classes**2).reshape_as(confusion)
        count += len(labels)
        if output.prediction is not None:
            targets, valid = batch["future_points"].flatten(0, 1), batch["future_valid"].flatten(0, 1)
            future = spatial_future_loss(output.prediction, targets, valid)
            nll_sum += float(future.nll_per_observation.sum())
            marginal_count = (output.prediction.mixture_logits.log_softmax(-1)[..., None]
                              + output.prediction.count_logits.log_softmax(-1)).logsumexp(1)
            future_count_correct += int((marginal_count.argmax(-1) == valid.sum(1)).sum())
            future_observations += len(valid)
            active = valid.any(1)
            mse_sum += float(future.best_mode_mse_per_observation[active].sum())
            mse_count += int(active.sum())
            usage += torch.bincount(future.posterior_mode[active].cpu(), minlength=model.config.num_candidates)
            # Root-mean-square distance among coherent mode trajectories.
            means = output.prediction.means[active].flatten(2)
            if means.shape[1] > 1 and len(means):
                pairs = torch.triu_indices(means.shape[1], means.shape[1], offset=1, device=device)
                distances = (means[:, pairs[0]] - means[:, pairs[1]]).square().mean(-1).sqrt()
                separation_sum += float(distances.sum())
                separation_count += distances.numel()
    if not count:
        raise ValueError("Validation has no parent drawings.")
    confidence = torch.cat(confidence_parts).numpy()
    first_correct = torch.cat(first_correct_parts).numpy()
    ece = 0.0
    for lower in np.arange(0, 1, 0.1):
        mask = (confidence >= lower) & ((confidence < lower + 0.1) if lower < 0.9 else (confidence <= 1))
        if mask.any():
            ece += float(mask.mean() * abs(confidence[mask].mean() - first_correct[mask].mean()))
    accuracy = {budget: value / count for budget, value in correct.items()}
    f1 = 2 * confusion.diag().float() / (confusion.sum(0) + confusion.sum(1)).clamp_min(1)
    return {"drawings": count, "budget_accuracy": accuracy, "first_accuracy": accuracy[budgets[0]],
            "mean_budget_accuracy": sum(accuracy[key] for key in budgets[:-1]) / (len(budgets) - 1),
            "full_accuracy": accuracy["full"], "macro_f1": float(f1.mean()),
            "first_top3_accuracy": top3 / count, "first_nll": first_nll / count, "first_ece_10_bins": ece,
            "future_nll": nll_sum / future_observations if future_observations else None,
            "future_count_accuracy": future_count_correct / future_observations if future_observations else None,
            "future_best_mode_mse": mse_sum / mse_count if mse_count else None,
            "future_mode_usage": usage.tolist(),
            "future_mode_separation": separation_sum / separation_count if separation_count else None}
