"""Inspect chronology dependence and feature continuity without training weights."""

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import SketchPrefixDataset, collate_drawings
from src.models import ModelConfig, SketchModel
from src.models.checkpoint import restore_model_state
from src.train.engine import move_tensors, seed_everything, select_device
from src.train.losses import drawing_mean
from src.train.temporal_losses import temporal_continuity_loss


@torch.no_grad()
def inspect(checkpoint_path, *, device_name="auto", limit_per_class=2):
    seed_everything(2026)
    device = select_device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = SketchModel(ModelConfig(**checkpoint["model_config"]),initialize_pretrained=False).to(device).eval()
    initialized = restore_model_state(model, checkpoint["model_state"])
    if initialized:
        raise ValueError("This checkpoint predates temporal readout training; use a new B/C checkpoint.")
    data = SketchPrefixDataset(PROJECT_ROOT, "val_select", limit_per_class=limit_per_class,
                                image_size=model.config.image_size)
    loader = DataLoader(data, batch_size=4, shuffle=False, collate_fn=collate_drawings)
    totals = {"state_alignment_huber": 0.0, "motion_huber": 0.0, "gated_smoothness": 0.0}
    transition_parents = 0
    parent_count = order_count = logits_changes = 0
    order_state_difference = order_logit_difference = 0.0
    causality_error = padding_error = prefix_error = 0.0
    pair_counts = {k: 0 for k in range(1, model.config.max_horizon + 1)}
    mse_sums = {k: 0.0 for k in pair_counts}
    zero_sums = {k: 0.0 for k in pair_counts}
    for raw in loader:
        batch = move_tensors(raw, device)
        frames, valid = batch["frames"], batch["valid_steps"]
        output = model(frames, valid)
        target = model.target(frames, valid)
        terms = temporal_continuity_loss(output.state_features, target, valid)
        totals["state_alignment_huber"] += float(terms.alignment) * len(frames)
        active = int((valid.sum(1) > 1).sum())
        totals["motion_huber"] += float(terms.velocity) * active
        totals["gated_smoothness"] += float(terms.smoothness) * active
        transition_parents += active
        parent_count += len(frames)
        for horizon in pair_counts:
            if frames.shape[1] <= horizon:
                continue
            expected = target[:, horizon:] - target[:, :-horizon]
            pair_valid = valid[:, horizon:] & valid[:, :-horizon]
            error = (output.future_deltas[:, :-horizon, horizon - 1] - expected).square().mean(-1)
            zero = expected.square().mean(-1)
            parents = int(pair_valid.any(1).sum())
            mse_sums[horizon] += float(drawing_mean(error, pair_valid)) * parents
            zero_sums[horizon] += float(drawing_mean(zero, pair_valid)) * parents
            pair_counts[horizon] += parents
        # Only rewrite the order of past cumulative frames. The final observed
        # image and all frame pixel values stay fixed. This is a diagnostic input,
        # not a claim about valid natural alternative drawing trajectories.
        reordered = frames.clone()
        lengths = valid.sum(1)
        for row, length in enumerate(lengths.tolist()):
            if length >= 3:
                reordered[row, :length-1] = frames[row, :length-1].flip(0)
        changed = model(reordered, valid, predict_future=False)
        for row, length in enumerate(lengths.tolist()):
            if length >= 3:
                order_state_difference += float((output.states[row,length-1] - changed.states[row,length-1]).abs().mean())
                order_logit_difference += float((output.logits[row,length-1] - changed.logits[row,length-1]).abs().mean())
                logits_changes += int(output.logits[row,length-1].argmax() != changed.logits[row,length-1].argmax())
                order_count += 1
        # A synthetic appended frame can never alter already-observed outputs.
        extended = torch.cat((frames, torch.rand_like(frames[:,:1])),dim=1)
        extended_valid = torch.cat((valid, torch.ones(len(frames),1,dtype=torch.bool,device=device)),dim=1)
        # Variable lengths have gaps after right-padding, so use full-length
        # rows for this append test and all rows for the padding test.
        full_rows = valid.all(1)
        if bool(full_rows.any()):
            appended = model(extended[full_rows], extended_valid[full_rows])
            causality_error = max(causality_error,float((output.logits[full_rows] - appended.logits[:,:frames.shape[1]]).abs().max()))
        padded = torch.cat((frames, torch.full_like(frames[:,:1], float("nan"))),dim=1)
        padded_valid = torch.cat((valid, torch.zeros(len(frames),1,dtype=torch.bool,device=device)),dim=1)
        padded_output = model(padded,padded_valid)
        padding_error = max(padding_error,float((output.logits - padded_output.logits[:,:frames.shape[1]]).abs().max()))
        for row, length in enumerate(lengths.tolist()):
            visible = max(1, length // 2)
            prefix = model(frames[row:row+1,:visible])
            prefix_error = max(prefix_error,float((output.logits[row:row+1,:visible] - prefix.logits).abs().max()))
    for error in (causality_error, padding_error, prefix_error):
        if error > 1e-5:
            raise AssertionError(f"Causality/equivalence diagnostic exceeded FP32 tolerance: {error}")
    horizons = {}
    for horizon, count in pair_counts.items():
        learned = mse_sums[horizon] / count if count else None
        zero = zero_sums[horizon] / count if count else None
        horizons[str(horizon)] = {"active_drawings":count,"prediction_mse":learned,"zero_difference_mse":zero,
                                  "relative_improvement_over_zero":(1-learned/zero if zero and zero > 0 else None)}
    return {"checkpoint":str(checkpoint_path),"checkpoint_debug_run":checkpoint["debug_run"],
            "split":"val_select","drawings":parent_count,"device":str(device),
            "continuity":{"state_alignment_huber":totals["state_alignment_huber"]/parent_count,
                           "motion_huber":totals["motion_huber"]/max(transition_parents,1),
                           "gated_smoothness":totals["gated_smoothness"]/max(transition_parents,1)},
            "history_reversal_diagnostic":{"eligible_drawings":order_count,
                  "mean_final_state_absolute_change":order_state_difference/max(order_count,1),
                  "mean_final_logit_absolute_change":order_logit_difference/max(order_count,1),
                  "changed_classifications":logits_changes,
                  "interpretation":"Architecture dependence diagnostic only; cumulative-frame reversal is not a natural drawing and does not establish useful learned temporal reasoning."},
            "causality_max_absolute_error":{"future_append":causality_error,"right_padding":padding_error,
                                            "prefix_recompute":prefix_error},
            "future_prediction":horizons,
            "interpretation":"Small debug runs do not establish accuracy or continuity gains; compare matched trained ablations."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--device",default="auto")
    parser.add_argument("--limit-per-class",type=int,default=2)
    parser.add_argument("--output",type=Path,default=PROJECT_ROOT/"results/temporal_smoke/diagnostics.json")
    args = parser.parse_args()
    if args.limit_per_class < 1:
        parser.error("limit-per-class must be positive")
    report = inspect(args.checkpoint,device_name=args.device,limit_per_class=args.limit_per_class)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
