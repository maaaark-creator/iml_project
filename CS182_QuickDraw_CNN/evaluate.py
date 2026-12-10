import argparse
import csv
from itertools import islice
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data_pipeline import STROKE_FEATURES, collate_inputs, load_data, prefixes, render, subset
from model import build_model, predict_logits
from train import BUDGETS, ROOT


@torch.inference_mode()
def predict(model, records, device, batch_size, stroke_features=None):
    model.eval()
    inputs = (view for _, _, drawing in records for view in prefixes(drawing, stroke_features))
    batches = []
    while batch := list(islice(inputs, batch_size)):
        logits = predict_logits(model, collate_inputs(batch), device)
        batches.append(logits.softmax(dim=1).cpu().numpy())
    offsets = np.cumsum([len(drawing) for _, _, drawing in records])
    return np.split(np.concatenate(batches), offsets[:-1])


def fixed(probs, budget):
    return np.array([min(budget, len(sequence)) for sequence in probs])


def adaptive(probs, threshold):
    stops = []
    for sequence in probs:
        hits = np.flatnonzero(sequence.max(axis=1) >= threshold)
        stops.append(int(hits[0]) + 1 if len(hits) else len(sequence))
    return np.array(stops)


def score(probs, targets, stops):
    predicted = np.array([seq[stop - 1].argmax() for seq, stop in zip(probs, stops)])
    return float(np.mean(predicted == targets)), float(np.mean(stops)), predicted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--match-budget", type=int, choices=BUDGETS, default=3)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")

    labels, splits = load_data(args.data, ROOT / "manifests")
    names = sorted(labels, key=labels.get)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["labels"] != labels:
        parser.error("checkpoint label mapping differs from the team manifest")
    if checkpoint.get("smoke") and not args.smoke:
        parser.error("use --smoke with a smoke checkpoint")

    architecture = checkpoint.get("architecture", "baseline")
    model = build_model(len(labels), architecture).to(device)
    stroke_features = STROKE_FEATURES.get(architecture)
    model.load_state_dict(checkpoint["model_state_dict"])
    val, test = splits["val_select"], splits["test"]
    if args.smoke:
        val, test = subset(val, 1), subset(test, 1)
    args.output.mkdir(parents=True, exist_ok=False)
    val_probs = predict(model, val, device, args.batch_size, stroke_features=stroke_features)
    val_targets = np.array([row[1] for row in val])
    target_strokes = fixed(val_probs, args.match_budget).mean()
    thresholds = [*np.linspace(0, 1, 101), 1.01]

    def selection_key(threshold):
        accuracy, average, _ = score(val_probs, val_targets, adaptive(val_probs, threshold))
        return abs(average - target_strokes), -accuracy, threshold

    threshold = float(min(thresholds, key=selection_key))
    probs = predict(model, test, device, args.batch_size, stroke_features=stroke_features)
    targets = np.array([row[1] for row in test])
    rows = []
    for budget in BUDGETS:
        accuracy, average, _ = score(probs, targets, fixed(probs, budget))
        rows.append(("fixed", budget, accuracy, average))
    accuracy, average, _ = score(probs, targets, fixed(probs, float("inf")))
    rows.append(("full", "", accuracy, average))

    stops = adaptive(probs, threshold)
    accuracy, average, predicted = score(probs, targets, stops)
    rows.append(("adaptive", "", accuracy, average))
    with (args.output / "test_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["strategy", "budget", "accuracy", "mean_strokes"])
        writer.writerows(rows)

    with (args.output / "test_prefix_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["key_id", "true_label", "strokes_seen", "total_strokes",
                         "predicted_label", *[f"p_{name}" for name in names]])
        for (key, label, drawing), sequence in zip(test, probs):
            for t, values in enumerate(sequence, 1):
                writer.writerow([key, names[label], t, len(drawing),
                                 names[values.argmax()], *values.tolist()])

    full_predicted = np.array([seq[-1].argmax() for seq in probs])
    examples = []
    for kind, mask in (
        ("correct_early", predicted == targets),
        ("premature_error", (predicted != targets) & (full_predicted == targets)),
    ):
        early = stops < np.array([len(seq) for seq in probs])
        for index in np.flatnonzero(mask & early)[:3]:
            key, label, drawing = test[index]
            step = int(stops[index])
            fig, axes = plt.subplots(1, 2, figsize=(6, 3))
            for ax, count, prediction in (
                (axes[0], step, predicted[index]),
                (axes[1], len(drawing), full_predicted[index]),
            ):
                ax.imshow(render(drawing, count).squeeze(0), cmap="gray_r", vmin=0, vmax=1)
                ax.set_title(f"{count} strokes: {names[prediction]}")
                ax.axis("off")
            fig.suptitle(f"True class: {names[label]}")
            filename = f"{kind}_{key}.png"
            fig.savefig(args.output / filename, bbox_inches="tight", dpi=140)
            plt.close(fig)
            examples.append(filename)

    fig, ax = plt.subplots()
    ax.plot(BUDGETS, [row[2] * 100 for row in rows[:len(BUDGETS)]], marker="o")
    ax.set(xlabel="Maximum visible strokes", ylabel="Test accuracy (%)", xticks=BUDGETS)
    ax.grid(alpha=0.3)
    fig.savefig(args.output / "accuracy_by_stroke_budget.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    metadata = dict(checkpoint=str(args.checkpoint), checkpoint_epoch=checkpoint["epoch"],
                    architecture=architecture, smoke=args.smoke, threshold=threshold, match_budget=args.match_budget,
                    validation_target_mean_strokes=float(target_strokes),
                    validation_adaptive_mean_strokes=float(adaptive(val_probs, threshold).mean()),
                    test_size=len(test), examples=examples)
    (args.output / "evaluation_config.json").write_text(json.dumps(metadata, indent=2),
                                                        encoding="utf-8")
    print(f"Threshold: {threshold:.2f} | Adaptive accuracy: {accuracy:.2%} | Mean strokes: {average:.2f}")


if __name__ == "__main__":
    main()
