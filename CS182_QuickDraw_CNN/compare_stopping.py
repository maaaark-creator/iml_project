"""Compare confidence-only and confidence-plus-margin stopping on a frozen CNN."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from evaluate import predict
import matplotlib.pyplot as plt
from train import BUDGETS, ROOT
from data_pipeline import STROKE_FEATURES, load_data, subset
from model import build_model


class PrefixScores:
    def __init__(self, probabilities, targets):
        self.lengths = np.array([len(seq) for seq in probabilities])
        shape = (len(probabilities), self.lengths.max())
        self.confidence = np.full(shape, -1.0)
        self.margin = np.full(shape, -1.0)
        self.correct = np.zeros(shape, dtype=bool)
        for index, (seq, target) in enumerate(zip(probabilities, targets)):
            top = np.partition(seq, -2, axis=1)[:, -2:]
            length = len(seq)
            self.confidence[index, :length] = top[:, 1]
            self.margin[index, :length] = top[:, 1] - top[:, 0]
            self.correct[index, :length] = seq.argmax(axis=1) == target

    def metrics(self, stops):
        accuracy = self.correct[np.arange(len(stops)), stops - 1].mean()
        return float(accuracy), float(stops.mean())

    def adaptive(self, threshold, margin):
        hits = (self.confidence >= threshold) & (self.margin >= margin)
        stops = np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, self.lengths)
        return self.metrics(stops)


def choose_policy(candidates, budget):
    feasible = [row for row in candidates if row[3] <= budget + 1e-9]
    return max(feasible, key=lambda row: (row[2], -row[3], -row[1], -row[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--budgets", type=float, nargs="+", default=[1, 1.5, 2, 2.2, 2.6, 3, 3.5, 4])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or any(not np.isfinite(b) or b < 1 for b in args.budgets):
        parser.error("batch size must be positive and budgets must be finite and at least 1")
    if args.output.exists():
        parser.error("output already exists; use a new directory")

    labels, splits = load_data(args.data, ROOT / "manifests")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["labels"] != labels:
        parser.error("checkpoint label mapping differs from the data manifest")
    if checkpoint.get("smoke") and not args.smoke:
        parser.error("use --smoke with a smoke checkpoint")
    architecture = checkpoint.get("architecture", "baseline")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(len(labels), architecture).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    features = STROKE_FEATURES.get(architecture)

    def collect(split):
        records = splits[split]
        if args.smoke:
            records = subset(records, 1)
        print(f"Predicting {split}: {len(records)} drawings", flush=True)
        probs = predict(model, records, device, args.batch_size, stroke_features=features)
        return PrefixScores(probs, [label for _, label, _ in records])

    val = collect("val_select")
    candidates = {}
    print("Selecting thresholds on validation data", flush=True)
    for policy, margins in (("confidence", [0.0]),
                            ("confidence_margin", np.linspace(0, 0.5, 11))):
        candidates[policy] = [
            (threshold, margin, *val.adaptive(threshold, margin))
            for threshold in [*np.linspace(0, 1, 101), 1.01]
            for margin in margins
        ]

    selected = [(policy, budget, choose_policy(grid, budget))
                for policy, grid in candidates.items() for budget in sorted(set(args.budgets))]
    test = collect("test")
    rows = []
    for budget in BUDGETS:
        validation = val.metrics(np.minimum(val.lengths, budget))
        testing = test.metrics(np.minimum(test.lengths, budget))
        rows.append(("fixed", budget, "", "", *validation, *testing))
    for policy, budget, (threshold, margin, val_acc, val_strokes) in selected:
        rows.append((policy, budget, threshold, margin, val_acc, val_strokes,
                     *test.adaptive(threshold, margin)))

    args.output.mkdir(parents=True)
    with (args.output / "stopping_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["strategy", "budget", "confidence_threshold", "margin_threshold",
                         "val_accuracy", "val_mean_strokes", "test_accuracy", "test_mean_strokes"])
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(7, 4))
    for policy, label in (("fixed", "Fixed strokes"), ("confidence", "Confidence"),
                          ("confidence_margin", "Confidence + margin")):
        points = sorted((row[-1], 100 * row[-2]) for row in rows if row[0] == policy)
        ax.plot(*zip(*points), marker="o", label=label)
    ax.set(xlabel="Mean strokes on test set", ylabel="Test accuracy (%)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(args.output / "accuracy_vs_mean_strokes.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison to {args.output}", flush=True)


if __name__ == "__main__":
    main()
