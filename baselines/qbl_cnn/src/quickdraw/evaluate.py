from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from quickdraw.data import PrefixDataset, SketchRecord, load_records
from quickdraw.model import build_model
from quickdraw.render import render_drawing
from quickdraw.utils import load_config, resolve_device, save_json, seed_everything


def load_checkpoint_model(config: dict, checkpoint_path: str | Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = build_model(config, len(checkpoint["categories"]))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint["categories"]


@torch.inference_mode()
def collect_prefix_predictions(
    model: torch.nn.Module,
    records: list[SketchRecord],
    config: dict,
    device: torch.device,
) -> dict[str, list[dict]]:
    training = config["training"]
    dataset = PrefixDataset(records, config["data"], mode="all")
    loader = DataLoader(
        dataset,
        batch_size=int(training["batch_size"]),
        shuffle=False,
        num_workers=int(training["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    output: dict[str, list[dict]] = defaultdict(list)
    for batch in tqdm(loader, desc="predict prefixes", leave=False):
        logits = model(batch["image"].to(device, non_blocking=True))
        probabilities = logits.softmax(dim=1).cpu().numpy()
        labels = batch["label"].numpy()
        seen = batch["strokes_seen"].numpy()
        totals = batch["total_strokes"].numpy()
        for index, key_id in enumerate(batch["key_id"]):
            predicted = int(probabilities[index].argmax())
            output[key_id].append(
                {
                    "label": int(labels[index]),
                    "predicted": predicted,
                    "confidence": float(probabilities[index, predicted]),
                    "probabilities": probabilities[index].tolist(),
                    "strokes_seen": int(seen[index]),
                    "total_strokes": int(totals[index]),
                }
            )
    return output


def choose_at_budget(steps: list[dict], budget: int) -> dict:
    return steps[min(budget, len(steps)) - 1]


def choose_dynamic(steps: list[dict], threshold: float) -> dict:
    return next((step for step in steps if step["confidence"] >= threshold), steps[-1])


def classification_metrics(selected: list[dict], num_classes: int) -> dict:
    labels = [row["label"] for row in selected]
    predictions = [row["predicted"] for row in selected]
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "per_class_recall": recall_score(
            labels,
            predictions,
            labels=list(range(num_classes)),
            average=None,
            zero_division=0,
        ).tolist(),
        "average_strokes": float(np.mean([row["strokes_seen"] for row in selected])),
        "average_fraction_seen": float(
            np.mean([row["strokes_seen"] / row["total_strokes"] for row in selected])
        ),
    }


def select_threshold(predictions: dict[str, list[dict]], config: dict, num_classes: int):
    candidates = [float(value) for value in config["evaluation"]["threshold_candidates"]]
    final = [steps[-1] for steps in predictions.values()]
    final_accuracy = classification_metrics(final, num_classes)["accuracy"]
    target = float(config["evaluation"]["dynamic_target_fraction_of_final_accuracy"]) * final_accuracy
    table = []
    for threshold in candidates:
        metrics = classification_metrics(
            [choose_dynamic(steps, threshold) for steps in predictions.values()], num_classes
        )
        table.append({"threshold": threshold, **metrics})
    feasible = [row for row in table if row["accuracy"] >= target]
    if feasible:
        chosen = min(feasible, key=lambda row: (row["average_strokes"], -row["accuracy"]))
    else:
        chosen = max(table, key=lambda row: (row["accuracy"], -row["average_strokes"]))
    return chosen["threshold"], target, table


def save_prediction_rows(predictions: dict[str, list[dict]], path: Path, categories: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    probability_fields = [f"p_{category.replace(' ', '_')}" for category in categories]
    fields = [
        "key_id",
        "label_id",
        "predicted_id",
        "predicted_word",
        "confidence",
        "strokes_seen",
        "total_strokes",
        *probability_fields,
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key_id, steps in predictions.items():
            for step in steps:
                row = {
                    "key_id": key_id,
                    "label_id": step["label"],
                    "predicted_id": step["predicted"],
                    "predicted_word": categories[step["predicted"]],
                    "confidence": step["confidence"],
                    "strokes_seen": step["strokes_seen"],
                    "total_strokes": step["total_strokes"],
                }
                row.update(dict(zip(probability_fields, step["probabilities"], strict=True)))
                writer.writerow(row)


def save_figures(metrics: dict, final_rows: list[dict], categories: list[str], figure_dir: Path):
    figure_dir.mkdir(parents=True, exist_ok=True)
    budgets = [int(value) for value in metrics["fixed_budget"]]
    accuracies = [metrics["fixed_budget"][str(value)]["accuracy"] for value in budgets]
    plt.figure(figsize=(7, 4))
    plt.plot(budgets, accuracies, marker="o")
    plt.xlabel("Stroke budget")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(figure_dir / "accuracy_by_stroke_budget.png", dpi=180)
    plt.close()

    labels = [row["label"] for row in final_rows]
    predictions = [row["predicted"] for row in final_rows]
    matrix = confusion_matrix(labels, predictions, labels=list(range(len(categories))), normalize="true")
    plt.figure(figsize=(11, 9))
    sns.heatmap(matrix, xticklabels=categories, yticklabels=categories, cmap="Blues", vmin=0, vmax=1)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(figure_dir / "confusion_matrix_full.png", dpi=180)
    plt.close()


def save_case_examples(
    predictions: dict[str, list[dict]],
    records: list[SketchRecord],
    threshold: float,
    config: dict,
    categories: list[str],
    figure_dir: Path,
) -> dict[str, list[dict]]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    record_by_id = {record.key_id: record for record in records}
    early_correct: list[tuple[str, dict]] = []
    premature_error: list[tuple[str, dict]] = []
    for key_id, steps in predictions.items():
        selected = choose_dynamic(steps, threshold)
        if selected["strokes_seen"] >= selected["total_strokes"]:
            continue
        if selected["predicted"] == selected["label"]:
            early_correct.append((key_id, selected))
        elif steps[-1]["predicted"] == selected["label"]:
            premature_error.append((key_id, selected))

    selected_cases = {
        "useful_early_predictions": early_correct[:4],
        "premature_errors_corrected_later": premature_error[:4],
    }
    rows = [(kind, case) for kind, cases in selected_cases.items() for case in cases]
    if rows:
        columns = 4
        figure, axes = plt.subplots(2, columns, figsize=(12, 6), squeeze=False)
        for axis in axes.flat:
            axis.axis("off")
        render_config = {
            key: config["data"][key]
            for key in ("image_size", "line_width", "margin", "render_scale")
        }
        for row_index, (_, cases) in enumerate(selected_cases.items()):
            for column_index, (key_id, step) in enumerate(cases):
                record = record_by_id[key_id]
                image = render_drawing(record.drawing, step["strokes_seen"], **render_config)
                axis = axes[row_index, column_index]
                axis.imshow(image, cmap="gray_r", vmin=0, vmax=1)
                axis.set_title(
                    f"true: {categories[step['label']]}\n"
                    f"pred: {categories[step['predicted']]}\n"
                    f"stroke {step['strokes_seen']}/{step['total_strokes']}"
                )
                axis.axis("off")
        axes[0, 0].set_ylabel("Useful early", fontsize=11)
        axes[1, 0].set_ylabel("Premature error", fontsize=11)
        figure.tight_layout()
        figure.savefig(figure_dir / "early_prediction_examples.png", dpi=180)
        plt.close(figure)

    return {
        kind: [
            {
                "key_id": key_id,
                "label": categories[step["label"]],
                "prediction": categories[step["predicted"]],
                "strokes_seen": step["strokes_seen"],
                "total_strokes": step["total_strokes"],
                "confidence": step["confidence"],
            }
            for key_id, step in cases
        ]
        for kind, cases in selected_cases.items()
    }

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fixed-budget and dynamic stopping")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-samples", type=int, help="Debug only; limits each split")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed_everything(int(config["seed"]))
    device = resolve_device(args.device)
    checkpoint_path = args.checkpoint or config["training"]["checkpoint"]
    model, categories = load_checkpoint_model(config, checkpoint_path, device)
    data = config["data"]

    val_records = load_records(data["manifest"], data["raw_dir"], "val_select")
    test_records = load_records(data["manifest"], data["raw_dir"], "test")
    if args.max_samples:
        val_records = val_records[: args.max_samples]
        test_records = test_records[: args.max_samples]
    val_predictions = collect_prefix_predictions(model, val_records, config, device)
    threshold, target, threshold_table = select_threshold(val_predictions, config, len(categories))

    test_predictions = collect_prefix_predictions(model, test_records, config, device)
    fixed_metrics = {}
    for budget in config["evaluation"]["budgets"]:
        rows = [choose_at_budget(steps, int(budget)) for steps in test_predictions.values()]
        fixed_metrics[str(budget)] = classification_metrics(rows, len(categories))
    final_rows = [steps[-1] for steps in test_predictions.values()]
    dynamic_rows = [choose_dynamic(steps, threshold) for steps in test_predictions.values()]
    figure_dir = Path(config["evaluation"]["figure_dir"])
    case_examples = save_case_examples(
        test_predictions, test_records, threshold, config, categories, figure_dir
    )
    metrics = {
        "checkpoint": str(checkpoint_path),
        "num_test_drawings": len(test_predictions),
        "fixed_budget": fixed_metrics,
        "full_drawing": classification_metrics(final_rows, len(categories)),
        "dynamic_stopping": {
            "threshold": threshold,
            **classification_metrics(dynamic_rows, len(categories)),
        },
        "threshold_selection": {
            "split": "val_select",
            "target_accuracy": target,
            "candidates": threshold_table,
        },
        "case_examples": case_examples,
    }

    output_dir = Path(config["evaluation"]["output_dir"])
    save_json(metrics, output_dir / "metrics.json")
    save_prediction_rows(test_predictions, output_dir / "test_prefix_predictions.csv", categories)
    save_figures(metrics, final_rows, categories, figure_dir)
    print(f"dynamic threshold selected on val_select: {threshold:.2f}")
    print(f"full accuracy: {metrics['full_drawing']['accuracy']:.4f}")
    print(
        "dynamic: "
        f"accuracy={metrics['dynamic_stopping']['accuracy']:.4f}, "
        f"average_strokes={metrics['dynamic_stopping']['average_strokes']:.2f}"
    )
    print(f"saved metrics to {output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
