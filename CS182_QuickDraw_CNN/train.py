import argparse
import csv
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.utils.data import DataLoader

from data_pipeline import STROKE_FEATURES, SketchDataset, collate_sketches, load_data, subset
from model import ARCHITECTURES, build_model, predict_logits

BUDGETS = (1, 2, 3, 4, 5, 8, 12)
ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    correct = sum((predict_logits(model, inputs, device).argmax(1) == labels.to(device)).sum().item()
                  for inputs, labels in loader)
    return correct / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--mode", choices=["baseline", "early", "drop", "pair-clean", "pair-drop"],
                        default="baseline")
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="baseline")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--late-lr", type=float,
                        help="Switch to this learning rate starting at epoch 6")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")

    if args.late_lr is not None and not 0 < args.late_lr < 0.001:
        parser.error("--late-lr must be greater than zero and less than 0.001")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels, splits = load_data(args.data, ROOT / "manifests")
    train_records, val_records = splits["model_train"], splits["val_select"]
    epochs = args.epochs
    if args.smoke:
        train_records, val_records = subset(train_records, 2), subset(val_records, 1)
        epochs = 1
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(vars(args), device=str(device), effective_epochs=epochs)
    (args.output / "run_config.json").write_text(json.dumps(config, default=str, indent=2),
                                                 encoding="utf-8")
    print(f"Device: {device} | Train: {len(train_records)} | Validation: {len(val_records)}", flush=True)
    stroke_features = STROKE_FEATURES.get(args.architecture)
    train_loader = DataLoader(
        SketchDataset(train_records, mode=args.mode, stroke_features=stroke_features),
        batch_size=args.batch_size, shuffle=True, collate_fn=collate_sketches,
    )
    val_loaders = [
        DataLoader(SketchDataset(val_records, budget=budget, stroke_features=stroke_features),
                   batch_size=args.batch_size, collate_fn=collate_sketches)
        for budget in (*BUDGETS, None)
    ]
    model = build_model(len(labels), args.architecture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best = -1
    with (args.output / "training_log.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", *[f"val_acc_{b}_strokes" for b in BUDGETS],
                         "val_mean", "val_full", "learning_rate"])
        for epoch in range(1, epochs + 1):
            if epoch == 6 and args.late_lr is not None:
                for group in optimizer.param_groups:
                    group["lr"] = args.late_lr
            learning_rate = optimizer.param_groups[0]["lr"]
            model.train()
            total_loss = 0
            for batch_index, (*views, targets) in enumerate(train_loader, 1):
                targets = targets.to(device)
                optimizer.zero_grad()
                loss = criterion(predict_logits(model, views[0], device), targets)
                if len(views) == 2:
                    loss = (loss + 0.3 * criterion(predict_logits(model, views[1], device), targets)) / 1.3
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(targets)
                if batch_index == 1 or batch_index % 25 == 0:
                    print(f"Epoch {epoch}, batch {batch_index}/{len(train_loader)}", flush=True)
            *scores, full = [accuracy(model, loader, device) for loader in val_loaders]
            mean = sum(scores) / len(scores)
            train_loss = total_loss / len(train_records)
            writer.writerow([epoch, train_loss, *scores, mean, full, learning_rate])
            file.flush()
            if mean > best:
                best = mean
                torch.save(dict(model_state_dict=model.state_dict(), labels=labels, epoch=epoch,
                                validation_mean=mean, smoke=args.smoke, architecture=args.architecture),
                           args.output / "cnn_baseline.pth")
            print(f"Epoch {epoch}/{epochs} | loss {train_loss:.4f} | validation mean {mean:.2%}"
                  f" | full sketch {full:.2%}", flush=True)


if __name__ == "__main__":
    main()
