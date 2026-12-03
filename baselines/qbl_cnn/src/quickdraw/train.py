from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from quickdraw.data import PrefixDataset, load_records
from quickdraw.model import build_model
from quickdraw.utils import (
    load_categories,
    load_config,
    resolve_device,
    save_json,
    seed_everything,
)


def make_loader(dataset: PrefixDataset, batch_size: int, workers: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


@torch.inference_mode()
def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        predictions = model(images).argmax(dim=1)
        correct += int((predictions == labels).sum().item())
        total += labels.numel()
    return correct / total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the early-stroke CNN baseline")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-train-samples", type=int, help="Only for a quick smoke run")
    parser.add_argument("--max-val-samples", type=int, help="Only for a quick smoke run")
    parser.add_argument("--checkpoint", help="Override checkpoint output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed_everything(int(config["seed"]))
    device = resolve_device(args.device)
    data_config = config["data"]
    train_config = config["training"]
    categories = load_categories(data_config["categories"])

    train_records = load_records(data_config["manifest"], data_config["raw_dir"], "model_train")
    val_records = load_records(data_config["manifest"], data_config["raw_dir"], "val_select")
    if args.max_train_samples:
        train_records = train_records[: args.max_train_samples]
    if args.max_val_samples:
        val_records = val_records[: args.max_val_samples]

    batch_size = int(train_config["batch_size"])
    workers = int(train_config["num_workers"])
    train_loader = make_loader(
        PrefixDataset(train_records, data_config, mode="random"), batch_size, workers, True
    )
    val_loaders = {
        int(budget): make_loader(
            PrefixDataset(val_records, data_config, mode="budget", budget=int(budget)),
            batch_size,
            workers,
            False,
        )
        for budget in train_config["validation_budgets"]
    }

    model = build_model(config, len(categories)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config["weight_decay"]),
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    epochs = args.epochs or int(train_config["epochs"])
    checkpoint_path = Path(args.checkpoint or train_config["checkpoint"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_score = -1.0
    epochs_without_improvement = 0
    history: list[dict] = []
    started = time.time()

    print(f"device={device}, train={len(train_records)}, val={len(val_records)}")
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        progress = tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", leave=False)
        for batch in progress:
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item()) * labels.numel()
            sample_count += labels.numel()
            progress.set_postfix(loss=f"{loss_sum / sample_count:.4f}")

        budget_accuracy = {
            str(budget): accuracy(model, loader, device) for budget, loader in val_loaders.items()
        }
        score = sum(budget_accuracy.values()) / len(budget_accuracy)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / sample_count,
            "val_accuracy_by_budget": budget_accuracy,
            "val_mean_accuracy": score,
        }
        history.append(row)
        print(
            f"epoch={epoch:02d} loss={row['train_loss']:.4f} "
            f"val_mean={score:.4f} budgets={budget_accuracy}"
        )

        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": best_state,
                    "model_config": config["model"],
                    "categories": categories,
                    "epoch": epoch,
                    "val_mean_accuracy": score,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= int(train_config["patience"]):
                print("early stopping")
                break

    save_json(
        {
            "device": str(device),
            "elapsed_seconds": time.time() - started,
            "best_val_mean_accuracy": best_score,
            "history": history,
        },
        checkpoint_path.with_suffix(".history.json"),
    )
    print(f"saved best checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    main()
