"""Train baseline / spatial auxiliary / imagination fusion with the same first-stroke objective."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.spatial_future_dataset import SpatialFutureDataset, collate_spatial_futures
from src.models.config import ModelConfig
from src.models.spatial_imagination import ImaginationConfig, SpatialImaginationModel
from src.train.checkpoints import (atomic_json_save, atomic_torch_save, capture_rng,
                                   cpu_state, data_fingerprint, file_sha256, restore_rng)
from src.train.engine import seed_everything, select_device
from src.train.imagination_engine import evaluate_imagination, train_imagination_epoch


def configuration_signature(config, variant, limit_per_class, max_steps):
    signature = deepcopy(config)
    for name in ("epochs", "log_every_steps", "device", "torch_num_threads"):
        signature.pop(name, None)
    return json.dumps({"config": signature, "variant": variant, "limit_per_class": limit_per_class,
                       "max_steps": max_steps}, sort_keys=True)


def validate_training_config(config):
    positive = ("batch_size", "accumulation_steps", "epochs", "patience", "torch_num_threads")
    if any(config[key] < 1 for key in positive):
        raise ValueError("Batch size, accumulation, epochs, patience and CPU threads must be positive.")
    if (not config["prefix_budgets"] or config["prefix_budgets"][0] != 1
            or any(k < 1 for k in config["prefix_budgets"])
            or len(set(config["prefix_budgets"])) != len(config["prefix_budgets"])):
        raise ValueError("Unique prefix budgets must begin with one observed stroke.")
    weights = config["prefix_weights"]
    if len(weights) != len(config["prefix_budgets"]) or any(w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("Prefix weights must match budgets and have a positive sum.")
    if any(config[key] < 0 for key in ("augmentation_weight", "prediction_weight", "count_weight", "weight_decay")):
        raise ValueError("Loss, augmentation and decay weights cannot be negative.")
    if config["gradient_clip"] <= 0 or any(value <= 0 for value in config["optimizer"].values()):
        raise ValueError("Gradient clip and learning rates must be positive.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("baseline", "auxiliary", "imagination"))
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/spatial_imagination.json")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--init-checkpoint", type=Path)
    sources.add_argument("--resume", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--accumulation-steps", type=int)
    parser.add_argument("--limit-per-class", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--no-augmentation", action="store_true")
    args = parser.parse_args()
    for name in ("epochs", "batch_size", "accumulation_steps", "limit_per_class", "max_steps"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error("Epoch, batch, accumulation and debugging limits must be positive.")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    for name in ("epochs", "batch_size", "accumulation_steps"):
        if getattr(args, name) is not None:
            config[name] = getattr(args, name)
    if args.no_augmentation:
        config["augmentation_weight"] = 0.0
    validate_training_config(config)
    torch.set_num_threads(config["torch_num_threads"])
    seed_everything(config["seed"])
    device = select_device(args.device or config["device"])
    incoming = args.resume or args.init_checkpoint or PROJECT_ROOT / "checkpoints/convnext_tiny/warmup/best.pt"
    checkpoint = torch.load(incoming, map_location="cpu", weights_only=True)
    if args.resume and (checkpoint.get("format") != "spatial_imagination_v2" or "optimizer_state" not in checkpoint):
        raise ValueError("Resume requires last.pt from the spatial imagination experiment.")
    if not args.resume and (checkpoint.get("stage") != "warmup" or not checkpoint.get("stage_complete")):
        raise ValueError("A new experiment requires a completed A-stage warmup/best.pt.")
    encoder_config = ModelConfig(**checkpoint["encoder_config" if args.resume else "model_config"])
    model_config = ImaginationConfig(**config["model"])
    signature = configuration_signature(config, args.variant, args.limit_per_class, args.max_steps)
    fingerprint = data_fingerprint(PROJECT_ROOT)
    debug = args.limit_per_class is not None or args.max_steps is not None
    if checkpoint.get("debug_run", False) and not debug:
        raise ValueError("A debug checkpoint cannot initialize a formal full-data experiment.")
    model = SpatialImaginationModel(encoder_config, model_config, variant=args.variant).to(device)
    output = args.output_dir or (args.resume.parent if args.resume else
                                  PROJECT_ROOT / "checkpoints/spatial_imagination_v2" / args.variant)
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume and any((output / name).exists() for name in ("best.pt", "last.pt")):
        raise FileExistsError(f"Existing checkpoints in {output}; resume or choose another output directory.")
    if args.resume:
        if checkpoint["configuration_signature"] != signature or checkpoint["data_fingerprint"] != fingerprint:
            raise ValueError("Resume requires the same data, variant, training settings and debug limits.")
        model.load_state_dict(checkpoint["model_state"], strict=True)
    else:
        model.initialize_from_warmup(checkpoint)
    common_data = {"budgets": config["prefix_budgets"], "weights": config["prefix_weights"],
                   "future_strokes": model_config.future_strokes, "points_per_stroke": model_config.points_per_stroke,
                   "limit_per_class": args.limit_per_class, "image_size": encoder_config.image_size}
    train_data = SpatialFutureDataset(PROJECT_ROOT, "model_train", augmentation_weight=config["augmentation_weight"], **common_data)
    validation_data = SpatialFutureDataset(PROJECT_ROOT, "val_select", include_full=True, **common_data)
    generator = torch.Generator().manual_seed(config["seed"])
    common_loader = {"batch_size": config["batch_size"], "num_workers": 0, "collate_fn": collate_spatial_futures,
                     "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_data, shuffle=True, generator=generator, **common_loader)
    validation_loader = DataLoader(validation_data, shuffle=False, **common_loader)
    optimizer = torch.optim.AdamW(model.optimizer_groups(config["optimizer"]), weight_decay=config["weight_decay"])
    best_score, best_state, best_epoch, stale, history, start_epoch = None, None, None, 0, [], 0
    if args.resume:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        best_score, best_state, best_epoch = checkpoint["best_score"], checkpoint["best_model_state"], checkpoint["best_epoch"]
        stale, history, start_epoch = checkpoint["stale_epochs"], checkpoint["history"], checkpoint["completed_epochs"]
        restore_rng(checkpoint["rng_state"], generator)
    if start_epoch >= config["epochs"]:
        raise ValueError("The requested total epoch limit is already complete; increase --epochs to continue.")
    metadata = {"format": "spatial_imagination_v2", "variant": args.variant, "debug_run": debug,
                "encoder_config": encoder_config.to_dict(), "imagination_config": model_config.to_dict(),
                "training_config": config, "configuration_signature": signature, "data_fingerprint": fingerprint,
                "init_checkpoint": checkpoint["init_checkpoint"] if args.resume else str(incoming.resolve()),
                "init_checkpoint_sha256": checkpoint["init_checkpoint_sha256"] if args.resume else file_sha256(incoming),
                "train_drawings": len(train_data), "validation_drawings": len(validation_data),
                "limit_per_class": args.limit_per_class, "max_steps": args.max_steps,
                "selection_metric": "first_accuracy", "device": str(device), "torch_version": str(torch.__version__),
                "stage_complete": False, "render_config": train_data.render_config.to_dict()}
    atomic_json_save(metadata, output / "run_config.json")
    print(json.dumps({"event": "initialized", "variant": args.variant, "debug_run": debug,
        "train_drawings": len(train_data), "validation_drawings": len(validation_data), "device": str(device),
        "selection_metric": "first_accuracy", "candidates": model_config.num_candidates}), flush=True)
    del checkpoint
    for epoch in range(start_epoch, config["epochs"]):
        train_data.set_epoch(epoch)
        print(json.dumps({"event": "epoch_start", "epoch": epoch + 1, "total_epochs": config["epochs"]}), flush=True)
        training = train_imagination_epoch(model, train_loader, optimizer, config, device, max_steps=args.max_steps)
        validation = evaluate_imagination(model, validation_loader, config, device, max_steps=args.max_steps)
        score = validation["first_accuracy"]
        history.append({"epoch": epoch + 1, "train": training, "validation": validation})
        print(json.dumps(history[-1]), flush=True)
        current = cpu_state(model)
        if best_score is None or score > best_score:
            best_score, best_state, best_epoch, stale = score, current, epoch + 1, 0
            atomic_torch_save({**metadata, "model_state": best_state, "history": history,
                               "best_score": best_score, "best_epoch": best_epoch}, output / "best.pt")
        else:
            stale += 1
        atomic_torch_save({**metadata, "model_state": current, "best_model_state": best_state,
            "optimizer_state": optimizer.state_dict(), "rng_state": capture_rng(generator),
            "best_score": best_score, "best_epoch": best_epoch, "history": history,
            "stale_epochs": stale, "completed_epochs": epoch + 1}, output / "last.pt")
        atomic_json_save(history, output / "history.json")
        if stale >= config["patience"]:
            break
    model.load_state_dict(best_state)
    artifact = {**metadata, "model_state": cpu_state(model), "history": history, "stage_complete": True,
                "best_score": best_score, "best_epoch": best_epoch, "completed_epochs": len(history),
                "stop_reason": "early_stopping" if stale >= config["patience"] else "epoch_limit"}
    atomic_torch_save(artifact, output / "best.pt")
    atomic_json_save({key: value for key, value in artifact.items() if key not in ("model_state", "history")}, output / "summary.json")
    print(json.dumps({"event": "completed", "best_epoch": best_epoch, "first_accuracy": best_score,
                      "checkpoint": str(output / "best.pt"), "debug_run": debug}), flush=True)


if __name__ == "__main__":
    main()
