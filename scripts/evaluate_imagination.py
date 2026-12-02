"""Evaluate one completed V2 variant on a clean, frozen validation or test split."""

import argparse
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
from src.train.checkpoints import atomic_json_save, data_fingerprint, file_sha256
from src.train.engine import seed_everything, select_device
from src.train.imagination_engine import evaluate_imagination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=("val_select", "test"), default="test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/imagination_evaluation.json")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (checkpoint.get("format") != "spatial_imagination_v2" or checkpoint.get("debug_run", True)
            or not checkpoint.get("stage_complete")):
        raise ValueError("Use best.pt from a completed, non-debug V2 run.")
    if checkpoint["data_fingerprint"] != data_fingerprint(PROJECT_ROOT):
        raise ValueError("The checkpoint data/config fingerprint differs from this checkout.")
    config = checkpoint["training_config"]
    torch.set_num_threads(config["torch_num_threads"])
    seed_everything(config["seed"])
    device = select_device(args.device)
    encoder_config = ModelConfig(**checkpoint["encoder_config"])
    model_config = ImaginationConfig(**checkpoint["imagination_config"])
    model = SpatialImaginationModel(encoder_config, model_config, variant=checkpoint["variant"],
                                    initialize_pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    data = SpatialFutureDataset(PROJECT_ROOT, args.split, image_size=encoder_config.image_size,
                                budgets=config["prefix_budgets"], weights=config["prefix_weights"],
                                points_per_stroke=model_config.points_per_stroke,
                                future_strokes=model_config.future_strokes, include_full=True)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, collate_fn=collate_spatial_futures)
    metrics = evaluate_imagination(model, loader, config, device)
    report = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": file_sha256(args.checkpoint),
              "variant": checkpoint["variant"], "split": args.split, "device": str(device),
              "selection_metric": "val_select first_accuracy", "best_epoch": checkpoint["best_epoch"],
              "data_fingerprint": checkpoint["data_fingerprint"], "metrics": metrics}
    atomic_json_save(report, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
