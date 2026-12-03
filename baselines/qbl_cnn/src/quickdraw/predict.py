from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from quickdraw.evaluate import load_checkpoint_model
from quickdraw.render import render_drawing
from quickdraw.utils import load_config, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict every prefix of one Quick Draw record")
    parser.add_argument("input", help="JSON file containing a Quick Draw record or drawing array")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = resolve_device(args.device)
    checkpoint_path = args.checkpoint or config["training"]["checkpoint"]
    model, categories = load_checkpoint_model(config, checkpoint_path, device)
    with Path(args.input).open("r", encoding="utf-8") as handle:
        item = json.load(handle)
    drawing = item["drawing"] if isinstance(item, dict) else item
    render_config = {
        key: config["data"][key]
        for key in ("image_size", "line_width", "margin", "render_scale")
    }

    output = []
    with torch.inference_mode():
        for prefix in range(1, len(drawing) + 1):
            image = render_drawing(drawing, prefix, **render_config)
            tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(device)
            probabilities = model(tensor).softmax(dim=1)[0]
            values, indices = probabilities.topk(min(args.top_k, len(categories)))
            output.append(
                {
                    "strokes_seen": prefix,
                    "prediction": categories[int(indices[0])],
                    "confidence": float(values[0]),
                    "top_k": [
                        {"word": categories[int(index)], "probability": float(value)}
                        for value, index in zip(values, indices, strict=True)
                    ],
                }
            )
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
