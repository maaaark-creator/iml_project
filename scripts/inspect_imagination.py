"""Render the actually predicted candidate vectors; real futures are comparison panels only."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import SketchPrefixDataset
from src.data.render import iter_prefix_images
from src.data.spatial_future_dataset import resample_stroke
from src.models.config import ModelConfig
from src.models.spatial_imagination import ImaginationConfig, SpatialImaginationModel
from src.train.engine import select_device
from src.train.imagination_losses import spatial_future_loss


def font(size, bold=False):
    path = Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc")
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default(size=size)


def render_prediction(observed, points, count, render_config, scale=2):
    image = ImageOps.invert(observed).convert("RGB").resize((render_config.size * scale,) * 2)
    draw = ImageDraw.Draw(image)
    colors = ("#2563eb", "#ea580c", "#16a34a", "#7c3aed")
    coordinate_scale = (render_config.size - 1 - 2 * render_config.margin) / 255
    for horizon, coordinates in enumerate(points[:count]):
        xy = (coordinates + 1) * 127.5
        rendered = [((render_config.margin + x * coordinate_scale) * scale,
                     (render_config.margin + y * coordinate_scale) * scale) for x, y in xy]
        draw.line(rendered, fill=colors[horizon % len(colors)], width=max(1, round(render_config.line_width * scale)), joint="curve")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=("model_train", "val_select"), default="val_select")
    parser.add_argument("--key-id")
    parser.add_argument("--word", default="bicycle")
    parser.add_argument("--observed", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/spatial_imagination_preview")
    args = parser.parse_args()
    if args.observed < 1:
        parser.error("--observed must be positive")
    torch.set_num_threads(2)
    device = select_device(args.device)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "spatial_imagination_v2":
        raise ValueError("Use a spatial imagination v2 checkpoint.")
    encoder_config = ModelConfig(**checkpoint["encoder_config"])
    config = ImaginationConfig(**checkpoint["imagination_config"])
    model = SpatialImaginationModel(encoder_config, config, variant=checkpoint["variant"]).to(device).eval()
    model.load_state_dict(checkpoint["model_state"], strict=True)
    if model.variant == "baseline":
        raise ValueError("The baseline has no trained future generator; inspect auxiliary or imagination.")
    data = SketchPrefixDataset(PROJECT_ROOT, args.split, image_size=encoder_config.image_size)
    eligible = [row for row in data.records if (row["key_id"] == args.key_id if args.key_id else
                row["word"] == args.word and len(row["drawing"]) > args.observed)]
    if not eligible:
        raise ValueError("No matching drawing in the chosen split.")
    record = eligible[0]
    observed_steps = min(args.observed, len(record["drawing"]))
    frames = list(iter_prefix_images(record["drawing"], data.render_config))
    observed = frames[observed_steps - 1]
    image = torch.from_numpy(np.array(observed, dtype=np.float32) / 255).to(device)[None, None]
    with torch.inference_mode():
        result = model(image, torch.tensor([observed_steps], device=device), return_images=True)
        prediction = result.prediction
        probabilities = result.logits.softmax(-1)[0].cpu()
        base_probabilities = result.base_logits.softmax(-1)[0].cpu()
        priors = prediction.mixture_logits.softmax(-1)[0].cpu()
        count_probabilities = prediction.count_logits.softmax(-1)[0].cpu()
        coordinates = prediction.means[0].cpu()
        counts = count_probabilities.argmax(-1)
        targets = torch.zeros(1, config.future_strokes, config.points_per_stroke, 2, device=device)
        valid = torch.zeros(1, config.future_strokes, dtype=torch.bool, device=device)
        for horizon, stroke in enumerate(record["drawing"][observed_steps:observed_steps + config.future_strokes]):
            targets[0, horizon] = resample_stroke(stroke, config.points_per_stroke).to(device)
            valid[0, horizon] = True
        objective = spatial_future_loss(prediction, targets, valid)
    names = (PROJECT_ROOT / "selected_categories.txt").read_text(encoding="utf-8").splitlines()
    report = {"checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "variant": model.variant, "debug_run": checkpoint["debug_run"], "best_epoch": checkpoint.get("best_epoch"),
        "key_id": record["key_id"], "split": args.split, "true_label_for_display_only": record["word"],
        "observed_strokes": observed_steps, "predicted_class": names[int(probabilities.argmax())],
        "base_predicted_class": names[int(base_probabilities.argmax())], "class_probabilities": probabilities.tolist(),
        "future_nll_for_offline_comparison": float(objective.nll_per_observation[0]),
        "best_mode_mse_for_offline_comparison": float(objective.best_mode_mse_per_observation[0]),
        "candidates": [{"mode": mode, "mixture_probability": float(priors[mode]),
                        "classification_attention": float(result.candidate_weights[0, mode]) if result.candidate_weights is not None else None,
                        "future_count_probabilities": count_probabilities[mode].tolist(),
                        "displayed_future_count": int(counts[mode]), "normalized_points": coordinates[mode].tolist()}
                       for mode in range(config.num_candidates)],
        "note": "Only observed pixels/count enter the model. Labels and real futures appear in comparison panels only. K means at least K strokes."}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "predictions.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tile = encoder_config.image_size * 2
    columns = 3
    panels = 2 + config.num_candidates
    rows = (panels + columns - 1) // columns
    sheet = Image.new("RGB", (columns * (tile + 35) + 25, 120 + rows * (tile + 75)), "#f6f7fb")
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 12), "首笔空间续画：模型真实输出", font=font(25, True), fill="#111827")
    status = "调试试训；不能据此判断识别或续画效果" if checkpoint["debug_run"] else f"首笔选模，第{checkpoint['best_epoch']}轮权重"
    draw.text((20, 52), status, font=font(17), fill="#b45309" if checkpoint["debug_run"] else "#374151")
    draw.text((20, 82), "黑色=真实已见；蓝/橙/绿=依次预测的未来笔画。真实后续面板仅供对照。", font=font(15), fill="#4b5563")
    images = [("真实已见", ImageOps.invert(observed).convert("RGB").resize((tile, tile)), f"观察{observed_steps}笔"),
              ("真实后续（模型不可见）", ImageOps.invert(frames[min(len(frames) - 1, observed_steps + config.future_strokes - 1)]).convert("RGB").resize((tile, tile)),
               f"显示至第{min(len(frames), observed_steps + config.future_strokes)}笔")]
    for mode in range(config.num_candidates):
        images.append((f"候选{mode + 1} · 权重{priors[mode]:.0%}",
            render_prediction(observed, coordinates[mode].numpy(), int(counts[mode]), data.render_config),
            f"预测{int(counts[mode])}{'+' if counts[mode] == config.future_strokes else ''}笔后续"))
    for index, (title, panel, caption) in enumerate(images):
        row, column = divmod(index, columns)
        x, y = 20 + column * (tile + 35), 125 + row * (tile + 75)
        draw.text((x, y), title, font=font(16, True), fill="#111827")
        sheet.paste(panel, (x, y + 25))
        draw.text((x, y + tile + 32), caption, font=font(15), fill="#4b5563")
    sheet.save(args.output_dir / "candidate_futures.png")
    # Also expose the exact low-resolution probability-weighted maps read by the classifier.
    if result.candidate_images is not None:
        maps = result.candidate_images[0, :, -1].cpu().clamp(0, 1).numpy()
        strip = Image.new("L", (128 * config.num_candidates, 128), 255)
        for index, values in enumerate(maps):
            panel = Image.fromarray(np.rint((1 - values) * 255).astype(np.uint8)).resize((128, 128))
            strip.paste(panel, (128 * index, 0))
        strip.save(args.output_dir / "classifier_candidate_maps.png")
    print(json.dumps({"checkpoint": str(args.checkpoint), "debug_run": checkpoint["debug_run"],
                      "image": str(args.output_dir / "candidate_futures.png"), "predicted_class": report["predicted_class"]}), flush=True)


if __name__ == "__main__":
    main()
