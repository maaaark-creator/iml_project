"""Frozen-model evaluation and paired error audit; no training or tuning."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import SketchPrefixDataset, collate_drawings
from src.data.render import iter_prefix_images
from src.train.checkpoints import data_fingerprint
from src.train.engine import select_device


BUDGETS = (1, 2, 3, 5)
NAMES_ZH = ("飞机", "香蕉", "自行车", "蝴蝶", "仙人掌", "鱼", "花", "吉他", "房子",
            "冰淇淋", "钥匙", "剪刀", "牙刷", "雨伞", "手表")


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_checkpoint(path, device):
    # Use one byte snapshot for its hash and its loaded weights.
    raw = path.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    checkpoint = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if checkpoint["debug_run"] or not checkpoint.get("stage_complete"):
        raise ValueError("Only completed formal checkpoints may be used here.")
    if checkpoint["data_fingerprint"] != data_fingerprint(PROJECT_ROOT):
        raise ValueError("Checkpoint data/config fingerprint differs from this checkout.")
    from src.models import ModelConfig, SketchModel
    model = SketchModel(ModelConfig(**checkpoint["model_config"]), initialize_pretrained=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    selected_score = checkpoint["best_score"]
    key = "mean_budget_accuracy" if checkpoint["stage"] == "finetune" else "loss"
    best = (max if key == "mean_budget_accuracy" else min)(checkpoint["history"],
                                                            key=lambda row: row["validation"][key])
    info = {"path": str(path.resolve()), "sha256": checksum, "stage": checkpoint["stage"],
            "selected_epoch": best["epoch"], "selection_metric": key,
            "selection_value": best["validation"][key], "completed_epochs": checkpoint["completed_epochs"],
            "recorded_validation": best["validation"], "raw_best_score": selected_score}
    return model.to(device).eval(), info


def choose_indices(lengths, budget):
    if budget == "full":
        return lengths - 1
    return np.minimum(lengths, budget) - 1


def binary_summary(probs, labels):
    n = len(labels)
    if not n:
        return {"drawings": 0}
    pred = probs.argmax(-1)
    ranking = np.argsort(-probs, axis=-1, kind="stable")
    correct = pred == labels
    confidence = probs.max(-1)
    conf = np.zeros((15, 15), dtype=np.int64)
    np.add.at(conf, (labels, pred), 1)
    f1 = 2 * conf.diagonal() / np.maximum(conf.sum(0) + conf.sum(1), 1)
    per_class = []
    for label in range(15):
        mask = labels == label
        if mask.any():
            per_class.append({"label_id": label, "name": NAMES_ZH[label], "drawings": int(mask.sum()),
                              "correct": int(correct[mask].sum()), "accuracy": float(correct[mask].mean())})
    ece = 0.0
    for lower in np.arange(0, 1, 0.1):
        mask = (confidence >= lower) & ((confidence < lower + 0.1) if lower < 0.9 else (confidence <= 1))
        if mask.any():
            ece += float(mask.mean() * abs(confidence[mask].mean() - correct[mask].mean()))
    return {"drawings": n, "correct": int(correct.sum()), "errors": int((~correct).sum()),
            "accuracy": float(correct.mean()), "top3_accuracy": float((ranking[:, :3] == labels[:, None]).any(1).mean()),
            "top5_accuracy": float((ranking[:, :5] == labels[:, None]).any(1).mean()),
            "macro_f1": float(f1.mean()), "nll": float(-np.log(probs[np.arange(n), labels].clip(1e-12)).mean()),
            "ece_10_bins": ece, "errors_with_confidence_at_least_0_9": int(((~correct) & (confidence >= 0.9)).sum()),
            "per_class": per_class, "confusion_matrix": conf.tolist()}


def paired_stats(base_correct, final_correct):
    wins = int((~base_correct & final_correct).sum())
    losses = int((base_correct & ~final_correct).sum())
    discordant = wins + losses
    pvalue = (min(1.0, (2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))) /
                  (1 << discordant)) if discordant else 1.0)
    return {"base_wrong_final_right": wins, "base_right_final_wrong": losses,
            "both_wrong": int((~base_correct & ~final_correct).sum()),
            "both_right": int((base_correct & final_correct).sum()),
            "net_additional_correct": wins - losses,
            "accuracy_difference_pp": float((final_correct.mean() - base_correct.mean()) * 100),
            "mcnemar_exact_two_sided_p": pvalue}


def paired_bootstrap(differences, labels, *, repetitions=2000):
    # Resample whole drawings within each class, retaining all budgets together.
    rng = np.random.default_rng(20261202)
    boot = np.zeros(repetitions)
    for label in range(15):
        group = differences[labels == label]
        for start in range(0, repetitions, 100):
            indices = rng.integers(0, len(group), size=(min(100, repetitions - start), len(group)))
            boot[start:start + len(indices)] += group[indices].sum(1) / len(labels)
    return {"difference_pp": float(differences.mean() * 100),
            "paired_stratified_bootstrap_95pct_ci_pp": (np.quantile(boot, [0.025, 0.975]) * 100).tolist(),
            "bootstrap_repetitions": repetitions, "resampling_unit": "whole drawing, stratified by class"}


def summarize_split(records, base_prob, final_prob):
    labels = np.array([row["label_id"] for row in records])
    lengths = np.array([row["num_strokes"] for row in records])
    offsets = np.array([row["offset"] for row in records])
    summary = {"drawings": len(records), "prefix_frames": int(lengths.sum()), "budgets": {},
               "incomplete_only": {}, "fraction_of_strokes": {}, "error_diagnostics": {},
               "metrics_note": "Budgets use min(k,T); incomplete_only uses T>k. Fractions are offline evaluation only."}
    base_budget_correct, final_budget_correct = [], []
    budget_correct = {}
    for budget in (*BUDGETS, "full"):
        indices = offsets + choose_indices(lengths, budget)
        bp, fp = base_prob[indices], final_prob[indices]
        bc, fc = bp.argmax(-1) == labels, fp.argmax(-1) == labels
        key = str(budget)
        paired = paired_stats(bc, fc)
        paired.update(paired_bootstrap(fc.astype(float) - bc, labels))
        summary["budgets"][key] = {"image_A_saved": binary_summary(bp, labels),
                                     "temporal_C_saved": binary_summary(fp, labels), "paired": paired}
        budget_correct[key] = (bc, fc)
        if budget != "full":
            base_budget_correct.append(bc)
            final_budget_correct.append(fc)
            incomplete = lengths > budget
            summary["incomplete_only"][key] = {"drawings": int(incomplete.sum()),
                "already_complete_fraction": float((~incomplete).mean()),
                "image_A_saved": binary_summary(bp[incomplete], labels[incomplete]),
                "temporal_C_saved": binary_summary(fp[incomplete], labels[incomplete])}
    base_mean = np.stack(base_budget_correct, axis=1).mean(1)
    final_mean = np.stack(final_budget_correct, axis=1).mean(1)
    summary["mean_budget_accuracy"] = {"image_A_saved": float(base_mean.mean()),
        "temporal_C_saved": float(final_mean.mean()), "paired": paired_bootstrap(final_mean - base_mean, labels)}
    # Correct the five paired per-budget p-values as one descriptive family.
    pairs = sorted(((key, row["paired"]["mcnemar_exact_two_sided_p"])
                    for key, row in summary["budgets"].items()), key=lambda pair: pair[1])
    maximum = 0.0
    for rank, (key, value) in enumerate(pairs):
        maximum = max(maximum, min(1.0, value * (len(pairs) - rank)))
        summary["budgets"][key]["paired"]["mcnemar_holm_adjusted_p"] = maximum
    for fraction in (0.1, 0.25, 0.5, 0.75, 1.0):
        indices = offsets + np.maximum(1, np.ceil(lengths * fraction).astype(int)) - 1
        summary["fraction_of_strokes"][str(fraction)] = {
            "image_A_saved": binary_summary(base_prob[indices], labels),
            "temporal_C_saved": binary_summary(final_prob[indices], labels)}
    full_correct = budget_correct["full"][1]
    for budget in BUDGETS:
        indices = offsets + choose_indices(lengths, budget)
        bc, fc = budget_correct[str(budget)]
        wrong = ~fc
        final_predictions = final_prob[indices].argmax(-1)
        confusion_pairs = Counter((int(labels[i]), int(final_predictions[i])) for i in np.flatnonzero(wrong))
        cross_labels = defaultdict(list)
        if budget <= 3:
            for index, record in enumerate(records):
                cross_labels[record["prefix_hashes"][str(budget)]].append(index)
        ambiguous_groups = [members for members in cross_labels.values()
                            if len({int(labels[i]) for i in members}) > 1]
        summary["error_diagnostics"][str(budget)] = {
            "final_errors": int(wrong.sum()), "same_drawing_correct_when_complete": int((wrong & full_correct).sum()),
            "correct_when_complete_fraction_of_early_errors": float((wrong & full_correct).sum() / max(wrong.sum(), 1)),
            "final_errors_image_A_correct": int((wrong & bc).sum()),
            "errors_on_incomplete_drawings": int((wrong & (lengths > budget)).sum()),
            "exact_raster_cross_label_collision_groups": len(ambiguous_groups),
            "exact_raster_cross_label_collision_drawings": sum(map(len, ambiguous_groups)),
            "collision_note": "Zero collisions does not imply absence of semantic ambiguity; raster equality ignores history at k>1.",
            "most_common_confusions": [{"true": NAMES_ZH[a], "predicted": NAMES_ZH[b], "count": count}
                                       for (a, b), count in confusion_pairs.most_common(10)]}
    return summary


def evaluate_split(split, base_model, final_model, device, out, batch_size):
    started = time.monotonic()
    data = SketchPrefixDataset(PROJECT_ROOT, split, image_size=final_model.config.image_size)
    loader = DataLoader(data, batch_size=batch_size, shuffle=False, collate_fn=collate_drawings)
    records, base_parts, final_parts = [], [], []
    offset = 0
    with torch.inference_mode():
        for raw in loader:
            frames, valid = raw["frames"].to(device), raw["valid_steps"].to(device)
            base_logits = base_model.image_logits(frames, valid)
            final_logits = final_model(frames, valid, predict_future=False).logits
            bp = base_logits.softmax(-1).cpu().numpy()
            fp = final_logits.softmax(-1).cpu().numpy()
            if not np.isfinite(bp).all() or not np.isfinite(fp).all():
                raise ValueError("Nonfinite class probabilities.")
            lengths = raw["valid_steps"].sum(1).tolist()
            for row, length in enumerate(lengths):
                hashes, ink = {}, {}
                for budget in (1, 2, 3):
                    pixels = (raw["frames"][row, min(budget, length) - 1, 0].numpy() * 255).round().astype(np.uint8)
                    hashes[str(budget)] = hashlib.sha256(pixels.tobytes()).hexdigest()
                    ink[str(budget)] = float((pixels > 127).mean())
                index = len(records)
                assert raw["key_id"][row] == data.records[index]["key_id"]
                records.append({"index": index, "key_id": raw["key_id"][row],
                    "label_id": int(raw["labels"][row]), "word": data.records[index]["word"],
                    "num_strokes": length, "offset": offset, "prefix_hashes": hashes, "ink_fraction": ink})
                base_parts.append(bp[row, :length])
                final_parts.append(fp[row, :length])
                offset += length
            if len(records) % 200 == 0 or len(records) == len(data):
                print(json.dumps({"event": "prediction_progress", "split": split, "drawings": len(records),
                    "total": len(data), "elapsed_seconds": round(time.monotonic() - started, 1)}), flush=True)
    base_prob, final_prob = np.concatenate(base_parts), np.concatenate(final_parts)
    np.savez_compressed(out / f"{split}_probabilities.npz", image_A_saved=base_prob, temporal_C_saved=final_prob)
    with (out / f"{split}_records.ndjson").open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = summarize_split(records, base_prob, final_prob)
    summary["elapsed_seconds"] = round(time.monotonic() - started, 2)
    save_json(out / f"{split}_summary.json", summary)
    return summary, data, records, base_prob, final_prob


def font(size, bold=False):
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default(size=size)


def make_galleries(data, records, base_prob, final_prob, out):
    lengths = np.array([row["num_strokes"] for row in records])
    offsets = np.array([row["offset"] for row in records])
    labels = np.array([row["label_id"] for row in records])
    p1 = final_prob[offsets].argmax(-1)
    p2 = final_prob[offsets + np.minimum(lengths, 2) - 1].argmax(-1)
    full = final_prob[offsets + lengths - 1].argmax(-1)
    b1 = base_prob[offsets].argmax(-1)
    b2 = base_prob[offsets + np.minimum(lengths, 2) - 1].argmax(-1)
    groups = [
        ("早期两模型均错，完整图C能认对", np.flatnonzero((p1 != labels) & (b1 != labels) & (full == labels) & (lengths >= 3))),
        ("同一可见图A认对，C认错", np.flatnonzero(((p1 != labels) & (b1 == labels)) | ((p2 != labels) & (b2 == labels)))),
        ("C看到完整图仍认错", np.flatnonzero(full != labels)),
    ]
    rng = np.random.default_rng(20261202)
    selection = []
    for group, indices in groups:
        for index in rng.choice(indices, size=min(4, len(indices)), replace=False):
            selection.append((group, int(index)))
    gallery_info = []
    cell_width, row_height = 190, 200
    for page in range(0, len(selection), 6):
        chosen = selection[page:page + 6]
        sheet = Image.new("RGB", (1160, 100 + len(chosen) * row_height), "#f6f7fb")
        draw = ImageDraw.Draw(sheet)
        draw.text((24, 14), "验证集错例：补充笔画能否消除歧义？", font=font(26, True), fill="#111827")
        draw.text((24, 54), "固定随机抽样；A=已保存图像预热模型，C=最终时序模型。示例不能证明人类识别上限。", font=font(16), fill="#374151")
        for slot, (group, index) in enumerate(chosen):
            record = records[index]
            images = list(iter_prefix_images(data.records[index]["drawing"], data.render_config))
            top = 95 + slot * row_height
            draw.text((20, top), f"{page + slot + 1:02d}  {NAMES_ZH[record['label_id']]} · 共{len(images)}笔", font=font(20, True), fill="#111827")
            draw.text((20, top + 32), group[:13], font=font(15), fill="#4b5563")
            draw.text((20, top + 54), group[13:], font=font(15), fill="#4b5563")
            draw.text((20, top + 88), f"ID末位 {record['key_id'][-7:]}", font=font(14), fill="#6b7280")
            case = {"case": page + slot + 1, "group": group, "key_id": record["key_id"],
                    "label": record["word"], "index": index, "num_strokes": len(images), "predictions": {}}
            for column, budget in enumerate((1, 2, 3, "full")):
                t = len(images) - 1 if budget == "full" else min(budget, len(images)) - 1
                x = 330 + column * cell_width
                image = ImageOps.invert(images[t]).convert("RGB")
                sheet.paste(image, (x, top + 20))
                bp, fp = base_prob[record["offset"] + t], final_prob[record["offset"] + t]
                pred = int(fp.argmax())
                text_color = "#15803d" if pred == record["label_id"] else "#b91c1c"
                draw.text((x, top - 3), "完整图" if budget == "full" else f"前{budget}笔", font=font(16), fill="#374151")
                draw.text((x, top + 149), f"C:{NAMES_ZH[pred]} {fp[pred]:.0%}", font=font(15), fill=text_color)
                draw.text((x, top + 172), f"A:{NAMES_ZH[int(bp.argmax())]}", font=font(15), fill="#4b5563")
                case["predictions"][str(budget)] = {"C": NAMES_ZH[pred], "confidence": float(fp[pred]),
                    "A": NAMES_ZH[int(bp.argmax())], "observed_strokes": t + 1}
            gallery_info.append(case)
        sheet.save(out / f"error_cases_{page // 6 + 1}.png")
    # A separate first-stroke sheet avoids giving the answer or future evidence.
    blind = Image.new("RGB", (1000, 120 + 3 * 210), "white")
    draw = ImageDraw.Draw(blind)
    draw.text((24, 16), "盲看首笔：只看当前信息，能否判断类别？", font=font(25, True), fill="#111827")
    draw.text((24, 58), "这些样本从错例组抽取，不能用于估计整体人类准确率。答案见error_cases.json。", font=font(16), fill="#4b5563")
    for position, (_, index) in enumerate(selection):
        row, column = divmod(position, 4)
        x, y = column * 250 + 50, 110 + row * 210
        first = next(iter_prefix_images(data.records[index]["drawing"], data.render_config))
        blind.paste(ImageOps.invert(first).convert("RGB"), (x, y + 30))
        draw.text((x, y), f"样本 {position + 1:02d}", font=font(18, True), fill="#111827")
    blind.save(out / "blind_first_strokes.png")
    save_json(out / "error_cases.json", gallery_info)
    return gallery_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/final_evaluation")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--baseline-checkpoint", type=Path,
                        default=PROJECT_ROOT / "checkpoints/convnext_tiny/warmup/best.pt")
    parser.add_argument("--final-checkpoint", type=Path,
                        default=PROJECT_ROOT / "checkpoints/convnext_tiny/finetune/best.pt")
    parser.add_argument("--galleries", action="store_true", help="Also render validation error examples.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261202)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = select_device(args.device)
    base, base_info = load_checkpoint(args.baseline_checkpoint, device)
    final, final_info = load_checkpoint(args.final_checkpoint, device)
    if base_info["stage"] != "warmup" or final_info["stage"] != "finetune":
        raise ValueError("Compare a completed warmup image baseline with a completed finetune model.")
    if base.config != final.config:
        raise ValueError("The baseline and final model must use the same architecture and rendering size.")
    report = {"created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "device": str(device), "image_baseline": base_info, "final_model": final_info,
        "primary_endpoint": "Mean accuracy across budgets 1,2,3,5; compare paired whole drawings on held-out test",
        "limitations": [f"A epoch {base_info['selected_epoch']} was chosen by validation loss; "
                         f"C epoch {final_info['selected_epoch']} by mean budget accuracy.",
            "A is the saved image-only baseline; A and C use different checkpoint selection metrics.",
            "Bootstrap intervals describe drawing sampling, not training-seed uncertainty.",
            "val_select informed checkpoint selection, so its statistical comparisons are exploratory.",
            "Human ambiguity cannot be quantified from model error or confidence alone.",
            "Test weights and analysis endpoints were fixed before this evaluation; no tuning performed."],
        "splits": {}}
    for split in ("val_select", "test"):
        summary, data, records, bp, fp = evaluate_split(split, base, final, device, args.output, args.batch_size)
        report["splits"][split] = summary
        if split == "val_select":
            # An independent reproduction check against both training histories.
            for name, info in (("image_A_saved", base_info), ("temporal_C_saved", final_info)):
                for budget in BUDGETS:
                    actual = summary["budgets"][str(budget)][name]["accuracy"]
                    expected = info["recorded_validation"]["budget_accuracy"][str(budget)]
                    if abs(actual - expected) > 1e-10:
                        raise AssertionError(f"Validation reproduction failed for {name}, budget {budget}: {actual} != {expected}")
                actual = summary["budgets"]["full"][name]["accuracy"]
                if abs(actual - info["recorded_validation"]["full_accuracy"]) > 1e-10:
                    raise AssertionError("Full-image validation reproduction failed.")
            report["validation_reproduction"] = "Both saved models exactly reproduce all five recorded validation accuracies."
            if args.galleries:
                report["gallery_cases"] = make_galleries(data, records, bp, fp, args.output)
        save_json(args.output / "final_report.json", report)
        print(json.dumps({"event": "split_finished", "split": split,
            "mean_budget_accuracy": summary["mean_budget_accuracy"],
            "full_image_C": summary["budgets"]["full"]["temporal_C_saved"]["accuracy"]}), flush=True)
    print(json.dumps({"event": "finished", "report": str((args.output / "final_report.json").resolve())}), flush=True)


if __name__ == "__main__":
    main()
