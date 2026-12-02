"""Build parent-level splits and one training-only stroke-drop view per epoch."""

import argparse
from collections import Counter
from contextlib import contextmanager
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import random
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.augment import make_augmented_view
from src.data.render import RenderConfig, iter_prefix_images

SPLIT_COUNTS = {
    "model_train": 1200,
    "confidence_train": 200,
    "val_cal": 100,
    "val_select": 200,
    "test": 300,
}
CATEGORY_ZH = dict(zip(
    ["airplane", "banana", "bicycle", "butterfly", "cactus", "fish", "flower",
     "guitar", "house", "ice cream", "key", "scissors", "toothbrush", "umbrella", "wristwatch"],
    ["飞机", "香蕉", "自行车", "蝴蝶", "仙人掌", "鱼", "花", "吉他", "房子",
     "冰淇淋", "钥匙", "剪刀", "牙刷", "雨伞", "手表"],
))


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def json_line(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


@contextmanager
def deterministic_gzip_writer(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="\n") as text:
                yield text


def validate_drawing(drawing):
    if not isinstance(drawing, list) or not drawing:
        raise ValueError("Empty or malformed drawing.")
    for stroke in drawing:
        if len(stroke) != 2 or not stroke[0] or len(stroke[0]) != len(stroke[1]):
            raise ValueError("Malformed stroke coordinate arrays.")
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 255
               for axis in stroke for v in axis):
            raise ValueError("Coordinates must stay in the published [0,255] system.")


def load_and_split(project_root, seed):
    selected_path = project_root / "selected_categories.txt"
    categories = selected_path.read_text(encoding="utf-8-sig").splitlines()
    categories = [name.strip() for name in categories if name.strip()]
    audit = json.loads((project_root / "docs/dataset_selection_audit.json").read_text(encoding="utf-8-sig"))
    if categories != [entry["category"] for entry in audit["classes"]]:
        raise ValueError("Category order differs from the audited label mapping.")
    if sha256_file(selected_path) != audit["selected_categories_sha256"]:
        raise ValueError("The fixed category mapping has changed.")
    expected_files = {name + ".ndjson.gz" for name in categories}
    if {p.name for p in (project_root / "data_all").glob("*.ndjson.gz")} != expected_files:
        raise ValueError("data_all must contain exactly the 15 required categories.")
    split_records = {name: [] for name in SPLIT_COUNTS}
    all_ids = set()
    source_hashes = {}
    for label_id, category in enumerate(categories):
        source = project_root / "data_all" / (category + ".ndjson.gz")
        fingerprint = sha256_file(source)
        if fingerprint != audit["classes"][label_id]["sha256"]:
            raise ValueError(f"Source checksum mismatch: {source.name}")
        source_hashes[source.name] = fingerprint
        records = []
        with gzip.open(source, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                raw = json.loads(line)
                key_id = str(raw["key_id"])
                if key_id in all_ids or raw["word"] != category or raw["recognized"] is not True:
                    raise ValueError(f"Identity, label, or recognition issue: {key_id}")
                validate_drawing(raw["drawing"])
                all_ids.add(key_id)
                records.append({
                    "key_id": key_id,
                    "label_id": label_id,
                    "word": category,
                    "source_file": source.relative_to(project_root).as_posix(),
                    "source_line": line_number,
                    "source_line_base": 1,
                    "source_sha256": fingerprint,
                    "num_strokes": len(raw["drawing"]),
                    "drawing": raw["drawing"],
                })
        if len(records) != sum(SPLIT_COUNTS.values()):
            raise ValueError(f"Expected all 2,000 drawings of {category}.")
        records.sort(key=lambda record: hashlib.sha256(
            f"{seed}:{record['key_id']}".encode("utf-8")).hexdigest())
        offset = 0
        for split, count in SPLIT_COUNTS.items():
            for record in records[offset:offset + count]:
                record["split"] = split
                split_records[split].append(record)
            offset += count
    return categories, split_records, source_hashes


def save_manifests(project_root, categories, splits, seed):
    manifest_root = project_root / "manifests"
    manifest_root.mkdir(parents=True, exist_ok=True)
    for split, records in splits.items():
        with (manifest_root / (split + ".ndjson")).open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json_line({key: value for key, value in record.items() if key != "drawing"}))
    write_json(manifest_root / "label_map.json", {
        "split_seed": seed,
        "split_rule": "Per class: sort SHA256(str(seed) + ':' + key_id), then slice in listed split order.",
        "split_order": list(SPLIT_COUNTS),
        "per_class_split_counts": SPLIT_COUNTS,
        "labels": [{"label_id": i, "word": word, "name_zh": CATEGORY_ZH[word]}
                   for i, word in enumerate(categories)],
    })


def font(size):
    for path in [Path("C:/Windows/Fonts/msyh.ttc"), Path("C:/Windows/Fonts/simhei.ttf")]:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def save_case_assets(project_root, output_root, case, config):
    # Only this example is materialized as PNGs; all other sequences render lazily.
    original = case["original"]
    augmented = case["augmented"]
    images = {}
    paths = {}
    for name, drawing in [("original", original["drawing"]), ("augmented", augmented["drawing"])]:
        destination = output_root / "example" / name
        destination.mkdir(parents=True, exist_ok=True)
        images[name] = list(iter_prefix_images(drawing, config))
        paths[name] = []
        for t, image in enumerate(images[name], 1):
            target = destination / f"t_{t:03d}.png"
            image.save(target)
            paths[name].append(target.relative_to(project_root).as_posix())
        # Remove obsolete generated frames when a stronger mask shortens a view.
        for stale in destination.glob("t_*.png"):
            if stale.stem[2:].isdigit() and int(stale.stem[2:]) > len(images[name]):
                stale.unlink()
    case["prefix_pngs"] = paths
    case["display_stroke_index_base"] = 1
    case["original"]["name_zh"] = CATEGORY_ZH[original["word"]]
    write_json(output_root / "case.json", case)
    template = (project_root / "src/visualization/dataset_case.html").read_text(encoding="utf-8")
    embedded = json.dumps(case, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    (output_root / "dataset-case.html").write_text(template.replace("__CASE_JSON__", embedded), encoding="utf-8")

    columns, cell_width, cell_height = 6, 162, 192
    section_rows = {name: math.ceil(len(frames) / columns) for name, frames in images.items()}
    height = 220 + 70 * 2 + cell_height * sum(section_rows.values()) + 58
    sheet = Image.new("RGB", (1040, height), "#f8fafc")
    painter = ImageDraw.Draw(sheet)
    painter.text((34, 22), f"{CATEGORY_ZH[original['word']]} / {original['word']} · 按笔画排列的数据", font=font(30), fill="#0f172a")
    fraction = augmented["drop_fraction"]
    painter.text((34, 74), f"训练样本 {original['key_id']}  |  每图约删除 {fraction:.0%} 整笔，第一笔保留", font=font(19), fill="#334155")
    dropped = "、".join(str(i + 1) for i in augmented["dropped_stroke_indices"])
    painter.text((34, 111), f"本轮删除原笔：{dropped}。以下每格都是截至当前步的累计图，按行从左到右。", font=font(19), fill="#334155")
    transform = augmented["transform"]
    tx, ty = transform["translation_canvas_fraction"]
    painter.text((34, 146), f"旋转 {transform['rotation_degrees']:+.2f}°  |  平移 ({tx:+.1%}, {ty:+.1%})  |  缩放 {transform['scale']:.3f} 倍", font=font(18), fill="#334155")
    y = 204
    for name, title in [("original", "原始轨迹"), ("augmented", "增广轨迹（重新从 1 编号）")]:
        painter.text((34, y), f"{title}  ·  共 {len(images[name])} 步", font=font(25), fill="#0f172a")
        y += 56
        for index, image in enumerate(images[name]):
            col, row = index % columns, index // columns
            x = 34 + col * cell_width
            top = y + row * cell_height
            display = ImageOps.invert(image).resize((136, 136), Image.Resampling.NEAREST).convert("RGB")
            sheet.paste(display, (x, top))
            painter.text((x, top + 142), f"t{'′' if name == 'augmented' else ''} = {index + 1}", font=font(19), fill="#0f172a")
            source_index = index if name == "original" else augmented["kept_stroke_indices"][index]
            painter.text((x, top + 169), f"新加入原笔 {source_index + 1}", font=font(16), fill="#475569")
        y += section_rows[name] * cell_height + 14
    painter.text((34, height - 42), "时间步 = 到达的笔画数；单格内保留此前所有笔画。展示已反色，训练输入为黑底白墨迹。", font=font(18), fill="#334155")
    figure = project_root / "figures/dataset_augmentation_case.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(figure)


def prepare(project_root, *, seed=2026, epoch=0, drop_fraction=0.35,
            demo_seed=20261201, demo_key_id=None, geometric_augmentation=True):
    categories, splits, source_hashes = load_and_split(project_root, seed)
    if demo_key_id is not None and not any(
        record["key_id"] == demo_key_id for record in splits["model_train"]
    ):
        raise ValueError("The requested comparison case must belong to model_train.")
    split_ids = {name: {record["key_id"] for record in records} for name, records in splits.items()}
    names = list(splits)
    for index, name in enumerate(names):
        for other in names[index + 1:]:
            assert split_ids[name].isdisjoint(split_ids[other]), "Parent-ID leakage between splits."
    save_manifests(project_root, categories, splits, seed)
    config = RenderConfig()
    write_json(project_root / "configs/dataset.json", {
        "seed": seed, "categories_file": "selected_categories.txt",
        "per_class_splits": SPLIT_COUNTS,
        "augmentation": {"type": "stroke_deletion_and_geometry", "drop_fraction": drop_fraction,
                         "deletion_count_rule": "min(T-1, floor(T * drop_fraction + 0.5))",
                         "first_stroke_kept": True, "only_split": "model_train",
                         "views_per_parent_per_epoch": 1, "also_use_clean_trajectory": True,
                         "no_drop_view_allowed": True,
                         "geometric_transform": {"enabled": geometric_augmentation,
                             "rotation_degrees": [-10, 10], "translation_canvas_fraction": [-0.05, 0.05],
                             "scale": [0.9, 1.1], "center": [127.5, 127.5],
                             "same_transform_for_all_prefixes": True}},
        "render": config.to_dict(),
    })
    augmented_path = project_root / "data_augmented/model_train" / f"epoch_{epoch:04d}.ndjson.gz"
    changed, deleted, augmented_frames = 0, 0, 0
    geometry_points, outside_points = 0, 0
    deletion_histogram = Counter()
    candidate = None
    sampler = random.Random(demo_seed)
    with deterministic_gzip_writer(augmented_path) as handle:
        for record in splits["model_train"]:
            view = make_augmented_view(record, seed=seed, epoch=epoch, drop_fraction=drop_fraction,
                                       geometric_augmentation=geometric_augmentation)
            kept = view["kept_stroke_indices"]
            assert kept and kept[0] == 0 and kept == sorted(set(kept))
            assert len(view["drawing"]) == len(kept)
            assert all(len(stroke[0]) == len(record["drawing"][i][0]) == len(stroke[1])
                       for stroke, i in zip(view["drawing"], kept))
            assert view["parent_key_id"] in split_ids["model_train"]
            handle.write(json_line(view))
            augmented_frames += view["num_strokes"]
            deleted += len(view["dropped_stroke_indices"])
            deletion_histogram[len(view["dropped_stroke_indices"])] += 1
            geometry_points += view["coordinate_points"]
            outside_points += view["out_of_coordinate_range_points"]
            if view["dropped_stroke_indices"]:
                changed += 1
                # Uniform reservoir sample among views that actually deleted a stroke.
                if demo_key_id is None and sampler.randrange(changed) == 0:
                    candidate = {"original": record, "augmented": view}
            if demo_key_id == record["key_id"]:
                candidate = {"original": record, "augmented": view}
    output_root = project_root / "results/data_augmentation" / f"epoch_{epoch:04d}"
    if candidate is not None:
        candidate["selection"] = {
            "seed": demo_seed if demo_key_id is None else None,
            "rule": (
                "Uniform reservoir sample among model_train views with at least one deleted stroke; no mask resampling."
                if demo_key_id is None else
                "Fixed parent from the previous example to compare augmentation strength; no mask resampling."
            ),
        }
        candidate["render_config"] = config.to_dict()
        save_case_assets(project_root, output_root, candidate, config)
    for filename, checksum in source_hashes.items():
        assert sha256_file(project_root / "data_all" / filename) == checksum
    train = splits["model_train"]
    eligible_strokes = sum(record["num_strokes"] - 1 for record in train)
    report = {
        "source_category_count": len(categories),
        "source_drawings": sum(len(records) for records in splits.values()),
        "source_prefix_frames": sum(record["num_strokes"] for records in splits.values() for record in records),
        "source_files_unchanged": True,
        "split_seed": seed,
        "split_counts": {name: len(records) for name, records in splits.items()},
        "per_class_counts": {name: dict(Counter(record["word"] for record in records)) for name, records in splits.items()},
        "parent_id_sets_disjoint": True,
        "epoch": epoch,
        "drop_fraction": drop_fraction,
        "deletion_policy": "fixed_count_per_drawing_round_half_up",
        "eligible_nonfirst_strokes": eligible_strokes,
        "deleted_strokes": deleted,
        "observed_eligible_stroke_drop_rate": deleted / eligible_strokes,
        "observed_total_stroke_drop_fraction": deleted / sum(record["num_strokes"] for record in train),
        "views_with_multiple_deletions": sum(count for amount, count in deletion_histogram.items() if amount >= 2),
        "geometric_augmentation": geometric_augmentation,
        "transformed_coordinate_points": geometry_points,
        "out_of_coordinate_range_points": outside_points,
        "out_of_coordinate_range_fraction": outside_points / geometry_points,
        "training_views": len(train),
        "views_with_deletion": changed,
        "views_without_deletion": len(train) - changed,
        "training_original_prefix_frames": sum(record["num_strokes"] for record in train),
        "training_augmented_prefix_frames": augmented_frames,
        "training_clean_plus_augmented_prefix_frames": sum(record["num_strokes"] for record in train) + augmented_frames,
        "original_independent_drawing_count": 30000,
        "augmented_file": augmented_path.relative_to(project_root).as_posix(),
        "augmented_file_sha256": sha256_file(augmented_path),
        "nontraining_splits_augmented": False,
        "demo_case": None if candidate is None else {
            "key_id": candidate["original"]["key_id"], "word": candidate["original"]["word"],
            "original_strokes": candidate["original"]["num_strokes"],
            "augmented_strokes": candidate["augmented"]["num_strokes"],
            "deleted_strokes_one_based": [i + 1 for i in candidate["augmented"]["dropped_stroke_indices"]],
            "transform": candidate["augmented"]["transform"],
        },
    }
    write_json(output_root / "report.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "per_class_counts"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epoch", type=int, default=0)
    parser.add_argument("--drop-fraction", type=float, default=0.35)
    parser.add_argument("--no-geometry", action="store_true", help="Disable geometric transforms for an ablation.")
    parser.add_argument("--demo-seed", type=int, default=20261201)
    parser.add_argument("--demo-key-id", help="Keep the same training parent when comparing masks.")
    args = parser.parse_args()
    if args.epoch < 0 or not 0 <= args.drop_fraction <= 1:
        parser.error("epoch >= 0 and 0 <= drop-fraction <= 1 are required")
    prepare(PROJECT_ROOT, seed=args.seed, epoch=args.epoch,
            drop_fraction=args.drop_fraction, demo_seed=args.demo_seed,
            demo_key_id=args.demo_key_id, geometric_augmentation=not args.no_geometry)
