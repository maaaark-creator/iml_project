"""Delete a fixed fraction of strokes and transform the whole training trajectory."""

from copy import deepcopy
import hashlib
import math
import random


def apply_geometry(drawing, transform):
    """Apply one affine map around the fixed canvas center, without bbox fitting."""
    angle = math.radians(transform["rotation_degrees"])
    cosine, sine = math.cos(angle), math.sin(angle)
    scale = transform["scale"]
    tx, ty = [fraction * 255 for fraction in transform["translation_canvas_fraction"]]
    result = []
    for xs, ys in drawing:
        out_x, out_y = [], []
        for x, y in zip(xs, ys):
            dx, dy = x - 127.5, y - 127.5
            out_x.append(round(127.5 + scale * (cosine * dx - sine * dy) + tx, 6))
            out_y.append(round(127.5 + scale * (sine * dx + cosine * dy) + ty, 6))
        result.append([out_x, out_y])
    return result


def make_augmented_view(record, *, seed=2026, epoch=0, drop_fraction=0.35,
                        geometric_augmentation=True):
    """Return one deterministic view; stored stroke indices are zero-based.

    Call again with the next epoch to obtain a new mask. The first stroke is
    always retained. Delete round_half_up(T * drop_fraction) strokes, capped at
    T-1. Geometry uses a separate seed and the same fixed map for every prefix.
    """
    if record.get("split") != "model_train":
        raise ValueError("Stroke deletion is restricted to model_train.")
    if not 0 <= drop_fraction <= 1:
        raise ValueError("drop_fraction must be in [0, 1].")
    if epoch < 0:
        raise ValueError("epoch must be nonnegative.")
    drawing = record["drawing"]
    if not drawing:
        raise ValueError("Cannot augment an empty drawing.")
    parent_key_id = str(record["key_id"])
    seed_hex = hashlib.sha256(
        f"{seed}:stroke_drop:{epoch}:{parent_key_id}".encode("utf-8")
    ).hexdigest()[:16]
    rng = random.Random(int(seed_hex, 16))
    removable = list(range(1, len(drawing)))
    rng.shuffle(removable)
    delete_count = min(len(drawing) - 1, math.floor(len(drawing) * drop_fraction + 0.5))
    removed = set(removable[:delete_count])
    kept = [i for i in range(len(drawing)) if i not in removed]
    transform = {"rotation_degrees": 0, "translation_canvas_fraction": [0, 0], "scale": 1}
    geometry_seed = hashlib.sha256(
        f"{seed}:geometry:{epoch}:{parent_key_id}".encode("utf-8")
    ).hexdigest()[:16]
    if geometric_augmentation:
        geometry_rng = random.Random(int(geometry_seed, 16))
        transform = {
            "rotation_degrees": round(geometry_rng.uniform(-10, 10), 6),
            "translation_canvas_fraction": [round(geometry_rng.uniform(-0.05, 0.05), 6) for _ in range(2)],
            "scale": round(geometry_rng.uniform(0.9, 1.1), 6),
        }
    retained_drawing = [deepcopy(drawing[i]) for i in kept]
    transformed = apply_geometry(retained_drawing, transform) if geometric_augmentation else retained_drawing
    points = sum(len(stroke[0]) for stroke in transformed)
    outside = sum(not (0 <= x <= 255 and 0 <= y <= 255)
                  for xs, ys in transformed for x, y in zip(xs, ys))
    return {
        "parent_key_id": parent_key_id,
        "view_id": f"{parent_key_id}:stroke_drop:epoch_{epoch:04d}",
        "word": record["word"],
        "label_id": record["label_id"],
        "split": "model_train",
        "epoch": epoch,
        "seed": seed,
        "augmentation_seed_hex": seed_hex,
        "deletion_policy": "fixed_count_per_drawing_round_half_up",
        "drop_fraction": drop_fraction,
        "effective_drop_fraction": delete_count / len(drawing),
        "geometric_augmentation": geometric_augmentation,
        "geometry_seed_hex": geometry_seed,
        "stroke_index_base": 0,
        "kept_stroke_indices": kept,
        "dropped_stroke_indices": sorted(removed),
        "original_num_strokes": len(drawing),
        "num_strokes": len(kept),
        "transform": transform,
        "canvas_clip_policy": "Keep transformed vectors; clip at the fixed render canvas.",
        "coordinate_points": points,
        "out_of_coordinate_range_points": outside,
        "drawing": transformed,
    }
