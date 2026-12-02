"""Visible prefix images and separately packaged, fixed-canvas future vectors."""

from itertools import islice

import numpy as np
import torch

from .augment import make_augmented_view
from .dataset import SketchPrefixDataset
from .render import iter_prefix_images


def resample_stroke(stroke, points=16):
    """Sample by arc length without centering, resizing, or looking at the future."""
    if points < 2:
        raise ValueError("At least two points per stroke are required.")
    xy = np.asarray(stroke, dtype=np.float64).T
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
        raise ValueError("A stroke must have matching finite x/y coordinates.")
    distances = np.r_[0.0, np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]
    keep = np.r_[True, np.diff(distances) > 0]
    xy, distances = xy[keep], distances[keep]
    if distances[-1] == 0:
        sampled = np.repeat(xy[:1], points, axis=0)
    else:
        positions = np.linspace(0, distances[-1], points)
        sampled = np.stack([np.interp(positions, distances, xy[:, axis]) for axis in (0, 1)], axis=-1)
    return torch.from_numpy((sampled / 127.5 - 1).astype(np.float32))


def prefix_future_examples(drawing, render_config, *, budgets=(1, 2, 3, 5),
                           weights=(0.7, 0.2, 0.07, 0.03), future_strokes=3,
                           points_per_stroke=16, include_full=False):
    """Targets are returned separately; online inference only takes images/steps."""
    if not drawing or len(budgets) != len(weights) or not budgets:
        raise ValueError("Nonempty drawings and matching prefix budgets/weights are required.")
    if any(k < 1 for k in budgets) or any(w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("Prefix budgets must be positive and weights nonnegative with a positive sum.")
    if future_strokes < 1:
        raise ValueError("future_strokes must be positive.")
    observed = [min(k, len(drawing)) for k in budgets]
    example_weights = list(weights)
    if include_full:
        observed.append(len(drawing))
        example_weights.append(0.0)  # The extra snapshot is an evaluation metric only.
    needed = max(observed)
    frames = [torch.from_numpy(np.array(image, dtype=np.float32)).unsqueeze(0) / 255
              for image in islice(iter_prefix_images(drawing, render_config), needed)]
    targets = torch.zeros(len(observed), future_strokes, points_per_stroke, 2)
    valid = torch.zeros(len(observed), future_strokes, dtype=torch.bool)
    for row, step in enumerate(observed):
        for horizon, stroke in enumerate(drawing[step:step + future_strokes]):
            targets[row, horizon] = resample_stroke(stroke, points_per_stroke)
            valid[row, horizon] = True
    return {"images": torch.stack([frames[step - 1] for step in observed]),
            "observed_steps": torch.tensor(observed, dtype=torch.long),
            "prefix_weights": torch.tensor(example_weights, dtype=torch.float32) / sum(weights),
            "future_points": targets, "future_valid": valid}


class SpatialFutureDataset(SketchPrefixDataset):
    def __init__(self, project_root, split, *, budgets=(1, 2, 3, 5),
                 weights=(0.7, 0.2, 0.07, 0.03), future_strokes=3, points_per_stroke=16,
                 augmentation_weight=0.0, include_full=False, limit_per_class=None, image_size=128):
        if augmentation_weight < 0 or (augmentation_weight and split != "model_train"):
            raise ValueError("Only model_train can receive nonnegative augmentation weight.")
        super().__init__(project_root, split, limit_per_class=limit_per_class, image_size=image_size)
        self.budgets, self.weights = tuple(budgets), tuple(weights)
        self.future_strokes, self.points_per_stroke = future_strokes, points_per_stroke
        self.augmentation_weight, self.include_full = augmentation_weight, include_full
        # Validate the contract before DataLoader starts fetching items.
        self._examples(self.records[0]["drawing"])

    def _examples(self, drawing):
        return prefix_future_examples(drawing, self.render_config, budgets=self.budgets,
            weights=self.weights, future_strokes=self.future_strokes,
            points_per_stroke=self.points_per_stroke, include_full=self.include_full)

    def __getitem__(self, index):
        record = self.records[index]
        item = self._examples(record["drawing"])
        if self.augmentation_weight:
            view = make_augmented_view(record, seed=self.seed, epoch=self.epoch,
                                       drop_fraction=self.drop_fraction, geometric_augmentation=self.geometry)
            augmented = self._examples(view["drawing"])
            augmented["prefix_weights"] *= self.augmentation_weight
            item = {name: torch.cat((item[name], augmented[name])) for name in item}
            item["prefix_weights"] /= 1 + self.augmentation_weight
        item.update(label=record["label_id"], key_id=record["key_id"], split=self.split)
        return item


def collate_spatial_futures(items):
    if not items:
        raise ValueError("Cannot collate an empty batch.")
    tensors = ("images", "observed_steps", "prefix_weights", "future_points", "future_valid")
    batch = {name: torch.stack([item[name] for item in items]) for name in tensors}
    batch.update(labels=torch.tensor([item["label"] for item in items], dtype=torch.long),
                 key_id=[item["key_id"] for item in items], split=[item["split"] for item in items])
    return batch
