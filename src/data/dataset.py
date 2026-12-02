"""Load complete parent drawings, then render their full causal prefix sequences."""

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import make_augmented_view
from .render import RenderConfig, iter_prefix_images


class SketchPrefixDataset(Dataset):
    def __init__(self, project_root, split, *, augment=False, limit_per_class=None, image_size=None):
        self.project_root = Path(project_root).resolve()
        self.split = split
        self.augment = augment
        self.epoch = 0
        if augment and split != "model_train":
            raise ValueError("Only model_train can be augmented.")
        if limit_per_class is not None and limit_per_class < 1:
            raise ValueError("limit_per_class must be positive.")
        config = json.loads((self.project_root / "configs/dataset.json").read_text(encoding="utf-8"))
        self.seed = config["seed"]
        self.drop_fraction = config["augmentation"]["drop_fraction"]
        self.geometry = config["augmentation"]["geometric_transform"]["enabled"]
        self.render_config = RenderConfig(**{name: config["render"][name]
                                            for name in ("size", "margin", "line_width", "supersample")})
        if image_size is not None:
            ratio = image_size / self.render_config.size
            self.render_config = RenderConfig(size=image_size,margin=self.render_config.margin*ratio,
                                               line_width=self.render_config.line_width*ratio,
                                               supersample=self.render_config.supersample)
        names = (self.project_root / "selected_categories.txt").read_text(encoding="utf-8-sig").splitlines()
        self.records = []
        per_class = Counter()
        manifest = self.project_root / "manifests" / f"{split}.ndjson"
        for line in manifest.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["split"] != split or names[record["label_id"]] != record["word"]:
                raise ValueError("Manifest split or label mapping is inconsistent.")
            if limit_per_class is None or per_class[record["label_id"]] < limit_per_class:
                self.records.append(record)
                per_class[record["label_id"]] += 1
        if not self.records:
            raise ValueError(f"No drawings found in {split}.")
        # Load each required source once. The manifest keeps ownership and row identity.
        sources = {}
        for record in self.records:
            relative = record["source_file"]
            if relative in sources:
                continue
            source = (self.project_root / relative).resolve()
            if not source.is_relative_to(self.project_root / "data_all"):
                raise ValueError("Source must stay inside data_all.")
            if hashlib.sha256(source.read_bytes()).hexdigest() != record["source_sha256"]:
                raise ValueError(f"Source checksum changed: {source.name}")
            with gzip.open(source, "rt", encoding="utf-8") as handle:
                sources[relative] = [json.loads(line) for line in handle]
        for record in self.records:
            raw = sources[record["source_file"]][record["source_line"] - 1]
            if (str(raw["key_id"]) != record["key_id"] or raw["word"] != record["word"]
                    or len(raw["drawing"]) != record["num_strokes"]):
                raise ValueError("Manifest does not match its source drawing.")
            record["drawing"] = raw["drawing"]

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.records)

    def _render(self, drawing):
        return torch.stack([torch.from_numpy(np.array(image, dtype=np.float32)).unsqueeze(0) / 255
                            for image in iter_prefix_images(drawing, self.render_config)])

    def __getitem__(self, index):
        record = self.records[index]
        item = {"frames": self._render(record["drawing"]), "label": record["label_id"],
                "key_id": record["key_id"], "split": self.split}
        if self.augment:
            view = make_augmented_view(record, seed=self.seed, epoch=self.epoch,
                                       drop_fraction=self.drop_fraction, geometric_augmentation=self.geometry)
            item["augmented_frames"] = self._render(view["drawing"])
            # Clipping may remove all visible ink in a rare prefix. Keep arrival
            # steps in temporal attention, but exclude those targets from aug CE.
            item["augmented_loss_mask"] = item["augmented_frames"].flatten(1).ne(0).any(1)
        return item


def _pad_sequences(sequences):
    maximum = max(sequence.shape[0] for sequence in sequences)
    frames = sequences[0].new_zeros(len(sequences), maximum, *sequences[0].shape[1:])
    valid = torch.zeros(len(sequences), maximum, dtype=torch.bool)
    for index, sequence in enumerate(sequences):
        frames[index, :sequence.shape[0]] = sequence
        valid[index, :sequence.shape[0]] = True
    return frames, valid


def collate_drawings(items):
    frames, valid = _pad_sequences([item["frames"] for item in items])
    batch = {"frames": frames, "valid_steps": valid,
             "labels": torch.tensor([item["label"] for item in items], dtype=torch.long),
             "key_id": [item["key_id"] for item in items], "split": [item["split"] for item in items]}
    if "augmented_frames" in items[0]:
        augmented, augmented_valid = _pad_sequences([item["augmented_frames"] for item in items])
        loss_mask = torch.zeros_like(augmented_valid)
        for index, item in enumerate(items):
            loss_mask[index, :len(item["augmented_loss_mask"])] = item["augmented_loss_mask"]
        batch.update(augmented_frames=augmented, augmented_valid_steps=augmented_valid,
                     augmented_loss_mask=loss_mask)
    return batch
