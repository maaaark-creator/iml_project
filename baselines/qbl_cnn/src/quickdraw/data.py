from __future__ import annotations

import csv
import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import Dataset

from quickdraw.render import render_drawing


@dataclass(frozen=True)
class SketchRecord:
    key_id: str
    label_id: int
    word: str
    drawing: list

    @property
    def num_strokes(self) -> int:
        return len(self.drawing)


def load_records(manifest_path: str | Path, raw_dir: str | Path, split: str) -> list[SketchRecord]:
    metadata: dict[str, dict] = {}
    with Path(manifest_path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == split:
                metadata[row["key_id"]] = row
    if not metadata:
        raise ValueError(f"split {split!r} is empty or absent from {manifest_path}")

    records: list[SketchRecord] = []
    source_files = sorted({row["source_file"] for row in metadata.values()})
    for source_file in source_files:
        source = Path(raw_dir) / source_file
        with gzip.open(source, "rt", encoding="utf-8") as handle:
            for line in handle:
                item = json.loads(line)
                key_id = str(item["key_id"])
                row = metadata.get(key_id)
                if row is not None:
                    records.append(
                        SketchRecord(
                            key_id=key_id,
                            label_id=int(row["label_id"]),
                            word=row["word"],
                            drawing=item["drawing"],
                        )
                    )
    if len(records) != len(metadata):
        raise RuntimeError(f"loaded {len(records)} records, expected {len(metadata)}")
    return sorted(records, key=lambda record: record.key_id)


class PrefixDataset(Dataset):
    """Render natural cumulative prefixes without looking at later strokes."""

    def __init__(
        self,
        records: list[SketchRecord],
        render_config: dict,
        mode: Literal["random", "final", "budget", "all"] = "random",
        budget: int | None = None,
    ) -> None:
        self.records = records
        self.render_config = {
            "image_size": int(render_config["image_size"]),
            "line_width": int(render_config["line_width"]),
            "margin": int(render_config["margin"]),
            "render_scale": int(render_config["render_scale"]),
        }
        self.mode = mode
        self.budget = budget
        if mode == "budget" and (budget is None or budget < 1):
            raise ValueError("budget mode requires a positive budget")
        self.index: list[tuple[int, int]] | None = None
        if mode == "all":
            self.index = [
                (record_index, prefix)
                for record_index, record in enumerate(records)
                for prefix in range(1, record.num_strokes + 1)
            ]

    def __len__(self) -> int:
        return len(self.index) if self.index is not None else len(self.records)

    def __getitem__(self, index: int) -> dict:
        if self.mode == "all":
            assert self.index is not None
            record_index, prefix = self.index[index]
            record = self.records[record_index]
        else:
            record = self.records[index]
            if self.mode == "random":
                prefix = int(torch.randint(1, record.num_strokes + 1, size=()).item())
            elif self.mode == "final":
                prefix = record.num_strokes
            else:
                assert self.budget is not None
                prefix = min(self.budget, record.num_strokes)

        image = render_drawing(record.drawing, prefix, **self.render_config)
        return {
            "image": torch.from_numpy(image).unsqueeze(0),
            "label": record.label_id,
            "key_id": record.key_id,
            "word": record.word,
            "strokes_seen": prefix,
            "total_strokes": record.num_strokes,
        }

