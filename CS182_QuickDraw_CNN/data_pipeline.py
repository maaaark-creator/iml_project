import gzip
import hashlib
import json
import random

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, default_collate


def load_data(data_dir, manifest_dir):
    metadata = json.loads((manifest_dir / "label_map.json").read_text(encoding="utf-8"))
    labels = {row["word"]: row["label_id"] for row in metadata["labels"]}
    files = {}
    for word in labels:
        path = data_dir / f"{word}.ndjson.gz"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with gzip.open(path, "rt", encoding="utf-8") as source:
            files[path.name] = digest, [json.loads(line) for line in source]

    splits = {}
    seen = set()
    for split in metadata["split_order"]:
        records = []
        path = manifest_dir / f"{split}.ndjson"
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            filename = row["source_file"].split("/")[-1]
            digest, source = files[filename]
            raw = source[row["source_line"] - row["source_line_base"]]
            key = str(raw["key_id"])
            label = labels[raw["word"]]
            drawing = raw["drawing"]
            if (key in seen or key != str(row["key_id"]) or label != row["label_id"]
                    or digest != row["source_sha256"] or split != row["split"]
                    or not drawing or len(drawing) != row["num_strokes"]):
                raise ValueError(f"Data does not match manifest: {split}/{key}")
            seen.add(key)
            records.append((key, label, drawing))
        splits[split] = records
    return labels, splits


def paint(canvas, stroke):
    xs, ys = stroke
    points = [(round(2 + x * 59 / 255), round(2 + y * 59 / 255))
              for x, y in zip(xs, ys)]
    if len(points) == 1:
        x, y = points[0]
        canvas.ellipse((x - 1, y - 1, x + 1, y + 1), fill=255)
    elif points:
        canvas.line(points, fill=255, width=2)


def tensor(image):
    return torch.from_numpy(np.array(image, dtype=np.float32) / 255).unsqueeze(0)


def render(drawing, count):
    image = Image.new("L", (64, 64))
    canvas = ImageDraw.Draw(image)
    for stroke in drawing[:count]:
        paint(canvas, stroke)
    return tensor(image)


STROKE_FEATURE_DIM = 10


def stroke_geometry(stroke):
    points = np.asarray(stroke, dtype=np.float32).T / 255
    if not len(points):
        return torch.zeros(STROKE_FEATURE_DIM)
    segments = np.diff(points, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    displacement = points[-1] - points[0]
    width, height = np.ptp(points, axis=0)
    nonzero = segments[lengths > 0]
    directions = np.arctan2(nonzero[:, 1], nonzero[:, 0])
    turns = np.diff(directions)
    turns = np.arctan2(np.sin(turns), np.cos(turns))
    mean_turn = float(np.abs(turns).mean() / np.pi) if len(turns) else 0.0
    return torch.tensor([
        np.log1p(lengths.sum()), width, height, np.linalg.norm(displacement),
        *displacement, *points[0], mean_turn, np.log1p(len(points)) / 5,
    ], dtype=torch.float32)


TRAJECTORY_POINTS = 32
TRAJECTORY_CHANNELS = 4


def stroke_trajectory(stroke):
    points = np.asarray(stroke, dtype=np.float32).T / 255
    if not len(points):
        return torch.zeros(TRAJECTORY_CHANNELS, TRAJECTORY_POINTS)

    segments = np.diff(points, axis=0)
    distances = np.concatenate(([0.0], np.cumsum(np.linalg.norm(segments, axis=1))))
    keep = np.concatenate(([True], np.diff(distances) > 0))
    positions = np.linspace(0, distances[-1], TRAJECTORY_POINTS)
    sampled = np.column_stack([
        np.interp(positions, distances[keep], points[keep, axis])
        for axis in range(2)
    ])
    deltas = np.diff(sampled, axis=0, prepend=sampled[:1])
    return torch.from_numpy(np.concatenate((sampled, deltas), axis=1).T.astype(np.float32))


STROKE_FEATURES = {
    "geometry": stroke_geometry,
    "trajectory": stroke_trajectory,
    "multiscale": stroke_geometry,
}


def collate_inputs(samples):
    if isinstance(samples[0], torch.Tensor):
        return (torch.stack(samples),)
    images, strokes = zip(*samples)
    lengths = torch.tensor([len(sequence) for sequence in strokes])
    return torch.stack(images), pad_sequence(strokes, batch_first=True), lengths


def collate_sketches(samples):
    *views, labels = zip(*samples)
    return (*[collate_inputs(view) for view in views], default_collate(labels))


def prefixes(drawing, stroke_features=None):
    image = Image.new("L", (64, 64))
    canvas = ImageDraw.Draw(image)
    features = []
    for stroke in drawing:
        paint(canvas, stroke)
        frame = tensor(image)
        if stroke_features is not None:
            features.append(stroke_features(stroke))
            yield frame, torch.stack(features)
        else:
            yield frame


class SketchDataset(Dataset):
    def __init__(self, records, mode="eval", budget=None, stroke_features=None):
        self.records = records
        self.mode = mode
        self.budget = budget
        self.stroke_features = stroke_features

    def view(self, drawing, count):
        image = render(drawing, count)
        if self.stroke_features is not None:
            return image, torch.stack([self.stroke_features(stroke) for stroke in drawing[:count]])
        return image

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        _, label, drawing = self.records[index]
        total = len(drawing)

        if self.mode == "eval":
            count = total if self.budget is None else min(total, self.budget)
            return self.view(drawing, count), label

        if self.mode == "early" and random.random() < 0.4:
            return self.view(drawing, random.randint(1, min(2, total))), label

        if self.mode == "drop" and total > 1 and random.random() < 0.3:
            drawing = self.drop_strokes(drawing)

        clean = self.view(drawing, random.randint(1, len(drawing)))
        if self.mode in ("pair-clean", "pair-drop"):
            augmented = self.drop_strokes(drawing)
            second = augmented if self.mode == "pair-drop" else drawing
            return clean, self.view(second, random.randint(1, len(second))), label
        return clean, label

    @staticmethod
    def drop_strokes(drawing):
        return [drawing[0]] + [stroke for stroke in drawing[1:] if random.random() >= 0.1]


def subset(records, per_class):
    counts = {}
    selected = []
    for record in records:
        label = record[1]
        if counts.get(label, 0) < per_class:
            selected.append(record)
            counts[label] = counts.get(label, 0) + 1
    return selected
