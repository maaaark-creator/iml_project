from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from quickdraw.utils import load_categories, load_config, save_json


MANIFEST_FIELDS = [
    "key_id",
    "label_id",
    "word",
    "source_file",
    "line_number",
    "num_strokes",
    "split",
]


def stable_rank(key_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{key_id}".encode()).hexdigest()


def assign_splits(records: list[dict], counts: dict[str, int], seed: int) -> list[dict]:
    if sum(counts.values()) != len(records):
        raise ValueError(
            f"split counts sum to {sum(counts.values())}, but class contains {len(records)} records"
        )
    records = sorted(records, key=lambda row: stable_rank(row["key_id"], seed))
    start = 0
    output: list[dict] = []
    for split, count in counts.items():
        for row in records[start : start + count]:
            output.append({**row, "split": split})
        start += count
    return output


def build_manifest(config: dict, output_path: Path) -> dict:
    data_config = config["data"]
    categories = load_categories(data_config["categories"])
    raw_dir = Path(data_config["raw_dir"])
    counts = data_config["split_counts_per_class"]
    seed = int(config["seed"])
    rows: list[dict] = []
    seen_ids: set[str] = set()

    for label_id, category in enumerate(categories):
        source = raw_dir / f"{category}.ndjson.gz"
        if not source.exists():
            raise FileNotFoundError(
                f"Missing {source}. Run scripts/extract_selected_data.sh first."
            )
        class_rows: list[dict] = []
        with gzip.open(source, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                record = json.loads(line)
                key_id = str(record["key_id"])
                drawing = record["drawing"]
                if record["word"] != category:
                    raise ValueError(f"{source}:{line_number} has word={record['word']!r}")
                if record.get("recognized") is not True:
                    raise ValueError(f"{source}:{line_number} is not a recognized drawing")
                if not drawing:
                    raise ValueError(f"{source}:{line_number} is empty")
                if key_id in seen_ids:
                    raise ValueError(f"duplicate key_id across selected classes: {key_id}")
                for stroke in drawing:
                    if len(stroke) != 2 or len(stroke[0]) != len(stroke[1]):
                        raise ValueError(f"invalid coordinate arrays at {source}:{line_number}")
                seen_ids.add(key_id)
                class_rows.append(
                    {
                        "key_id": key_id,
                        "label_id": label_id,
                        "word": category,
                        "source_file": source.name,
                        "line_number": line_number,
                        "num_strokes": len(drawing),
                    }
                )
        rows.extend(assign_splits(class_rows, counts, seed))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    split_counts = Counter(row["split"] for row in rows)
    summary = {
        "seed": seed,
        "num_categories": len(categories),
        "num_drawings": len(rows),
        "categories": categories,
        "split_counts": dict(split_counts),
        "manifest_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
    }
    save_json(summary, output_path.with_suffix(".summary.json"))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate data and create deterministic splits")
    parser.add_argument("--config", default="configs/baseline.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    output = Path(config["data"]["manifest"])
    summary = build_manifest(config, output)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
