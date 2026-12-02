"""Verify the exact 30,000-drawing subset and all five frozen parent-ID splits."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_dataset import load_and_split
from src.train.checkpoints import atomic_json_save, file_sha256


def verify_dataset(project_root):
    project_root = Path(project_root).resolve()
    config = json.loads((project_root / "configs/dataset.json").read_text(encoding="utf-8"))
    # This checks the category order, all 15 compressed source SHA-256 values,
    # recognized flags, coordinates, 2,000/class, and global ID uniqueness.
    categories, expected_splits, source_hashes = load_and_split(project_root, config["seed"])
    reference = json.loads((project_root / "experiments/reference_abc_20261202/artifacts.json").read_text(encoding="utf-8"))
    for relative, expected_hash in reference["data_fingerprint"].items():
        if file_sha256(project_root / relative) != expected_hash:
            raise ValueError(f"Frozen data/config fingerprint differs: {relative}")
    mapping = json.loads((project_root / "manifests/label_map.json").read_text(encoding="utf-8"))
    expected_counts = {split: len(rows) // len(categories) for split, rows in expected_splits.items()}
    if (mapping["split_seed"] != config["seed"]
            or mapping["split_order"] != list(expected_splits)
            or mapping["per_class_split_counts"] != expected_counts
            or config["per_class_splits"] != expected_counts
            or [row["word"] for row in mapping["labels"]] != categories
            or [row["label_id"] for row in mapping["labels"]] != list(range(len(categories)))):
        raise ValueError("Dataset config and label_map differ from the frozen split definition.")
    all_ids = set()
    report = {"seed": config["seed"], "classes": len(categories), "splits": {},
              "source_sha256": source_hashes}
    for split, expected_records in expected_splits.items():
        manifest = project_root / "manifests" / f"{split}.ndjson"
        actual = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
        expected = [{k: v for k, v in row.items() if k != "drawing"} for row in expected_records]
        if actual != expected:
            raise ValueError(f"Manifest does not match the original source lines and SHA256 split: {split}")
        ids = {row["key_id"] for row in actual}
        if len(ids) != len(actual) or all_ids.intersection(ids):
            raise ValueError(f"Duplicate parent IDs or leakage in {split}")
        all_ids.update(ids)
        report["splits"][split] = {"drawings": len(actual),
                                  "per_class": dict(Counter(row["word"] for row in actual)),
                                  "manifest_sha256": file_sha256(manifest)}
    report.update(drawings=len(all_ids), five_splits_pairwise_disjoint=True, verified=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output", type=Path, help="Optionally write the complete verification report.")
    args = parser.parse_args()
    report = verify_dataset(args.project_root)
    if args.output:
        atomic_json_save(report, args.output)
    print(json.dumps({"verified": True, "classes": report["classes"], "drawings": report["drawings"],
                      "split_drawings": {k: v["drawings"] for k, v in report["splits"].items()},
                      "five_splits_pairwise_disjoint": True}, indent=2))


if __name__ == "__main__":
    main()
