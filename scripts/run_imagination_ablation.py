"""Run the three matched experiments sequentially, saving their logs and validation summary."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_imagination import configuration_signature, validate_training_config
from src.train.checkpoints import data_fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/spatial_imagination.json")
    parser.add_argument("--init-checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints/convnext_tiny/warmup/best.pt")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "checkpoints/spatial_imagination_v2")
    parser.add_argument("--variants", nargs="+", choices=("baseline", "auxiliary", "imagination"),
                        default=["baseline", "auxiliary", "imagination"])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--accumulation-steps", type=int)
    parser.add_argument("--limit-per-class", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--device")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--resume-existing", action="store_true")
    args = parser.parse_args()
    if len(set(args.variants)) != len(args.variants):
        parser.error("Do not repeat experiment variants.")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    for name in ("epochs", "batch_size", "accumulation_steps"):
        if getattr(args, name) is not None:
            config[name] = getattr(args, name)
    if args.no_augmentation:
        config["augmentation_weight"] = 0.0
    validate_training_config(config)
    fingerprint = data_fingerprint(PROJECT_ROOT)
    args.output_root.mkdir(parents=True, exist_ok=True)
    for variant in args.variants:
        folder = args.output_root / variant
        if not args.resume_existing and any((folder / name).exists() for name in ("best.pt", "last.pt")):
            raise FileExistsError(f"Existing experiment at {folder}; use another root or --resume-existing.")
        if args.resume_existing and (folder / "summary.json").exists():
            saved = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            expected = configuration_signature(config, variant, args.limit_per_class, args.max_steps)
            if saved["configuration_signature"] != expected or saved["data_fingerprint"] != fingerprint:
                raise ValueError(f"Completed experiment settings differ at {folder}; use another output root.")
    results = {}
    for variant in args.variants:
        folder = args.output_root / variant
        summary_path = folder / "summary.json"
        if not (args.resume_existing and summary_path.exists()):
            command = [sys.executable, "-u", str(PROJECT_ROOT / "scripts/train_imagination.py"), variant,
                       "--config", str(args.config.resolve()), "--output-dir", str(folder.resolve())]
            if args.resume_existing and (folder / "last.pt").exists():
                command += ["--resume", str((folder / "last.pt").resolve())]
            else:
                command += ["--init-checkpoint", str(args.init_checkpoint.resolve())]
            for flag in ("epochs", "batch_size", "accumulation_steps", "limit_per_class", "max_steps", "device"):
                if getattr(args, flag) is not None:
                    command += ["--" + flag.replace("_", "-"), str(getattr(args, flag))]
            if args.no_augmentation:
                command.append("--no-augmentation")
            with (args.output_root / f"{variant}.log").open("a", encoding="utf-8") as log:
                process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
                try:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                    if process.wait():
                        raise RuntimeError(f"Training failed for {variant}; see {log.name}.")
                except BaseException:
                    if process.poll() is None:
                        if os.name == "nt":
                            # The Windows venv launcher can own a Python child.
                            # Stop only this newly launched training process tree.
                            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                        else:
                            process.terminate()
                    process.wait()
                    raise
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        history = json.loads((folder / "history.json").read_text(encoding="utf-8"))
        selected = next(row for row in history if row["epoch"] == summary["best_epoch"])
        results[variant] = {"debug_run": summary["debug_run"], "best_epoch": summary["best_epoch"],
            "completed_epochs": summary["completed_epochs"], "init_checkpoint_sha256": summary["init_checkpoint_sha256"],
            "validation": selected["validation"], "checkpoint": str((folder / "best.pt").resolve())}
        path = args.output_root / "ablation_summary.json"
        path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if len({row["init_checkpoint_sha256"] for row in results.values()}) != 1:
        raise ValueError("The ablations did not start from the same A checkpoint.")
    print(json.dumps({"event": "ablation_completed", "summary": str(path.resolve()),
        "first_accuracy": {variant: row["validation"]["first_accuracy"] for variant, row in results.items()}}), flush=True)


if __name__ == "__main__":
    main()
