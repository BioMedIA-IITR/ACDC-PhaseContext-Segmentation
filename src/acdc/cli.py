from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from .io import validate_dataset_root
from .train import train
from .inference import predict
from .metrics import evaluate_predictions


def main():
    parser = argparse.ArgumentParser(prog="acdc", description="ACDC phase-context segmentation experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="validate labeled training files and write a manifest")
    p.add_argument("--data-root", type=Path, required=True); p.add_argument("--output-dir", type=Path, required=True)
    t = sub.add_parser("train", help="train with a patient-level validation split")
    t.add_argument("--data-root", type=Path, required=True); t.add_argument("--output-dir", type=Path, required=True); t.add_argument("--config", type=Path, required=True)
    q = sub.add_parser("predict", help="write ED/ES predictions for a split")
    q.add_argument("--data-root", type=Path, required=True); q.add_argument("--checkpoint", type=Path, required=True); q.add_argument("--split", choices=["training", "testing"], required=True); q.add_argument("--output-dir", type=Path, required=True); q.add_argument("--device", default="auto")
    e = sub.add_parser("evaluate", help="calculate per-volume Dice against a labeled split")
    e.add_argument("--data-root", type=Path, required=True); e.add_argument("--predictions-dir", type=Path, required=True); e.add_argument("--split", choices=["training", "testing"], required=True); e.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        training_records, testing_records = validate_dataset_root(args.data_root)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = [{"split": split, **{k: (str(v) if isinstance(v, Path) else v) for k, v in r.items()}}
                    for split, records in (("training", training_records), ("testing", testing_records)) for r in records]
        (args.output_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"validated {len(training_records)} training and {len(testing_records)} testing ED/ES volumes; wrote {args.output_dir / 'dataset_manifest.json'}")
    elif args.command == "train":
        config = yaml.safe_load(args.config.read_text()) or {}
        train(args.data_root, args.output_dir, config)
    elif args.command == "predict":
        predict(args.data_root, args.checkpoint, args.split, args.output_dir, args.device)
    else:
        summary = evaluate_predictions(args.data_root, args.predictions_dir, args.split, args.output_dir)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
