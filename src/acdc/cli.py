from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from .io import validate_dataset_root
from .data import load_fold_split, make_cv_splits
from .train import train
from .inference import predict, predict_best_fold
from .metrics import evaluate_predictions


def main():
    parser = argparse.ArgumentParser(prog="acdc", description="ACDC phase-context segmentation experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="validate labeled training files and write a manifest")
    p.add_argument("--data-root", type=Path, required=True); p.add_argument("--output-dir", type=Path, required=True)
    t = sub.add_parser("train", help="train with pathology-stratified patient-level validation")
    t.add_argument("--data-root", type=Path, required=True); t.add_argument("--output-dir", type=Path, required=True); t.add_argument("--config", type=Path, required=True)
    t.add_argument("--split-json", type=Path, help="patient-grouped fold JSON created by make-cv-splits")
    t.add_argument("--fold", type=int, help="1-based fold number; required with --split-json")
    q = sub.add_parser("predict", help="write ED/ES predictions for a split")
    q.add_argument("--data-root", type=Path, required=True); q.add_argument("--checkpoint", type=Path, required=True); q.add_argument("--split", choices=["training", "testing"], required=True); q.add_argument("--output-dir", type=Path, required=True); q.add_argument("--device", default="auto"); q.add_argument("--partition", choices=["all", "train", "validation"], default="all", help="patient subset from the checkpoint; only applies to split=training")
    b = sub.add_parser("predict-best-fold", help="select the highest-validation-Dice fold and predict imagesTs")
    b.add_argument("--data-root", type=Path, required=True); b.add_argument("--cv-dir", type=Path, required=True); b.add_argument("--output-dir", type=Path, required=True); b.add_argument("--device", default="auto")
    e = sub.add_parser("evaluate", help="calculate per-volume Dice against a labeled split")
    e.add_argument("--data-root", type=Path, required=True); e.add_argument("--predictions-dir", type=Path, required=True); e.add_argument("--split", choices=["training", "testing"], required=True); e.add_argument("--output-dir", type=Path, required=True); e.add_argument("--split-json", type=Path, help="optional patient-grouped CV JSON"); e.add_argument("--fold", type=int, help="1-based fold; required with --split-json and split=training")
    s = sub.add_parser("make-cv-splits", help="create pathology-stratified patient-grouped cross-validation JSON")
    s.add_argument("--data-root", type=Path, required=True); s.add_argument("--output-file", type=Path, required=True); s.add_argument("--folds", type=int, default=5); s.add_argument("--seed", type=int, default=42)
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
        train(args.data_root, args.output_dir, config, args.split_json, args.fold)
    elif args.command == "predict":
        predict(args.data_root, args.checkpoint, args.split, args.output_dir, args.device, args.partition)
    elif args.command == "predict-best-fold":
        result = predict_best_fold(args.data_root, args.cv_dir, args.output_dir, args.device)
        print(json.dumps(result, indent=2))
    elif args.command == "evaluate":
        patients = None
        if args.split_json is not None:
            if args.split != "training" or args.fold is None:
                raise ValueError("--split-json and --fold on evaluate require --split training")
            _, patients = load_fold_split(args.data_root, args.split_json, args.fold)
        elif args.fold is not None:
            raise ValueError("--fold requires --split-json")
        summary = evaluate_predictions(args.data_root, args.predictions_dir, args.split, args.output_dir, patients)
        print(json.dumps(summary, indent=2))
    else:
        payload = make_cv_splits(args.data_root, args.folds, args.seed)
        args.output_file.parent.mkdir(parents=True, exist_ok=True)
        args.output_file.write_text(json.dumps(payload, indent=2))
        print(f"wrote {payload['n_folds']} pathology-stratified patient-grouped folds to {args.output_file}")


if __name__ == "__main__": main()
