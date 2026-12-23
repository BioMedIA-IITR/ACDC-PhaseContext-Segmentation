from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from .io import validate_training_root, read_info
from .train import train
from .inference import predict


def main():
    parser = argparse.ArgumentParser(prog="acdc", description="ACDC phase-context segmentation experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="validate labeled training files and write a manifest")
    p.add_argument("--data-root", type=Path, required=True); p.add_argument("--output-dir", type=Path, required=True)
    t = sub.add_parser("train", help="train with a patient-level validation split")
    t.add_argument("--data-root", type=Path, required=True); t.add_argument("--output-dir", type=Path, required=True); t.add_argument("--config", type=Path, required=True)
    q = sub.add_parser("predict", help="write ED/ES predictions for a split")
    q.add_argument("--data-root", type=Path, required=True); q.add_argument("--checkpoint", type=Path, required=True); q.add_argument("--split", choices=["training", "testing"], required=True); q.add_argument("--output-dir", type=Path, required=True); q.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.command == "prepare":
        records = validate_training_root(args.data_root)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = [{k: (str(v) if isinstance(v, Path) else v) for k, v in r.items() if k != "cine"} for r in records]
        (args.output_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"validated {len(records)} labeled phase volumes; wrote {args.output_dir / 'training_manifest.json'}")
    elif args.command == "train":
        config = yaml.safe_load(args.config.read_text()) or {}
        train(args.data_root, args.output_dir, config)
    else:
        predict(args.data_root, args.checkpoint, args.split, args.output_dir, args.device)


if __name__ == "__main__": main()
