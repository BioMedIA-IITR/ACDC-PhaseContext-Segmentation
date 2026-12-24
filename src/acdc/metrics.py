from __future__ import annotations

import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from .io import discover_phase_pairs


@torch.no_grad()
def dice_per_class(logits, target, num_classes=4, eps=1e-6):
    pred = logits.argmax(1)
    values = []
    for c in range(1, num_classes):
        p, y = pred == c, target == c
        values.append((2 * (p & y).sum().float() + eps) / (p.sum() + y.sum() + eps))
    return torch.stack(values)


def _dice_numpy(prediction: np.ndarray, target: np.ndarray, class_id: int) -> float:
    pred = prediction == class_id
    truth = target == class_id
    denominator = int(pred.sum()) + int(truth.sum())
    if denominator == 0:
        return 1.0
    return float(2 * np.logical_and(pred, truth).sum() / denominator)


def evaluate_predictions(data_root: Path, predictions_dir: Path, split: str,
                         output_dir: Path, patients: list[str] | None = None) -> dict:
    """Calculate voxel-space Dice against labelsTr or labelsTs for each ED/ES volume."""
    records = discover_phase_pairs(data_root, split, patients=patients, require_labels=True)
    rows = []
    for record in records:
        pred_path = Path(predictions_dir) / split / f"{record['patient']}_{record['phase']}_pred.nii.gz"
        if not pred_path.is_file():
            raise FileNotFoundError(f"Missing prediction {pred_path}; run `acdc predict` first")
        prediction_img = nib.load(str(pred_path))
        target_img = nib.load(str(record["label"]))
        prediction = np.asarray(prediction_img.dataobj)
        target = np.asarray(target_img.dataobj)
        if prediction.shape != target.shape:
            raise ValueError(f"{record['patient']} {record['phase']}: prediction and label shapes differ")
        if not np.allclose(prediction_img.affine, target_img.affine, atol=1e-4):
            raise ValueError(f"{record['patient']} {record['phase']}: prediction and label affines differ")
        row = {"patient": record["patient"], "phase": record["phase"]}
        for class_id, class_name in ((1, "rv"), (2, "myo"), (3, "lv")):
            row[f"dice_{class_name}"] = _dice_numpy(prediction, target, class_id)
        row["mean_foreground_dice"] = float(np.mean([row["dice_rv"], row["dice_myo"], row["dice_lv"]]))
        rows.append(row)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{split}_per_volume_dice.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"split": split, "num_volumes": len(rows),
               "mean_dice_rv": float(np.mean([r["dice_rv"] for r in rows])),
               "mean_dice_myo": float(np.mean([r["dice_myo"] for r in rows])),
               "mean_dice_lv": float(np.mean([r["dice_lv"] for r in rows])),
               "mean_foreground_dice": float(np.mean([r["mean_foreground_dice"] for r in rows])),
               "std_foreground_dice": float(np.std([r["mean_foreground_dice"] for r in rows]))}
    summary_path = output_dir / f"{split}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    summary["per_volume_csv"] = str(csv_path)
    summary["summary_json"] = str(summary_path)
    return summary
