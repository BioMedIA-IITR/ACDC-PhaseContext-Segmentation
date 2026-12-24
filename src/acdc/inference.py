from __future__ import annotations

from pathlib import Path
import math

import nibabel as nib
import numpy as np
import torch

from .io import discover_phase_pairs, load_volume_cached, robust_normalize
from .model import PCPFNet


def _slice_stack(volume: np.ndarray, z: int) -> np.ndarray:
    depth = volume.shape[2]
    return np.stack([volume[:, :, min(max(z + dz, 0), depth - 1)] for dz in (-1, 0, 1)])


def predict(data_root: Path, checkpoint: Path, split: str, output_dir: Path,
            device_name="auto", partition: str = "all"):
    if split not in {"training", "testing"}:
        raise ValueError("split must be training or testing")
    if partition not in {"all", "train", "validation"}:
        raise ValueError("partition must be all, train, or validation")
    if split == "testing" and partition != "all":
        raise ValueError("train/validation partition selection only applies to split=training")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available()
                          else ("cpu" if device_name == "auto" else device_name))
    model = PCPFNet(num_classes=int(cfg.get("num_classes", 4)),
                    base_channels=int(cfg.get("base_channels", 32)))
    model.load_state_dict(state["model"])
    model.to(device).eval()
    out_root = output_dir / split
    out_root.mkdir(parents=True, exist_ok=True)

    patients = None
    if split == "training" and partition == "train":
        patients = state.get("train_patients")
    elif split == "training" and partition == "validation":
        patients = state.get("validation_patients")
    if split == "training" and partition != "all" and patients is None:
        raise ValueError("Checkpoint does not contain patient split metadata")
    for record in discover_phase_pairs(data_root, split, patients=patients):
        image, reference = load_volume_cached(str(record["image"]))
        paired, _ = load_volume_cached(str(record["paired_image"]))
        if image.ndim != 3 or paired.shape != image.shape:
            raise ValueError(f"{record['patient']} {record['phase']}: ED and ES volumes must have matching 3D shapes")
        image, paired = robust_normalize(image), robust_normalize(paired)
        predictions = np.zeros(image.shape, dtype=np.uint8)
        with torch.no_grad():
            for z in range(image.shape[2]):
                x = np.concatenate((_slice_stack(image, z), _slice_stack(paired, z)), axis=0)
                x_tensor = torch.from_numpy(np.ascontiguousarray(x[None], dtype=np.float32)).to(device)
                phase_tensor = torch.tensor([record["phase_index"]], device=device)
                predictions[:, :, z] = model(x_tensor, phase_tensor).argmax(1)[0].cpu().numpy().astype(np.uint8)
        header = reference.header.copy()
        header.set_data_dtype(np.uint8)
        destination = out_root / f"{record['patient']}_{record['phase']}_pred.nii.gz"
        nib.save(nib.Nifti1Image(predictions, reference.affine, header), str(destination))


def select_best_fold_checkpoint(cv_dir: Path) -> tuple[Path, int, float]:
    """Select the CV best.pt checkpoint with the highest saved validation Dice."""
    candidates = []
    for checkpoint in Path(cv_dir).glob("fold_*/best.pt"):
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        fold = state.get("fold")
        score = state.get("validation_dice")
        if fold is None or score is None:
            raise ValueError(f"{checkpoint} is missing fold or validation_dice metadata")
        score = float(score)
        if not math.isfinite(score):
            raise ValueError(f"{checkpoint} has a non-finite validation_dice")
        candidates.append((checkpoint, int(fold), score))
    if not candidates:
        raise FileNotFoundError(f"No fold_*/best.pt checkpoints found in {cv_dir}")
    candidates.sort(key=lambda item: (-item[2], item[1]))
    return candidates[0]


def predict_best_fold(data_root: Path, cv_dir: Path, output_dir: Path, device_name="auto") -> dict:
    checkpoint, fold, score = select_best_fold_checkpoint(cv_dir)
    predict(data_root, checkpoint, "testing", output_dir, device_name, partition="all")
    return {"selected_fold": fold, "validation_dice": score,
            "checkpoint": str(checkpoint), "prediction_dir": str(Path(output_dir) / "testing")}
