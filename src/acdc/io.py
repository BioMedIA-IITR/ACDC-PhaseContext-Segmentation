from __future__ import annotations

from pathlib import Path
import re
from functools import lru_cache

import nibabel as nib
import numpy as np


def read_info(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            values[key.strip()] = value.strip()
    required = {"ED", "ES", "Group"}
    missing = required - values.keys()
    if missing:
        raise ValueError(f"{path}: missing Info.cfg fields {sorted(missing)}")
    return values


def patient_id(path: Path) -> str:
    match = re.fullmatch(r"patient(\d{3})", path.name)
    if not match:
        raise ValueError(f"Unexpected patient directory: {path}")
    return path.name


def find_phase_files(patient_dir: Path, info: dict[str, str], frame_index_base: int = 1):
    pid = patient_id(patient_dir)
    result = []
    for phase in ("ED", "ES"):
        frame = int(info[phase])
        image = patient_dir / f"{pid}_frame{frame:02d}.nii.gz"
        label = patient_dir / f"{pid}_frame{frame:02d}_gt.nii.gz"
        cine = patient_dir / f"{pid}_4d.nii.gz"
        if not image.is_file() or not label.is_file():
            raise FileNotFoundError(f"Missing image/label for {pid} {phase}: {image}, {label}")
        result.append({"patient": pid, "phase": phase, "frame": frame,
                       "image": image, "label": label, "cine": cine})
    return result


def load_nifti(path: Path) -> tuple[np.ndarray, nib.Nifti1Image]:
    obj = nib.load(str(path))
    return np.asarray(obj.dataobj, dtype=np.float32), obj


@lru_cache(maxsize=8)
def load_volume_cached(path_string: str) -> tuple[np.ndarray, nib.Nifti1Image]:
    return load_nifti(Path(path_string))


@lru_cache(maxsize=2)
def _load_cine_cached(path_string: str) -> np.ndarray:
    cine, _ = load_nifti(Path(path_string))
    if cine.ndim != 4:
        raise ValueError(f"Expected 4D cine at {path_string}, got shape {cine.shape}")
    return cine


def robust_normalize(x: np.ndarray) -> np.ndarray:
    """Percentile clip and z-normalize one image frame, keeping background stable."""
    x = np.asarray(x, dtype=np.float32)
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros_like(x)
    lo, hi = np.percentile(x[finite], (0.5, 99.5))
    x = np.clip(np.nan_to_num(x, nan=float(lo), posinf=float(hi), neginf=float(lo)), lo, hi)
    mean, std = float(x[finite].mean()), float(x[finite].std())
    return (x - mean) / max(std, 1e-6)


@lru_cache(maxsize=8)
def load_normalized_cine_frame(path_string: str, index: int) -> np.ndarray:
    """Cache one normalized 3D cine frame (small bounded cache per worker)."""
    cine = _load_cine_cached(path_string)
    return robust_normalize(cine[..., index])


def validate_training_root(data_root: Path) -> list[dict]:
    root = data_root / "training"
    if not root.is_dir():
        raise FileNotFoundError(f"Expected {root}")
    patients = sorted(p for p in root.glob("patient[0-9][0-9][0-9]") if p.is_dir())
    if not patients:
        raise FileNotFoundError(f"No patientNNN directories in {root}")
    records = []
    for p in patients:
        info = read_info(p / "Info.cfg")
        records.extend(find_phase_files(p, info))
    return records
