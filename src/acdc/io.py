from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

import nibabel as nib
import numpy as np


_PHASE_FILE = re.compile(r"^(patient\d{3})_(ED|ES)\.nii\.gz$")


def parse_phase_file(path: Path) -> tuple[str, str]:
    match = _PHASE_FILE.fullmatch(path.name)
    if not match:
        raise ValueError(f"Expected patientNNN_ED.nii.gz or patientNNN_ES.nii.gz, got {path.name}")
    return match.group(1), match.group(2)


def discover_phase_pairs(data_root: Path, split: str, patients: list[str] | None = None,
                         require_labels: bool = False) -> list[dict]:
    """Find explicit ED/ES image pairs in imagesTr or imagesTs."""
    if split not in {"training", "testing"}:
        raise ValueError("split must be training or testing")
    image_dir = Path(data_root) / ("imagesTr" if split == "training" else "imagesTs")
    label_dir = Path(data_root) / "labelsTr" if split == "training" else Path(data_root) / "labelsTs"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Expected image directory {image_dir}")
    if require_labels and not label_dir.is_dir():
        raise FileNotFoundError(f"Expected label directory {label_dir}")
    wanted = set(patients) if patients is not None else None
    grouped: dict[str, dict[str, Path]] = {}
    for path in sorted(image_dir.glob("patient*_*.nii.gz")):
        pid, phase = parse_phase_file(path)
        if wanted is None or pid in wanted:
            if phase in grouped.setdefault(pid, {}):
                raise ValueError(f"Duplicate {phase} image for {pid}")
            grouped[pid][phase] = path
    if wanted is not None and wanted - grouped.keys():
        raise ValueError(f"No images found for patients {sorted(wanted - grouped.keys())}")
    if not grouped:
        raise FileNotFoundError(f"No patientNNN_ED/ES NIfTI images found in {image_dir}")

    records = []
    for pid, phases in sorted(grouped.items()):
        missing = {"ED", "ES"} - phases.keys()
        if missing:
            raise ValueError(f"{pid}: missing phase images {sorted(missing)} in {image_dir}")
        for phase in ("ED", "ES"):
            image_path = phases[phase]
            label_path = label_dir / image_path.name
            if require_labels and not label_path.is_file():
                raise FileNotFoundError(f"Missing training label {label_path}")
            records.append({"patient": pid, "phase": phase, "phase_index": 0 if phase == "ED" else 1,
                            "image": image_path, "paired_image": phases["ES" if phase == "ED" else "ED"],
                            "label": label_path if label_path.is_file() else None})
    return records


def load_nifti(path: Path) -> tuple[np.ndarray, nib.Nifti1Image]:
    obj = nib.load(str(path))
    return np.asarray(obj.dataobj, dtype=np.float32), obj


@lru_cache(maxsize=8)
def load_volume_cached(path_string: str) -> tuple[np.ndarray, nib.Nifti1Image]:
    return load_nifti(Path(path_string))


def robust_normalize(x: np.ndarray) -> np.ndarray:
    """Percentile clip and z-normalize one 3D image volume."""
    x = np.asarray(x, dtype=np.float32)
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros_like(x)
    lo, hi = np.percentile(x[finite], (0.5, 99.5))
    x = np.clip(np.nan_to_num(x, nan=float(lo), posinf=float(hi), neginf=float(lo)), lo, hi)
    mean, std = float(x[finite].mean()), float(x[finite].std())
    return (x - mean) / max(std, 1e-6)


def validate_training_root(data_root: Path) -> list[dict]:
    records = discover_phase_pairs(data_root, "training", require_labels=True)
    validate_records(records)
    return records


def validate_records(records: list[dict]) -> None:
    for record in records:
        image, _ = load_volume_cached(str(record["image"]))
        paired, _ = load_volume_cached(str(record["paired_image"]))
        label, _ = load_volume_cached(str(record["label"]))
        if image.ndim != 3 or paired.shape != image.shape or label.shape != image.shape:
            raise ValueError(f"{record['patient']} {record['phase']}: ED, ES, and label shapes must match and be 3D")
        if not np.isin(np.unique(label), [0, 1, 2, 3]).all():
            raise ValueError(f"{record['patient']}: expected labels in {{0,1,2,3}}")


def validate_dataset_root(data_root: Path) -> tuple[list[dict], list[dict]]:
    """Validate ED/ES images and labels in both training and testing splits."""
    train = validate_training_root(data_root)
    test = discover_phase_pairs(data_root, "testing", require_labels=True)
    validate_records(test)
    return train, test
