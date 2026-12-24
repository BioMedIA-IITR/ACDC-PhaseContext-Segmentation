from __future__ import annotations

from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from .io import discover_phase_pairs, load_volume_cached, robust_normalize


def split_patients(data_root: Path, fraction: float, seed: int):
    records = discover_phase_pairs(data_root, "training", require_labels=True)
    patients = sorted({r["patient"] for r in records})
    if len(patients) < 2:
        raise ValueError("Need at least two patients for a patient-level validation split")
    rng = random.Random(seed)
    rng.shuffle(patients)
    n_val = min(len(patients) - 1, max(1, round(len(patients) * fraction)))
    return sorted(patients[n_val:]), sorted(patients[:n_val])


class ACDCSliceDataset(Dataset):
    """2D slices with paired ED/ES cross-phase context from the flat dataset."""
    def __init__(self, data_root: Path, patients: list[str], augment: bool = False,
                 max_slices_per_volume: int = 0):
        self.augment = augment
        self.records = discover_phase_pairs(data_root, "training", patients, require_labels=True)
        self.samples = []
        for rec_i, record in enumerate(self.records):
            image, _ = load_volume_cached(str(record["image"]))
            paired, _ = load_volume_cached(str(record["paired_image"]))
            label, _ = load_volume_cached(str(record["label"]))
            if image.ndim != 3 or paired.shape != image.shape or label.shape != image.shape:
                raise ValueError(f"{record['patient']} {record['phase']}: ED, ES, and label shapes must match and be 3D")
            if not np.isin(np.unique(label), [0, 1, 2, 3]).all():
                raise ValueError(f"{record['patient']}: expected labels in {{0,1,2,3}}")
            depth = image.shape[2]
            slices = list(range(depth))
            if max_slices_per_volume > 0 and len(slices) > max_slices_per_volume:
                slices = np.linspace(0, len(slices) - 1, max_slices_per_volume).round().astype(int).tolist()
            self.samples.extend((rec_i, z) for z in slices)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        record_i, z = self.samples[index]
        rec = self.records[record_i]
        image, _ = load_volume_cached(str(rec["image"]))
        paired, _ = load_volume_cached(str(rec["paired_image"]))
        label, _ = load_volume_cached(str(rec["label"]))
        image, paired = robust_normalize(image), robust_normalize(paired)
        depth = image.shape[2]
        target_stack = np.stack([image[:, :, min(max(z + dz, 0), depth - 1)] for dz in (-1, 0, 1)])
        paired_stack = np.stack([paired[:, :, min(max(z + dz, 0), depth - 1)] for dz in (-1, 0, 1)])
        x = np.concatenate((target_stack, paired_stack), axis=0)
        y = label[:, :, z].astype(np.int64)
        if self.augment:
            if np.random.rand() < 0.5:
                x, y = x[:, :, ::-1].copy(), y[:, ::-1].copy()
            if np.random.rand() < 0.5:
                x, y = x[:, ::-1, :].copy(), y[::-1, :].copy()
            if np.random.rand() < 0.5:
                x, y = x.transpose(0, 2, 1).copy(), y.T.copy()
        return {"image": torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                "label": torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64)),
                "phase": torch.tensor(rec["phase_index"], dtype=torch.long),
                "patient": rec["patient"]}
