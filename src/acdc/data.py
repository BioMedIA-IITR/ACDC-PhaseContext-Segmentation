from __future__ import annotations

from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from .io import find_phase_files, load_volume_cached, load_normalized_cine_frame, read_info, robust_normalize


def split_patients(data_root: Path, fraction: float, seed: int):
    patients = sorted(p.name for p in (data_root / "training").glob("patient[0-9][0-9][0-9]") if p.is_dir())
    if len(patients) < 2:
        raise ValueError("Need at least two training patients for a patient-level validation split")
    rng = random.Random(seed)
    rng.shuffle(patients)
    n_val = min(len(patients) - 1, max(1, round(len(patients) * fraction)))
    return sorted(patients[n_val:]), sorted(patients[:n_val])


class ACDCSliceDataset(Dataset):
    """2D slices with adjacent Z and cine-time context; labels exist at ED/ES only."""
    def __init__(self, data_root: Path, patients: list[str], augment: bool = False,
                 frame_index_base: int = 1, max_slices_per_volume: int = 0):
        self.data_root, self.augment = Path(data_root), augment
        self.frame_index_base = frame_index_base
        self.records, self.samples = [], []
        for pid in patients:
            patient_dir = self.data_root / "training" / pid
            info = read_info(patient_dir / "Info.cfg")
            for record in find_phase_files(patient_dir, info, frame_index_base):
                image, _ = load_volume_cached(str(record["image"]))
                label, _ = load_volume_cached(str(record["label"]))
                if image.ndim != 3 or label.ndim != 3 or image.shape != label.shape:
                    raise ValueError(f"{pid} {record['phase']}: image/label must be matching 3D volumes")
                if not np.isin(np.unique(label), [0, 1, 2, 3]).all():
                    raise ValueError(f"{pid}: expected labels in {{0,1,2,3}}")
                record["shape"] = image.shape
                record["phase_index"] = 0 if record["phase"] == "ED" else 1
                record["cine_frame_count"] = int(info.get("NbFrame", 0))
                rec_i = len(self.records)
                self.records.append(record)
                slices = list(range(image.shape[2]))
                if max_slices_per_volume > 0 and len(slices) > max_slices_per_volume:
                    slices = np.linspace(0, len(slices)-1, max_slices_per_volume).round().astype(int).tolist()
                self.samples.extend((rec_i, z) for z in slices)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        record_i, z = self.samples[index]
        rec = self.records[record_i]
        image, _ = load_volume_cached(str(rec["image"]))
        label, _ = load_volume_cached(str(rec["label"]))
        image = robust_normalize(image)
        h, w, depth = image.shape
        z_stack = np.stack([image[:, :, min(max(z + dz, 0), depth - 1)] for dz in (-1, 0, 1)])
        prev, nxt = image[:, :, z], image[:, :, z]
        if rec["cine"].is_file():
            t = rec["cine_frame_count"]
            if t:
                idx = rec["frame"] - self.frame_index_base
                if not 0 <= idx < t:
                    raise ValueError(f"{rec['patient']}: Info.cfg frame {rec['frame']} maps outside cine T={t}; check frame_index_base")
                prev = load_normalized_cine_frame(str(rec["cine"]), (idx - 1) % t)[:, :, z]
                nxt = load_normalized_cine_frame(str(rec["cine"]), (idx + 1) % t)[:, :, z]
        x = np.concatenate((z_stack, prev[None], nxt[None]), axis=0)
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
