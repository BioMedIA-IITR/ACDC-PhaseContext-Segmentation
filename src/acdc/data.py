from __future__ import annotations

import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from .io import discover_phase_pairs, load_volume_cached, pathology_group, robust_normalize


def split_patients(data_root: Path, fraction: float, seed: int):
    records = discover_phase_pairs(data_root, "training", require_labels=True)
    patients = sorted({r["patient"] for r in records})
    if len(patients) < 2:
        raise ValueError("Need at least two patients for a patient-level validation split")
    group_by_patient = {patient: pathology_group(patient) for patient in patients}
    if any(group is None for group in group_by_patient.values()):
        raise ValueError("Pathology-stratified splitting requires training IDs patient001 through patient100")
    train_ids, val_ids = [], []
    for group_index, group in enumerate(("DCM", "HCM", "MINF", "NOR", "RV")):
        members = [patient for patient in patients if group_by_patient[patient] == group]
        if len(members) < 2:
            raise ValueError(f"Need at least two {group} patients for a stratified split")
        random.Random(seed + group_index).shuffle(members)
        n_val = min(len(members) - 1, max(1, round(len(members) * fraction)))
        val_ids.extend(members[:n_val])
        train_ids.extend(members[n_val:])
    return sorted(train_ids), sorted(val_ids)


def make_cv_splits(data_root: Path, n_folds: int = 5, seed: int = 42) -> dict:
    """Build deterministic patient-grouped, pathology-stratified K-fold splits."""
    records = discover_phase_pairs(data_root, "training", require_labels=True)
    patients = sorted({r["patient"] for r in records})
    if n_folds < 2 or n_folds > len(patients):
        raise ValueError(f"n_folds must be between 2 and the number of patients ({len(patients)})")
    group_by_patient = {patient: pathology_group(patient) for patient in patients}
    if any(group is None for group in group_by_patient.values()):
        raise ValueError("Pathology-stratified CV requires training IDs patient001 through patient100")
    patients_by_group = {group: [p for p in patients if group_by_patient[p] == group]
                         for group in ("DCM", "HCM", "MINF", "NOR", "RV")}
    if any(len(group_patients) < n_folds for group_patients in patients_by_group.values()):
        raise ValueError("Each pathology category must contain at least one patient per fold")
    validation_by_fold = [[] for _ in range(n_folds)]
    for group_index, group in enumerate(patients_by_group):
        members = patients_by_group[group].copy()
        random.Random(seed + group_index).shuffle(members)
        for fold_index, chunk in enumerate(np.array_split(np.asarray(members, dtype=object), n_folds)):
            validation_by_fold[fold_index].extend(chunk.tolist())
    folds = []
    for fold_id, validation_group in enumerate(validation_by_fold, start=1):
        validation = sorted(validation_group)
        validation_set = set(validation)
        training = sorted(p for p in patients if p not in validation_set)
        validation_counts = {group: sum(group_by_patient[p] == group for p in validation)
                             for group in patients_by_group}
        training_counts = {group: sum(group_by_patient[p] == group for p in training)
                           for group in patients_by_group}
        folds.append({"fold": fold_id, "train_patients": training,
                      "validation_patients": validation,
                      "train_group_counts": training_counts,
                      "validation_group_counts": validation_counts})
    return {"schema_version": 2, "stratified_by": "pathology_group_from_patient_id",
            "n_folds": n_folds, "seed": seed, "patients": patients,
            "group_by_patient": group_by_patient, "folds": folds}


def load_fold_split(data_root: Path, split_json: Path, fold: int) -> tuple[list[str], list[str]]:
    """Load and validate a fold split; assignments are always patient-level."""
    if fold < 1:
        raise ValueError("fold is 1-based and must be at least 1")
    payload = json.loads(Path(split_json).read_text())
    available = {r["patient"] for r in discover_phase_pairs(data_root, "training", require_labels=True)}
    json_patients = set(payload.get("patients", []))
    if json_patients != available:
        raise ValueError("Split JSON patient list does not exactly match patients in imagesTr/labelsTr")
    group_by_patient = {patient: pathology_group(patient) for patient in available}
    if any(group is None for group in group_by_patient.values()):
        raise ValueError("Pathology-stratified CV requires training IDs patient001 through patient100")
    supplied_groups = payload.get("group_by_patient")
    if supplied_groups is not None and supplied_groups != group_by_patient:
        raise ValueError("Split JSON group_by_patient mapping does not match the configured patient ID ranges")
    n_folds = int(payload.get("n_folds", 0))
    all_entries = payload.get("folds", [])
    if n_folds < 2 or len(all_entries) != n_folds:
        raise ValueError("Split JSON n_folds does not match its folds list")
    fold_ids = [int(entry.get("fold", -1)) for entry in all_entries]
    if sorted(fold_ids) != list(range(1, n_folds + 1)):
        raise ValueError("Split JSON fold IDs must be consecutive and 1-based")
    validation_counts = {patient: 0 for patient in available}
    validation_group_counts_by_fold = []
    for entry in all_entries:
        raw_train = entry.get("train_patients", [])
        raw_val = entry.get("validation_patients", [])
        entry_train = set(raw_train)
        entry_val = set(raw_val)
        if len(entry_train) != len(raw_train) or len(entry_val) != len(raw_val):
            raise ValueError(f"Fold {entry.get('fold')} contains duplicate patient IDs")
        if entry_train & entry_val or entry_train | entry_val != available:
            raise ValueError(f"Fold {entry.get('fold')} must partition every training patient exactly once")
        if entry_train != available - entry_val:
            raise ValueError(f"Fold {entry.get('fold')} training patients must be the complement of validation patients")
        for patient in entry_val:
            validation_counts[patient] = validation_counts.get(patient, 0) + 1
        group_counts = {group: sum(group_by_patient[p] == group for p in entry_val)
                        for group in ("DCM", "HCM", "MINF", "NOR", "RV")}
        for group, total in ((group, sum(value == group for value in group_by_patient.values()))
                             for group in group_counts):
            low, remainder = divmod(total, n_folds)
            if group_counts[group] not in {low, low + (1 if remainder else 0)}:
                raise ValueError(f"Fold {entry.get('fold')} is not balanced for {group}; regenerate stratified splits")
        validation_group_counts_by_fold.append(group_counts)
    if any(count != 1 for count in validation_counts.values()):
        raise ValueError("Each patient must appear in the validation set of exactly one fold")
    for group in ("DCM", "HCM", "MINF", "NOR", "RV"):
        counts = [fold_counts[group] for fold_counts in validation_group_counts_by_fold]
        if max(counts) - min(counts) > 1:
            raise ValueError(f"Validation allocation for {group} is not balanced across folds")
    entries = [entry for entry in all_entries if int(entry.get("fold", -1)) == fold]
    if len(entries) != 1:
        raise ValueError(f"Split JSON must contain exactly one entry for fold {fold}")
    entry = entries[0]
    train_ids = list(entry["train_patients"])
    val_ids = list(entry["validation_patients"])
    train_set, val_set = set(train_ids), set(val_ids)
    if len(train_set) != len(train_ids) or len(val_set) != len(val_ids):
        raise ValueError(f"Fold {fold} contains duplicate patient IDs")
    if train_set & val_set:
        raise ValueError(f"Fold {fold} has patients assigned to both training and validation")
    if train_set | val_set != available:
        raise ValueError(f"Fold {fold} must assign every imagesTr patient exactly once")
    return sorted(train_set), sorted(val_set)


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
