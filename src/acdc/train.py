from __future__ import annotations

import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import ACDCSliceDataset, load_fold_split, split_patients
from .losses import DiceCrossEntropy
from .metrics import dice_per_class
from .model import PCPFNet


def train(data_root: Path, output_dir: Path, config: dict,
          split_json: Path | None = None, fold: int | None = None):
    seed = int(config.get("seed", 42))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if config.get("device", "auto") == "auto" and torch.cuda.is_available()
                          else config.get("device", "cpu") if config.get("device", "auto") != "auto" else "cpu")
    if split_json is not None:
        if fold is None:
            raise ValueError("Provide --fold when using --split-json")
        train_ids, val_ids = load_fold_split(data_root, split_json, fold)
    else:
        if fold is not None:
            raise ValueError("--fold requires --split-json; use acdc make-cv-splits first")
        train_ids, val_ids = split_patients(data_root, float(config.get("validation_fraction", .2)), seed)
    common = dict(max_slices_per_volume=int(config.get("max_slices_per_volume", 0)))
    train_ds = ACDCSliceDataset(data_root, train_ids, augment=bool(config.get("augment", True)), **common)
    val_ds = ACDCSliceDataset(data_root, val_ids, augment=False, **common)
    loader_args = dict(batch_size=int(config.get("batch_size", 16)), num_workers=int(config.get("num_workers", 4)), pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    model = PCPFNet(num_classes=int(config.get("num_classes", 4)), base_channels=int(config.get("base_channels", 32))).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.get("learning_rate", 3e-4)), weight_decay=float(config.get("weight_decay", 1e-5)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(config.get("epochs", 100)))
    criterion = DiceCrossEntropy(int(config.get("num_classes", 4)))
    amp_enabled = bool(config.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    output_dir.mkdir(parents=True, exist_ok=True)
    best = -1.
    history = []
    for epoch in range(1, int(config.get("epochs", 100)) + 1):
        model.train(); train_loss = 0.
        for batch in tqdm(train_loader, desc=f"train {epoch}", leave=False):
            x, y, phase = batch["image"].to(device), batch["label"].to(device), batch["phase"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(x, phase); loss = criterion(logits, y)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            train_loss += loss.item()
        model.eval(); totals = torch.zeros(3, device=device); batches = 0; val_loss = 0.
        with torch.no_grad():
            for batch in val_loader:
                x, y, phase = batch["image"].to(device), batch["label"].to(device), batch["phase"].to(device)
                with torch.autocast(device_type=device.type, enabled=amp_enabled): logits = model(x, phase)
                val_loss += criterion(logits, y).item(); totals += dice_per_class(logits, y, model.head.out_channels); batches += 1
        score = float((totals / max(batches, 1)).mean().cpu())
        row = {"epoch": epoch, "train_loss": train_loss / max(len(train_loader), 1), "val_loss": val_loss / max(batches, 1), "val_dice_foreground": score, "val_dice_rv_myo_lv": (totals / max(batches, 1)).cpu().tolist()}
        history.append(row); print(json.dumps(row)); scheduler.step()
        state = {"model": model.state_dict(), "config": config, "epoch": epoch,
                 "validation_dice": score, "train_patients": train_ids, "validation_patients": val_ids,
                 "class_names": ["background", "RV", "MYO", "LV"], "fold": fold,
                 "split_json": str(split_json) if split_json is not None else None}
        torch.save(state, output_dir / "last.pt")
        if score > best:
            best = score; torch.save(state, output_dir / "best.pt")
        (output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (output_dir / "split.json").write_text(json.dumps({"train_patients": train_ids, "validation_patients": val_ids}, indent=2))
