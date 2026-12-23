from __future__ import annotations

from pathlib import Path
import torch
import numpy as np
import nibabel as nib

from .io import load_nifti, load_normalized_cine_frame, read_info, robust_normalize
from .model import PCSUNet


def predict(data_root: Path, checkpoint: Path, split: str, output_dir: Path, device_name="auto"):
    if split not in {"training", "testing"}:
        raise ValueError("split must be training or testing")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else ("cpu" if device_name == "auto" else device_name))
    model = PCSUNet(num_classes=int(cfg.get("num_classes", 4)), base_channels=int(cfg.get("base_channels", 32)))
    model.load_state_dict(state["model"]); model.to(device).eval()
    out_root = output_dir / split; out_root.mkdir(parents=True, exist_ok=True)
    for pdir in sorted((data_root / split).glob("patient[0-9][0-9][0-9]")):
        if not pdir.is_dir(): continue
        info = read_info(pdir / "Info.cfg"); pid = pdir.name
        cine_path = pdir / f"{pid}_4d.nii.gz"
        cine, _ = load_nifti(cine_path) if cine_path.is_file() else (None, None)
        for phase in ("ED", "ES"):
            frame = int(info[phase]); image_path = pdir / f"{pid}_frame{frame:02d}.nii.gz"
            image, ref = load_nifti(image_path); image = robust_normalize(image)
            depth = image.shape[2]; preds = np.zeros(image.shape, dtype=np.uint8)
            t = cine.shape[3] if cine is not None and cine.ndim == 4 else 0
            idx = frame - int(cfg.get("frame_index_base", 1))
            if t and not 0 <= idx < t: raise ValueError(f"{pid} frame {frame} outside cine length {t}; check config")
            with torch.no_grad():
                for z in range(depth):
                    z_stack = np.stack([image[:, :, min(max(z+dz, 0), depth-1)] for dz in (-1, 0, 1)])
                    prev = load_normalized_cine_frame(str(cine_path), (idx-1) % t)[:, :, z] if t else image[:, :, z]
                    nxt = load_normalized_cine_frame(str(cine_path), (idx+1) % t)[:, :, z] if t else image[:, :, z]
                    x = np.concatenate((z_stack, prev[None], nxt[None]), axis=0)
                    xt = torch.from_numpy(np.ascontiguousarray(x[None], dtype=np.float32)).to(device)
                    pt = torch.tensor([0 if phase == "ED" else 1], device=device)
                    preds[:, :, z] = model(xt, pt).argmax(1)[0].cpu().numpy().astype(np.uint8)
            dest = out_root / pid; dest.mkdir(exist_ok=True)
            header = ref.header.copy(); header.set_data_dtype(np.uint8)
            nib.save(nib.Nifti1Image(preds, ref.affine, header), str(dest / f"{pid}_frame{frame:02d}_pred.nii.gz"))
