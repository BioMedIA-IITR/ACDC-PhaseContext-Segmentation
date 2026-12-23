# ACDC Phase-Context Segmentation (PyTorch)

An experimental, reproducible baseline for the ACDC cardiac MRI challenge. The code follows a configurable research-project layout inspired by nnU-Net (separate data, network, training, inference, and metrics modules); it does not copy nnU-Net code or claim state-of-the-art performance.

## Research hypothesis

**Phase-Conditioned Temporal Fusion Transformer U-Net (PCSU-Net)** has separate spatial and temporal encoders, cross-gated fusion at three scales, an ED/ES embedding, and a transformer bottleneck. It combines three neighboring short-axis slices with the same slice from the preceding and following cine frames. The working hypothesis is that adaptive temporal context and global XY reasoning improve boundary consistency when only ED/ES masks are available. This is a proposed architecture, not an established novelty or state-of-the-art claim. A publication should include a current literature review and ablations (no temporal stream, ungated fusion, no transformer, and 2D/2.5D baselines), preferably with repeated patient-level validation.

## Data and leakage policy

Expected root:

```text
ACDC/
├── training/patient001/{Info.cfg, patient001_4d.nii.gz, patient001_frameXX.nii.gz, patient001_frameXX_gt.nii.gz}
└── testing/patient101/{...}
```

Training reads labeled ED/ES volumes only from `training/`. The default validation split is deterministic and patient-level (20% of the 100 training subjects); the official 50 `testing/` subjects are only read by the prediction command. Do not use those labels or scores to tune hyperparameters. Every 2D slice from a subject stays in the same split. The expected annotation labels are 0 background, 1 RV, 2 MYO, 3 LV.

NIfTI arrays are loaded in nibabel's `(X,Y,Z[,T])` order. The model trains on axial `(X,Y)` slices with Z-neighbor and temporal-neighbor channels; it does not resample physical space. For `Info.cfg`, frame indices are assumed one-based by default and can be changed in config. The extracted ED/ES image is used as center frame; temporal neighbors are obtained from the full cine. Validate frame indexing and orientation against the local ACDC release before a study.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Prepare / train / predict

```bash
acdc prepare --data-root /path/to/ACDC --output-dir work/prepared
acdc train --data-root /path/to/ACDC --output-dir work/run --config configs/acdc.yaml
acdc predict --data-root /path/to/ACDC --checkpoint work/run/best.pt --split testing --output-dir work/predictions
```

`prepare` validates the expected training files and writes a patient manifest. `train` builds slices directly from NIfTI and selects the checkpoint by mean validation Dice over foreground classes and ED/ES. `predict` writes NIfTI masks matching each labeled-phase image's affine/header. Checkpoints store config, class mapping, and validation patient IDs.

## Reproducibility and reporting

Use the saved seed/config and record the exact data release, package versions, hardware, and command. Report per-class Dice and Hausdorff 95 (in millimeters after spacing-aware evaluation), per-phase and per-patient results, confidence intervals, and the official challenge protocol. This starter reports voxel-space Dice only; do not present it as a complete clinical evaluation. Tune on patient-level cross-validation within the 100 training subjects, then run the 50 held-out subjects once for final evaluation. The default single holdout is for smoke-starting experiments, not a strong publication estimate.

## Layout

```text
src/acdc/       NIfTI loading, slice dataset, model, loss, metrics, trainer, inference
configs/        experiment configuration
```

The dataset is not included. Obtain it under its applicable terms and point `--data-root` at its extracted directory.

