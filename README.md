# ACDC Phase-Context Segmentation

PyTorch research code for segmenting the right ventricle (RV), myocardium (MYO), and left ventricle (LV) from ACDC cardiac MRI at end-diastole (ED) and end-systole (ES). **PCPF-Net** (Phase-Conditioned Cross-Phase Fusion Transformer U-Net) combines neighboring short-axis slices from the target phase with the corresponding slices from the other phase. It uses separate encoders, cross-gated feature fusion, an ED/ES phase embedding, and a transformer bottleneck.

This version is designed for the flat `imagesTr` / `imagesTs` / `labelsTr` / `labelsTs` layout below. It does not require `Info.cfg` or 4D cine files. Because only ED and ES volumes are available, the model uses cross-phase context rather than preceding/following cine-frame context. This is an experimental research architecture; the repository does not establish novelty, state-of-the-art performance, or clinical validity.

## Dataset layout

```text
ACDC_Dataset/
├── imagesTr/
│   ├── patient001_ED.nii.gz
│   ├── patient001_ES.nii.gz
│   └── ...
├── labelsTr/
│   ├── patient001_ED.nii.gz
│   ├── patient001_ES.nii.gz
│   └── ...
├── imagesTs/
│   ├── patient101_ED.nii.gz
│   ├── patient101_ES.nii.gz
│   └── ...
└── labelsTs/                 # optional; not read by training or prediction
```

Each training patient must have an ED and ES image in `imagesTr/`, with matching masks of the same names in `labelsTr/`. Each prediction patient must have both ED and ES images in `imagesTs/`. Filenames must follow `patientNNN_ED.nii.gz` and `patientNNN_ES.nii.gz`. Label values are 0 background, 1 RV, 2 MYO, and 3 LV. All input and label files must be 3D NIfTI volumes with matching shapes for each patient's ED/ES pair.

The code reads NIfTI arrays in nibabel `(X, Y, Z)` order and segments axial XY slices. It does not resample voxel spacing or perform orientation harmonization. Check image orientation and label alignment in your data before training.

## Setup

Requirements: Python 3.10+, PyTorch 2.1+, and the packages in `pyproject.toml`. GPU training is recommended. If using CUDA, install a PyTorch build compatible with your driver using the official PyTorch installation selector, then install this project:

```bash
git clone https://github.com/BioMedIA-IITR/ACDC-PhaseContext-Segmentation.git
cd ACDC-PhaseContext-Segmentation
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Check PyTorch and device availability:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

On Windows PowerShell, activate the virtual environment with `.venv\\Scripts\\Activate.ps1` instead of `source .venv/bin/activate`.

## Validate the dataset

```bash
acdc prepare --data-root /path/to/ACDC_Dataset --output-dir work/prepared
```

This checks that training image and label files exist, that each patient has both ED and ES, that the volumes are 3D and shape matched, and that labels use values 0–3. It writes `work/prepared/training_manifest.json`. It does not copy or modify the dataset.

## Train

```bash
acdc train \
  --data-root /path/to/ACDC_Dataset \
  --output-dir work/pcpf_run \
  --config configs/acdc.yaml
```

By default, training uses seed 42, 100 epochs, batch size 16, AdamW, Dice plus cross-entropy loss, and CUDA when available. It reserves 20% of the `imagesTr/` patients for validation using a deterministic patient-level split; ED and ES volumes from a patient stay in the same split. The `imagesTs/` and `labelsTs/` folders are not read during training or checkpoint selection. This single holdout is a starting point, not a substitute for patient-level cross-validation in publication work.

Training writes:

```text
work/pcpf_run/
├── best.pt       # checkpoint with highest mean validation foreground Dice
├── last.pt       # checkpoint from the final epoch
├── history.json  # epoch losses and aggregate validation Dice
└── split.json    # patient IDs assigned to training and validation
```

`history.json` reports aggregate Dice for RV, MYO, and LV over validation batches. It does not report per-patient or per-phase metrics.

### Config options

Edit `configs/acdc.yaml` before a run as needed:

| Setting | Default | Meaning |
| --- | ---: | --- |
| `validation_fraction` | `0.2` | Fraction of training patients for validation |
| `epochs` | `100` | Training epochs |
| `batch_size` | `16` | Number of 2D slices per batch |
| `base_channels` | `32` | Model width; larger values use more memory |
| `num_workers` | `4` | DataLoader worker processes |
| `max_slices_per_volume` | `0` | `0` uses every slice; a positive value subsamples slices per volume |
| `augment` | `true` | Enable simple in-plane flips and transposition |
| `amp` | `true` | Use automatic mixed precision on CUDA |
| `device` | `auto` | `auto`, `cpu`, or a PyTorch device string such as `cuda:0` |

## Generate segmentation results

Use the selected checkpoint to predict both phases for the held-out images:

```bash
acdc predict \
  --data-root /path/to/ACDC_Dataset \
  --checkpoint work/pcpf_run/best.pt \
  --split testing \
  --output-dir work/predictions
```

For predictions on all training images, use `--split training`. Each prediction uses its target phase and the paired opposite-phase volume as input context. The command writes one 3D NIfTI mask for every ED and ES input, preserving that image's affine and header:

```text
work/predictions/testing/
├── patient101_ED_pred.nii.gz
└── patient101_ES_pred.nii.gz
```

Output labels are 0 background, 1 RV, 2 MYO, and 3 LV. Inspect masks in a NIfTI viewer or use your evaluation software. The prediction command does not calculate test Dice, Hausdorff distance, confidence intervals, or other metrics. Although `labelsTs/` may exist, the current code intentionally does not read it. Evaluate held-out predictions separately and do not use test results to tune the model.

## Reproducible reporting

- Save the exact config, `split.json`, training history, data release, package versions, hardware, and command line for each run.
- For publication, compare with appropriate 2D/2.5D and established segmentation baselines, use patient-level cross-validation for model selection, and evaluate the held-out test set once.
- Report per-class, per-patient, and per-phase metrics with uncertainty intervals and spacing-aware measurements. This code currently reports voxel-space validation Dice only; it does not implement spacing-aware Hausdorff 95 or a complete challenge evaluation pipeline.

## Project layout

```text
configs/acdc.yaml       Experiment configuration
src/acdc/io.py          Flat ACDC file discovery and NIfTI loading
src/acdc/data.py        Patient split and paired-phase slice dataset
src/acdc/model.py       PCPF-Net architecture
src/acdc/losses.py      Dice + cross-entropy loss
src/acdc/metrics.py     Foreground Dice calculation
src/acdc/train.py       Training and validation loop
src/acdc/inference.py   ED/ES NIfTI prediction
src/acdc/cli.py         prepare, train, and predict commands
```

The dataset and trained checkpoints are not included in this repository.
