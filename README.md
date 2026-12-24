# ACDC Phase-Context Segmentation

PyTorch research code for segmenting the right ventricle (RV), myocardium (MYO), and left ventricle (LV) from ACDC cardiac cine-MRI at end-diastole (ED) and end-systole (ES). It uses a **Phase-Conditioned Temporal Fusion Transformer U-Net (PCSU-Net)**: separate spatial and temporal encoders, cross-gated feature fusion at multiple scales, an ED/ES phase embedding, and a transformer bottleneck.

The model uses five channels for each axial slice: the target phase slice and its adjacent Z slices, plus the same slice from the preceding and following cine frames. It is an experimental research architecture. This repository does not establish state-of-the-art performance, clinical validity, or novelty; benchmark those claims with controlled comparisons and a literature review.

## What the commands do

| Command | Purpose | Main output |
| --- | --- | --- |
| `acdc prepare` | Check the labeled training directory and write a manifest | `training_manifest.json` |
| `acdc train` | Train on a patient-level subset and select by validation Dice | `best.pt`, `last.pt`, `history.json`, `split.json` |
| `acdc predict` | Write ED/ES segmentation volumes for a split | NIfTI prediction masks |

The code does not include an evaluation command for the 50 held-out subjects. The training history contains validation Dice; prediction masks are outputs, not test metrics.

## Data layout

Download and extract ACDC separately. Point `--data-root` to the directory containing `training/` and `testing/`:

```text
/path/to/ACDC/
├── training/
│   ├── patient001/
│   │   ├── Info.cfg
│   │   ├── patient001_4d.nii.gz
│   │   ├── patient001_frameXX.nii.gz
│   │   ├── patient001_frameXX_gt.nii.gz
│   │   └── ...
│   └── patient100/
└── testing/
    ├── patient101/
    └── patient150/
```

Each patient needs an `Info.cfg` containing `ED`, `ES`, and `Group`. Labeled training patients need the 4D cine plus extracted 3D ED/ES images and corresponding `_gt.nii.gz` masks. Ground-truth labels are 0 background, 1 RV, 2 MYO, and 3 LV. Testing prediction requires `Info.cfg`, the 4D cine, and the extracted ED/ES image files; it does not read test labels.

NIfTI arrays are read in nibabel `(X, Y, Z[, T])` order. The model runs slice-wise in XY, using neighboring Z slices and temporal frames as context. The code does not resample physical spacing. It assumes `Info.cfg` frame indices are one-based by default; change `frame_index_base` in the config if the local data uses zero-based indices. Confirm frame indexing, axis orientation, and filenames against your ACDC copy before a full experiment.

## Setup

Requirements: Python 3.10 or newer, a PyTorch 2.1+ build, and enough RAM/GPU memory for 2D batches. GPU training is recommended. Install a CUDA-compatible PyTorch build for your system first if needed, following the official PyTorch installation selector.

```bash
git clone https://github.com/BioMedIA-IITR/ACDC-PhaseContext-Segmentation.git
cd ACDC-PhaseContext-Segmentation
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Check the active PyTorch and device:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

On Windows PowerShell, activate the environment with `.venv\\Scripts\\Activate.ps1` instead of `source .venv/bin/activate`.

## Prepare the data manifest

```bash
acdc prepare --data-root /path/to/ACDC --output-dir work/prepared
```

The command checks the discovered `training/patientNNN` folders, `Info.cfg` files, and ED/ES image and mask files. It writes `work/prepared/training_manifest.json`. It does not copy or modify the MRI data.

## Train

```bash
acdc train \
  --data-root /path/to/ACDC \
  --output-dir work/pcsu_run \
  --config configs/acdc.yaml
```

The default config uses seed 42, 100 epochs, batch size 16, AdamW, Dice plus cross-entropy loss, and automatic CUDA selection when available. It deterministically reserves 20% of the training patients for validation and trains on the other 80%; all slices and both phases from a patient remain together. The official `testing/` split is not used in training or checkpoint selection. This is one holdout split, not cross-validation; use patient-level cross-validation for publication-quality model selection.

Training writes:

```text
work/pcsu_run/
├── best.pt       # checkpoint with highest mean validation foreground Dice
├── last.pt       # latest epoch checkpoint
├── history.json  # epoch losses and validation Dice values
└── split.json    # patient IDs used for training and validation
```

`history.json` records aggregate validation Dice for RV, MYO, and LV, not per-patient or per-phase measurements. Check the saved split and training history before reporting results.

### Main config options

| Setting | Default | Meaning |
| --- | ---: | --- |
| `validation_fraction` | `0.2` | Fraction of training patients reserved for validation |
| `frame_index_base` | `1` | Convert `Info.cfg` frame numbers to 4D cine indices |
| `epochs` | `100` | Training epochs |
| `batch_size` | `16` | 2D slice batch size |
| `base_channels` | `32` | Width of the model; increasing it raises memory use |
| `num_workers` | `4` | DataLoader worker processes |
| `max_slices_per_volume` | `0` | `0` uses every slice; positive values subsample slices per ED/ES volume |
| `augment` | `true` | Enable simple in-plane flips/transposition during training |

Edit `configs/acdc.yaml` to change these values. Keep any changes with the run artifacts so the experiment can be reproduced.

## Generate segmentation results

Run inference on the held-out split with the best checkpoint:

```bash
acdc predict \
  --data-root /path/to/ACDC \
  --checkpoint work/pcsu_run/best.pt \
  --split testing \
  --output-dir work/predictions
```

To generate masks for the training split instead, set `--split training`. Prediction processes ED and ES for every patient folder in the selected split. It writes one 3D integer label volume per phase and preserves the corresponding image affine and header:

```text
work/predictions/testing/patient101/patient101_frameXX_pred.nii.gz
work/predictions/testing/patient101/patient101_frameYY_pred.nii.gz
```

Use a NIfTI viewer or your evaluation software to inspect these masks. The output labels are 0 background, 1 RV, 2 MYO, and 3 LV. The prediction command does not calculate Dice, Hausdorff distance, confidence intervals, or other test-set metrics. If labeled test data is available to you under the dataset protocol, evaluate it separately and avoid using those results to tune the model.

## Research and reproducibility notes

- Do not tune hyperparameters on the official 50-patient test set.
- For stronger estimates, perform repeated patient-level cross-validation on the 100 training patients, then evaluate the test set once.
- Report patient-level and phase-specific metrics, class-wise results, uncertainty intervals, voxel spacing, preprocessing, and the exact split/configuration.
- The included Dice metric is voxel-space and the code does not currently provide spacing-aware Hausdorff 95 or a full challenge evaluation pipeline.
- Record your Python/PyTorch versions, hardware, ACDC release, and command line with each experiment.

## Project layout

```text
configs/acdc.yaml       Experiment configuration
src/acdc/io.py          ACDC metadata and NIfTI loading
src/acdc/data.py        Patient split and 2D+t slice dataset
src/acdc/model.py       PCSU-Net architecture
src/acdc/losses.py      Dice + cross-entropy loss
src/acdc/metrics.py     Foreground Dice calculation
src/acdc/train.py       Training and validation loop
src/acdc/inference.py   ED/ES NIfTI prediction
src/acdc/cli.py         prepare, train, and predict commands
```

The dataset and trained checkpoints are not included in this repository.

