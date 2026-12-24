# ACDC Phase-Context Segmentation

PyTorch research code for segmenting the right ventricle (RV), myocardium (MYO), and left ventricle (LV) from ACDC cardiac MRI at end-diastole (ED) and end-systole (ES). **PCPF-Net** (Phase-Conditioned Cross-Phase Fusion Transformer U-Net) combines neighboring short-axis slices from the target phase with corresponding slices from the other phase. It uses separate encoders, cross-gated feature fusion, an ED/ES phase embedding, and a transformer bottleneck.

This project supports the flat `imagesTr` / `imagesTs` / `labelsTr` / `labelsTs` layout below. It does not require `Info.cfg` or 4D cine files. Since only ED and ES volumes are used, the model uses cross-phase context rather than preceding/following cine-frame context. This is an experimental research architecture; this repository does not establish novelty, state-of-the-art performance, or clinical validity.

Training splits use the pathology mapping supplied for the training patient IDs:

| Patient IDs | Group |
| --- | --- |
| `patient001`–`patient020` | DCM |
| `patient021`–`patient040` | HCM |
| `patient041`–`patient060` | MINF |
| `patient061`–`patient080` | NOR |
| `patient081`–`patient100` | RV |

## Dataset layout

```text
ACDC_Dataset/
├── imagesTr/
│   ├── patient001_ED.nii.gz
│   ├── patient001_ES.nii.gz
│   └── ...
├── imagesTs/
│   ├── patient101_ED.nii.gz
│   ├── patient101_ES.nii.gz
│   └── ...
├── labelsTr/
│   ├── patient001_ED.nii.gz
│   ├── patient001_ES.nii.gz
│   └── ...
└── labelsTs/
    ├── patient101_ED.nii.gz
    ├── patient101_ES.nii.gz
    └── ...
```

Each patient needs an ED and ES image in the appropriate image folder, with matching masks of the same names in the label folder. Filenames must follow `patientNNN_ED.nii.gz` and `patientNNN_ES.nii.gz`. The code expects `labelsTs/` for the final evaluation command; those labels are not used in training or prediction. Label values are 0 background, 1 RV, 2 MYO, and 3 LV. All image and label files must be 3D NIfTI volumes. ED and ES images and labels for a patient must have matching shapes.

NIfTI arrays are read in nibabel `(X, Y, Z)` order and segmented slice-wise in XY. The code does not resample voxel spacing or harmonize orientation. Check image orientation and label alignment before training.

## Setup

Requirements: Python 3.10+, PyTorch 2.1+, and the packages in `pyproject.toml`. GPU training is recommended. For CUDA, install a PyTorch build compatible with your driver using the official PyTorch installation selector, then install this project:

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

On Windows PowerShell, activate the environment with `.venv\\Scripts\\Activate.ps1` instead of `source .venv/bin/activate`.

## Validate the dataset

```bash
acdc prepare --data-root /path/to/ACDC_Dataset --output-dir work/prepared
```

This checks paired ED/ES images and labels in all four folders, 3D shapes, image/label shape agreement, and label values 0–3. It writes `work/prepared/dataset_manifest.json`. It does not copy or modify the dataset.

## Train

```bash
acdc train \
  --data-root /path/to/ACDC_Dataset \
  --output-dir work/pcpf_run \
  --config configs/acdc.yaml
```

The default config uses seed 42, 100 epochs, batch size 16, AdamW, Dice plus cross-entropy loss, and CUDA when available. It reserves 20% of the `imagesTr/` patients from each pathology group for validation using a deterministic patient-level split. With 20 patients in each group, this gives 4 validation and 16 training patients per group. ED and ES volumes from one patient stay in the same split. `imagesTs/` and `labelsTs/` are not read during training or checkpoint selection. This one holdout is a starting point; publication work should use patient-level cross-validation for model selection.

Training writes:

```text
work/pcpf_run/
├── best.pt       # checkpoint with highest mean validation foreground Dice
├── last.pt       # checkpoint from the final epoch
├── history.json  # epoch losses and aggregate validation Dice
└── split.json    # patient IDs assigned to training and validation
```

`history.json` reports aggregate RV, MYO, and LV Dice over validation batches, not per-patient or per-phase results.

## Five-fold cross-validation

Generate a reusable JSON split file from the patient IDs in `imagesTr/`:

```bash
acdc make-cv-splits \
  --data-root /path/to/ACDC_Dataset \
  --output-file work/acdc_cv_splits.json \
  --folds 5 \
  --seed 42
```

The JSON stores `train_patients`, `validation_patients`, and group counts for every fold. Splits are stratified by the patient ID ranges above and made by patient ID, never by individual image. With the ACDC 100-patient training set and five folds, each validation fold contains 4 patients per group and each training partition contains 16 per group. When `patient001` is assigned to a fold, both `patient001_ED.nii.gz` and `patient001_ES.nii.gz` go to that same partition. The loader uses both phases as paired model inputs for each target phase.

Train all five folds using the same split file and a separate output directory per fold:

```bash
for fold in 1 2 3 4 5; do
  acdc train \
    --data-root /path/to/ACDC_Dataset \
    --output-dir "work/cv/fold_${fold}" \
    --config configs/acdc.yaml \
    --split-json work/acdc_cv_splits.json \
    --fold "$fold"
done
```

You can supply your own JSON file with the same schema. It must list all training patient IDs and, for every fold, contain complementary `train_patients` and `validation_patients` lists. Every patient must be in the validation list exactly once across the folds, and validation counts for each pathology group must be balanced across folds. The program checks these constraints before training, and the dataset loader includes both ED and ES volumes for every selected patient automatically. The generated JSON also records `group_by_patient`, `train_group_counts`, and `validation_group_counts` so you can inspect each split.

Generate out-of-fold validation predictions and Dice reports for each fold:

```bash
for fold in 1 2 3 4 5; do
  acdc predict \
    --data-root /path/to/ACDC_Dataset \
    --checkpoint "work/cv/fold_${fold}/best.pt" \
    --split training \
    --partition validation \
    --output-dir "work/cv/fold_${fold}/predictions"

  acdc evaluate \
    --data-root /path/to/ACDC_Dataset \
    --predictions-dir "work/cv/fold_${fold}/predictions" \
    --split training \
    --split-json work/acdc_cv_splits.json \
    --fold "$fold" \
    --output-dir "work/cv/fold_${fold}/metrics"
done
```

Each fold gets its own `best.pt`, `history.json`, `split.json`, prediction volumes, per-volume CSV, and summary JSON. Report fold-wise scores and aggregate them across the five held-out patient groups. Keep the official `imagesTs/` and `labelsTs/` out of cross-validation and use them only for the final evaluation.

## Predict the test set with the best fold

After all five folds finish, select the fold whose saved `best.pt` has the highest validation foreground Dice and run that checkpoint on `imagesTs/`:

```bash
acdc predict-best-fold \
  --data-root /path/to/ACDC_Dataset \
  --cv-dir work/cv \
  --output-dir work/best_fold_predictions
```

The command scans `work/cv/fold_*/best.pt`, selects by the checkpoint's saved `validation_dice`, and prints the selected fold and score. It does not inspect `labelsTs/` when choosing a fold. Predictions are written to `work/best_fold_predictions/testing/`. This uses the selected fold's model trained on that fold's training patients; it does not average folds or retrain on all training patients.

Evaluate the selected model's test predictions only after selection:

```bash
acdc evaluate \
  --data-root /path/to/ACDC_Dataset \
  --predictions-dir work/best_fold_predictions \
  --split testing \
  --output-dir work/best_fold_test_metrics
```

### Main config options

Edit `configs/acdc.yaml` before a run as needed:

| Setting | Default | Meaning |
| --- | ---: | --- |
| `validation_fraction` | `0.2` | Fraction of training patients held out for validation |
| `epochs` | `100` | Training epochs |
| `batch_size` | `16` | Number of 2D slices per batch |
| `base_channels` | `32` | Model width; larger values use more memory |
| `num_workers` | `4` | DataLoader worker processes |
| `max_slices_per_volume` | `0` | `0` uses all slices; positive values subsample each phase volume |
| `augment` | `true` | Enable simple in-plane flips and transposition |
| `amp` | `true` | Use automatic mixed precision on CUDA |
| `device` | `auto` | `auto`, `cpu`, or a PyTorch device string such as `cuda:0` |

## Generate segmentation results

Predict both phases for the held-out image set:

```bash
acdc predict \
  --data-root /path/to/ACDC_Dataset \
  --checkpoint work/pcpf_run/best.pt \
  --split testing \
  --output-dir work/predictions
```

For predictions on the training images, use `--split training`. Each output uses the target phase and the paired opposite-phase volume as model context. Prediction writes one 3D NIfTI mask per ED and ES input, preserving that input image's affine and header:

```text
work/predictions/testing/
├── patient101_ED_pred.nii.gz
└── patient101_ES_pred.nii.gz
```

Output labels are 0 background, 1 RV, 2 MYO, and 3 LV. Inspect masks in a NIfTI viewer or continue to evaluation.

## Evaluate predictions

After prediction, calculate voxel-space Dice for each ED/ES volume against the matching labels. For the held-out split:

```bash
acdc evaluate \
  --data-root /path/to/ACDC_Dataset \
  --predictions-dir work/predictions \
  --split testing \
  --output-dir work/results
```

The command writes:

```text
work/results/
├── testing_per_volume_dice.csv  # patient, phase, RV/MYO/LV Dice, foreground mean
└── testing_summary.json         # means across all evaluated ED/ES volumes
```

Use `--split training` to evaluate masks generated for training images. Keep `labelsTs/` strictly for the final held-out evaluation; do not tune hyperparameters against these results. This evaluator does not calculate Hausdorff 95, surface distance, confidence intervals, or official challenge scores.

## Reproducible reporting

- Save the exact config, `split.json`, history, data release, software versions, hardware, and command line for each run.
- For publication, compare with appropriate 2D/2.5D and established segmentation baselines, use patient-level cross-validation for model selection, and evaluate the held-out test set once.
- Report per-class, per-patient, and per-phase metrics with uncertainty intervals and spacing-aware measurements. The included evaluator reports voxel-space Dice only.

## Project layout

```text
configs/acdc.yaml       Experiment configuration
src/acdc/io.py          Flat ACDC file discovery and validation
src/acdc/data.py        Patient split and paired-phase slice dataset
src/acdc/model.py       PCPF-Net architecture
src/acdc/losses.py      Dice + cross-entropy loss
src/acdc/metrics.py     Validation Dice and prediction evaluation
src/acdc/train.py       Training and validation loop
src/acdc/inference.py   ED/ES NIfTI prediction
src/acdc/cli.py         prepare, train, predict, and evaluate commands
```

The dataset and trained checkpoints are not included in this repository.
