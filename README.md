# Score-Based Ensemble Deep Learning Prototype — OLIVES Dataset

This is a runnable prototype of your proposed architecture (U-Net → CNN →
LSTM → score-based ensemble classifier), adapted to what the **OLIVES**
dataset actually provides: OCT B-scan images labeled with biomarkers, no
pixel-level segmentation masks and no iris images. Read "Design decisions
and how this maps to your proposal" below before you defend this — it
explains exactly where the prototype matches your proposal and where it
had to adapt, so you can speak to it confidently.

## 0. Files in this folder

```
config.py              <- EDIT PATHS HERE FIRST
common.py              <- filename parsing + label auto-detection helpers
inspect_data.py         <- STEP 1: run this first, changes nothing
build_manifest.py       <- STEP 2: builds clean train/val/test manifests
dataset.py               <- PyTorch Dataset/DataLoader
models.py                <- U-Net + CNN backbones + attention-BiLSTM + head
metrics.py                <- accuracy/precision/recall/F1/ROC-AUC helpers
train.py                   <- STEP 3: trains one backbone at a time
evaluate_ensemble.py        <- STEP 4: combines backbones into the ensemble
requirements.txt
```

Copy all of these files into the root of your `ensemble_prototype` project
(the same folder that already has `olives_audit.py`, `audit_outputs/`, and
the `olives_*.csv` files, per your screenshot).

## 1. Environment setup

You already have a venv (`venv\Scripts\Activate.ps1` in your screenshot).
Activate it, then install dependencies:

```powershell
cd D:\CapstoneProject\ensemble_prototype
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If you have an NVIDIA GPU and want to use it, install the CUDA build of
PyTorch instead (check https://pytorch.org/get-started/locally/ for the
exact command for your CUDA version) — everything else in this code works
unchanged and will auto-detect the GPU.

## 2. Edit `config.py`

Open `config.py`. The important lines are:

```python
PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_ROOT = PROJECT_ROOT / "audit_outputs" / "biomarker_images"
CANDIDATE_LABEL_CSVS = [
    PROJECT_ROOT / "olives_biomarker_images.csv",
    PROJECT_ROOT / "olives_biomarkers.csv",
    PROJECT_ROOT / "olives_manifest.csv",
]
```

If your scripts live in the same folder as `audit_outputs/` (as in your
screenshot), you don't need to change anything. If not, hardcode the full
paths.

## 3. Step 1 — inspect your data (run this first, always)

```powershell
python inspect_data.py
```

This **does not train anything**. It prints:
- how many images are in each of `train/validation/test`
- the columns in your labels CSV, their dtypes, and sample values
- which columns it auto-detected as patient/eye/row/split identifiers
- which columns it auto-detected as **biomarker labels** (binary 0/1 columns)

**Check the last part carefully.** It should list something close to the
16 OLIVES biomarkers (fluid_irf, fluid_srf, drt_me, ir_hrf, etc. — the
exact names depend on how your `olives_audit.py` script named them when it
exported `olives_biomarker_images.csv`). If it picks up the wrong columns,
or misses some, open `config.py` and set:

```python
LABEL_COLUMNS_OVERRIDE = ["exact_column_name_1", "exact_column_name_2", ...]
```

using the exact column names printed by `inspect_data.py`, then re-run it
to confirm.

## 4. Step 2 — build the manifests

```powershell
python build_manifest.py
```

This matches every image file actually present on disk to its labels
(by filename first, falling back to parsing `patient_X_eye_Y_row_Z` out of
the filename) and writes:

```
prototype_run/manifests/manifest_train.csv
prototype_run/manifests/manifest_val.csv
prototype_run/manifests/manifest_test.csv
```

It prints a match rate for each split, e.g. `[train] 12189 files on disk ->
12189 matched, 0 unmatched`. **If you see a lot of unmatched files**, the
id columns detected in step 3 are probably wrong — go back to
`inspect_data.py` and check `patient_id` / `eye_id` / `row` were found
correctly.

## 5. Step 3 — train each ensemble member

Train one backbone at a time. Each run trains a full
U-Net → CNN → attention-BiLSTM → classifier pipeline, saves the
best-validation-F1 checkpoint, and logs per-epoch metrics.

```powershell
python train.py --backbone tiny_cnn
python train.py --backbone resnet18
python train.py --backbone densenet121
```

- `tiny_cnn` is a small from-scratch CNN — fastest, good for a first sanity
  check even on CPU.
- `resnet18` / `densenet121` use ImageNet-pretrained weights by default
  (downloaded automatically the first time — needs internet). Add
  `--no_pretrained` to train from scratch instead.
- Useful flags: `--epochs 15 --batch_size 8 --lr 1e-4`
- On Windows, if DataLoader workers cause issues, set `NUM_WORKERS = 0` in
  `config.py`.
- Training stops early if validation macro-F1 hasn't improved in
  `EARLY_STOP_PATIENCE` epochs (default 5) — edit in `config.py`.

Outputs land in `prototype_run/checkpoints/<backbone>.pt` and
`prototype_run/results/<backbone>_history.csv`.

You don't have to train all three — the ensemble script only uses whichever
checkpoints actually exist.

## 6. Step 4 — combine into the score-based ensemble and evaluate

```powershell
python evaluate_ensemble.py --backbones tiny_cnn resnet18 densenet121
```

This loads every checkpoint you trained, runs each model on the
validation and test sets, weights each model's test-set probability by its
own validation macro-F1 score, and averages them into one final
**probabilistic score per biomarker per image** — this is the "score-based
ensemble classification mechanism" from your abstract.

Outputs (`prototype_run/results/`):
- `ensemble_test_report.csv` — accuracy / precision / recall / F1 / ROC-AUC
  per biomarker, plus a `MACRO_AVG` row (exactly the metric set named in
  your abstract)
- `ensemble_probs.csv` — the raw ensemble probability for every test image
  and every biomarker (useful for your report's qualitative examples)
- `roc_curves.png` — per-biomarker ROC curves

## Design decisions and how this maps to your proposal

Be upfront about these in your report/defense — they're reasonable
engineering decisions, not shortcuts, and reviewers will respect that you
made them explicitly rather than silently:

| Proposal component | What OLIVES lets you do | What this prototype does |
|---|---|---|
| U-Net segments iris + retinal vessels | OLIVES has **no iris images** and **no pixel-level segmentation masks** | U-Net is used as a **self-supervised enhancement front end**: it reconstructs the OCT scan (trained with an MSE reconstruction loss, no labels needed) and its output is concatenated with the original image before the CNN. This keeps a genuine, trainable U-Net in the pipeline without inventing ground truth that doesn't exist. |
| CNN extracts spatial/texture biomarkers | OLIVES gives per-image biomarker labels directly | Three CNN backbones (tiny_cnn / ResNet-18 / DenseNet-121) each extract a feature map from the U-Net-enhanced image, exactly as proposed. |
| LSTM captures contextual dependencies | Each sample here is a single 2D B-scan, not an explicit temporal sequence | The CNN's final feature map is pooled over height and treated as a **left-to-right sequence across the width of the scan**, fed into an attention-weighted BiLSTM — this is a standard, published way to apply an LSTM within a single image (also used by two of the papers in your literature review, [8] and [9]) rather than across a time series. |
| Score-based ensemble → probabilistic risk | — | Each backbone's sigmoid output is a probability ("score"); the ensemble combines them via a validation-F1-weighted average, mirroring the calibrated-ensemble approach of Qin et al. [20] in your review. |
| Diabetes prediction | OLIVES labels are **biomarkers** (IRF, SRF, etc.) and DR/DME diagnosis, not diabetes status directly | The prototype predicts biomarkers (the intermediate representation your full proposal also relies on). If you also want a direct DR/DME disease-label model, that's a one-line change: point `LABEL_COLUMNS_OVERRIDE` at the disease column instead of the biomarker columns — the rest of the pipeline (U-Net/CNN/LSTM/ensemble) is unchanged. |

## Troubleshooting

- **`FileNotFoundError` in `find_csv_with_labels`**: check
  `config.CANDIDATE_LABEL_CSVS` points at a real file.
- **`build_manifest.py` reports 0 matched**: your id columns weren't
  detected correctly — re-check `inspect_data.py`'s output, and consider
  adding your CSV's exact column names to `config.ID_LIKE_COLUMNS` or
  setting `LABEL_COLUMNS_OVERRIDE`.
- **Training is slow on CPU**: lower `IMAGE_SIZE` in `config.py` (e.g. 128)
  and use `--backbone tiny_cnn` first to validate the pipeline before
  running the heavier backbones.
- **Out of memory**: lower `--batch_size`.
- **A biomarker's ROC-AUC shows as `NaN`**: that biomarker has only one
  class (all 0s or all 1s) in that split — this is a data issue, not a bug;
  check `positive_count` in the report CSV.
