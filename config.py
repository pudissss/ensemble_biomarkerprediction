"""
config.py
---------
Single place to edit paths and hyperparameters. Everything else imports from here.

IMPORTANT: Edit PROJECT_ROOT / CSV_NAME below to match your machine before running
anything. Run inspect_data.py first -- it will tell you if these are wrong.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths -- EDIT THESE to match your layout
# ---------------------------------------------------------------------------
# The audit outputs live under `audit_outputs/` alongside the image folders.
PROJECT_ROOT = Path(__file__).resolve().parent

# Folder that contains train/ validation/ test/ sub-folders of PNGs
IMAGE_ROOT = PROJECT_ROOT / "audit_outputs" / "biomarker_images"

# CSV that maps images -> biomarker labels. Try these in order; inspect_data.py
# will tell you which one actually has usable label columns.
CANDIDATE_LABEL_CSVS = [
    PROJECT_ROOT / "audit_outputs" / "olives_biomarkers.csv",
    PROJECT_ROOT / "audit_outputs" / "olives_biomarker_images.csv",
    PROJECT_ROOT / "audit_outputs" / "olives_manifest.csv",
]

SPLIT_FOLDERS = {"train": "train", "val": "validation", "test": "test"}

# Where generated manifests, checkpoints, results, logs go
WORK_DIR = PROJECT_ROOT / "prototype_run"
MANIFEST_DIR = WORK_DIR / "manifests"
CHECKPOINT_DIR = WORK_DIR / "checkpoints"
RESULTS_DIR = WORK_DIR / "results"

# ---------------------------------------------------------------------------
# Label configuration
# ---------------------------------------------------------------------------
# Leave as None to let common.py auto-detect binary (0/1) biomarker columns
# from the CSV. If auto-detection picks up the wrong columns (check the
# printout from inspect_data.py), hardcode the exact column names here, e.g.:
# LABEL_COLUMNS_OVERRIDE = ["IRF", "SRF", "DRT_ME", "IR_HRF"]
LABEL_COLUMNS_OVERRIDE = [
    "Atrophy / thinning of retinal layers",
    "Disruption of EZ",
    "DRIL",
    "IR hemorrhages",
    "IR HRF",
    "Partially attached vitreous face",
    "Fully attached vitreous face",
    "Preretinal tissue/hemorrhage",
    "Vitreous debris",
    "VMT",
    "DRT/ME",
    "Fluid (IRF)",
    "Fluid (SRF)",
    "Disruption of RPE",
    "PED (serous)",
    "SHRM",
]

# Columns that should NEVER be treated as labels even if they look binary
# (id/index-like columns). Extend this if inspect_data.py auto-detects junk.
ID_LIKE_COLUMNS = {
    "patient_id", "patientid", "patient", "eye_id", "eyeid", "eye",
    "row", "row_index", "rownum", "index", "unnamed: 0", "split",
    "path", "filepath", "file_path", "filename", "image_path", "image",
}

# ---------------------------------------------------------------------------
# Image / model hyperparameters
# ---------------------------------------------------------------------------
IMAGE_SIZE = 224          # OCT scans are resized to IMAGE_SIZE x IMAGE_SIZE
BATCH_SIZE = 16
NUM_WORKERS = 2           # set to 0 on Windows if you hit multiprocessing issues
LEARNING_RATE = 1e-4
NUM_EPOCHS = 25
EARLY_STOP_PATIENCE = 5
RECON_LOSS_WEIGHT = 0.2   # weight of the U-Net reconstruction loss term
LSTM_HIDDEN_SIZE = 128
LSTM_LAYERS = 1
SEED = 42

# Backbones used for the experimental ablation runner.
ENSEMBLE_BACKBONES = ["efficientnet_b0", "resnet18", "densenet121"]

DEVICE = "cuda"
