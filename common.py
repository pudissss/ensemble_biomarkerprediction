"""
common.py
---------
Shared helpers used by inspect_data.py, build_manifest.py and dataset.py:
  - parsing patient/eye/row out of filenames like patient_57_eye_57.0_row_19287.png
  - auto-detecting which CSV columns are binary biomarker labels
  - reproducibility helper
"""
import re
import random
import math
import numpy as np
import pandas as pd

import config as config

FILENAME_RE = re.compile(
    r"patient[_-]?(?P<patient>[\w.]+?)_eye[_-]?(?P<eye>[\w.]+?)_row[_-]?(?P<row>\d+)",
    re.IGNORECASE,
)


def parse_filename(name: str):
    """Extract (patient, eye, row) strings from a filename. Returns None if it
    doesn't match the expected pattern."""
    m = FILENAME_RE.search(name)
    if not m:
        return None
    return m.group("patient"), m.group("eye"), m.group("row")


def normalize_identifier(value) -> str:
    """Normalize numeric IDs consistently across pandas rows and filenames."""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    if not math.isfinite(number):
        return ""
    return str(int(number)) if number.is_integer() else text


def normalize_col(col: str) -> str:
    return str(col).strip().lower().replace(" ", "_")


def find_csv_with_labels(candidate_paths):
    """Try each candidate CSV path and return the first one that loads and
    that isn't obviously empty. Does NOT judge label quality -- that's done
    by find_label_columns."""
    for p in candidate_paths:
        if p.exists():
            try:
                df = pd.read_csv(p)
                if len(df) > 0:
                    return p, df
            except Exception:
                continue
    raise FileNotFoundError(
        f"None of the candidate CSVs could be read: {[str(p) for p in candidate_paths]}\n"
        "Edit config.CANDIDATE_LABEL_CSVS to point at your actual labels file."
    )


def find_id_columns(df: pd.DataFrame):
    """Return the actual (case-preserved) column names that look like
    patient / eye / row / split / filename identifiers."""
    found = {}
    for col in df.columns:
        norm = normalize_col(col)
        if norm in config.ID_LIKE_COLUMNS:
            found[norm] = col
        # loose matches too (e.g. 'Patient_ID', 'eye', 'Row_Index')
        elif "patient" in norm and "patient_id" not in found:
            found.setdefault("patient_id", col)
        elif norm.startswith("eye") and "eye_id" not in found:
            found.setdefault("eye_id", col)
        elif norm.startswith("row") and "row" not in found:
            found.setdefault("row", col)
        elif norm in {"split", "set", "subset"}:
            found.setdefault("split", col)
        elif any(k in norm for k in ["filename", "file_path", "filepath", "image_path", "path"]):
            found.setdefault("path", col)
    return found


def find_label_columns(df: pd.DataFrame, id_cols):
    """Auto-detect binary (0/1, possibly with NaN) columns that are not
    id-like -- these are treated as biomarker label columns."""
    if config.LABEL_COLUMNS_OVERRIDE:
        missing = [c for c in config.LABEL_COLUMNS_OVERRIDE if c not in df.columns]
        if missing:
            raise ValueError(f"LABEL_COLUMNS_OVERRIDE has columns not in the CSV: {missing}")
        return list(config.LABEL_COLUMNS_OVERRIDE)

    exclude = set(id_cols.values())
    label_cols = []
    for col in df.columns:
        if col in exclude:
            continue
        norm = normalize_col(col)
        if norm in config.ID_LIKE_COLUMNS:
            continue
        series = df[col]
        if not pd.api.types.is_numeric_dtype(series):
            continue
        uniq = set(series.dropna().unique().tolist())
        if uniq and uniq.issubset({0, 1, 0.0, 1.0}):
            label_cols.append(col)
    return label_cols


def set_seed(seed: int = None):
    seed = seed if seed is not None else config.SEED
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
