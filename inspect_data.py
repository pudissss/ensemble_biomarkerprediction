"""
inspect_data.py
----------------
RUN THIS FIRST. It does not train anything -- it only looks at your CSV and
your image folders and reports what it finds, so you can confirm (or fix)
the auto-detected columns in config.py before anything else touches the data.

Usage:
    python inspect_data.py
"""
from pathlib import Path
import pandas as pd

import config as config
import common as common


def main():
    print("=" * 70)
    print("1. IMAGE FOLDERS")
    print("=" * 70)
    for split_key, folder_name in config.SPLIT_FOLDERS.items():
        folder = config.IMAGE_ROOT / folder_name
        if not folder.exists():
            print(f"  [MISSING] {folder}")
            continue
        files = list(folder.glob("*.png")) + list(folder.glob("*.jpg")) + list(folder.glob("*.jpeg"))
        print(f"  {split_key:5s} -> {folder}  ({len(files)} images)")
        if files:
            sample = files[0].name
            parsed = common.parse_filename(sample)
            print(f"          sample file: {sample}")
            print(f"          parsed (patient, eye, row): {parsed}")

    print()
    print("=" * 70)
    print("2. LABEL CSV")
    print("=" * 70)
    csv_path, df = common.find_csv_with_labels(config.CANDIDATE_LABEL_CSVS)
    print(f"  Using: {csv_path}")
    print(f"  Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print()
    print("  Columns and dtypes:")
    for col in df.columns:
        n_unique = df[col].nunique(dropna=True)
        sample_vals = df[col].dropna().unique()[:5].tolist()
        print(f"    {col!r:35s} dtype={str(df[col].dtype):10s} n_unique={n_unique:6d} sample={sample_vals}")

    print()
    id_cols = common.find_id_columns(df)
    print("  Auto-detected ID / structural columns:")
    for k, v in id_cols.items():
        print(f"    {k:12s} -> column {v!r}")
    if "path" not in id_cols:
        print("    (no explicit filename/path column found -- will rebuild the filename")
        print("     from patient/eye/row when building the manifest)")

    print()
    label_cols = common.find_label_columns(df, id_cols)
    print(f"  Auto-detected LABEL columns ({len(label_cols)}):")
    for c in label_cols:
        vc = df[c].value_counts(dropna=True).to_dict()
        print(f"    {c!r:30s} value_counts={vc}")

    print()
    print("=" * 70)
    print("CHECK THIS:")
    print("  - Do the label columns above actually look like the 16 OLIVES")
    print("    biomarkers (e.g. IRF, SRF, DRT, IR HRF, etc.), NOT ids or scores?")
    print("  - If wrong/incomplete, open config.py and set LABEL_COLUMNS_OVERRIDE")
    print("    to the exact column names, then re-run this script to confirm.")
    print("=" * 70)

    if not label_cols:
        print("\n  WARNING: no label columns were auto-detected. You MUST set")
        print("  LABEL_COLUMNS_OVERRIDE in config.py before continuing.")


if __name__ == "__main__":
    main()
