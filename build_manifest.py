"""
build_manifest.py
------------------
Matches every image actually present on disk (train/validation/test folders)
to its labels in the CSV, and writes clean manifest files:

    prototype_run/manifests/manifest_train.csv
    prototype_run/manifests/manifest_val.csv
    prototype_run/manifests/manifest_test.csv

Each manifest has columns: filepath, <label_1>, <label_2>, ... <label_k>

Run inspect_data.py first and fix config.LABEL_COLUMNS_OVERRIDE if needed,
then run this. It prints how many images matched vs. how many rows in the
CSV / files on disk had no match, so you can see the data quality up front.

Usage:
    python build_manifest.py
"""
import pandas as pd

import config as config
import common as common


def build_lookup(df, id_cols, label_cols):
    """Build a dict keyed by (patient, eye, row) -> label vector, using
    whichever id columns are available. Falls back to filename-based lookup
    if a path/filename column exists."""
    lookup_by_key = {}
    lookup_by_filename = {}

    row_column = id_cols.get("row", id_cols.get("row_index"))
    has_pk = row_column is not None and {"patient_id", "eye_id"}.issubset(id_cols.keys())
    for _, row in df.iterrows():
        labels = row[label_cols].fillna(0).astype(int).tolist()
        if has_pk:
            key = (
                common.normalize_identifier(row[id_cols["patient_id"]]),
                common.normalize_identifier(row[id_cols["eye_id"]]),
                common.normalize_identifier(row[row_column]),
            )
            lookup_by_key[key] = labels
        if "path" in id_cols:
            fname = str(row[id_cols["path"]]).strip()
            fname_only = fname.split("/")[-1].split("\\")[-1]
            lookup_by_filename[fname_only] = labels
    return lookup_by_key, lookup_by_filename


def main():
    csv_path, df = common.find_csv_with_labels(config.CANDIDATE_LABEL_CSVS)
    id_cols = common.find_id_columns(df)
    label_cols = common.find_label_columns(df, id_cols)
    if not label_cols:
        raise SystemExit(
            "No label columns detected/configured. Run inspect_data.py and set "
            "config.LABEL_COLUMNS_OVERRIDE first."
        )
    print(f"Using CSV: {csv_path}")
    print(f"Using {len(label_cols)} label columns: {label_cols}")

    lookup_by_key, lookup_by_filename = build_lookup(df, id_cols, label_cols)

    config.MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    for split_key, folder_name in config.SPLIT_FOLDERS.items():
        folder = config.IMAGE_ROOT / folder_name
        if not folder.exists():
            print(f"[skip] {folder} does not exist")
            continue

        files = sorted(
            list(folder.glob("*.png")) + list(folder.glob("*.jpg")) + list(folder.glob("*.jpeg"))
        )
        rows = []
        n_matched, n_unmatched = 0, 0
        for f in files:
            matched_labels = None
            # try filename-exact match first
            if f.name in lookup_by_filename:
                matched_labels = lookup_by_filename[f.name]
            else:
                parsed = common.parse_filename(f.name)
                if parsed is not None:
                    key = tuple(common.normalize_identifier(x) for x in parsed)
                    matched_labels = lookup_by_key.get(key)
            if matched_labels is None:
                n_unmatched += 1
                continue
            n_matched += 1
            rows.append([str(f.resolve())] + matched_labels)

        out_df = pd.DataFrame(rows, columns=["filepath"] + label_cols)
        out_path = config.MANIFEST_DIR / f"manifest_{split_key}.csv"
        out_df.to_csv(out_path, index=False)
        print(
            f"[{split_key:5s}] {len(files)} files on disk -> "
            f"{n_matched} matched, {n_unmatched} unmatched -> wrote {out_path}"
        )
        if n_unmatched > 0 and n_matched == 0:
            print(
                "  ALL files failed to match. This almost always means the "
                "id columns detected in inspect_data.py are wrong -- check "
                "config.ID_LIKE_COLUMNS / LABEL_COLUMNS_OVERRIDE."
            )


if __name__ == "__main__":
    main()
