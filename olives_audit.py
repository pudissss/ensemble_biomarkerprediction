"""Patient-aware audit and manifest builder for the locally cached OLIVES data.

This module deliberately reads cached Arrow shards directly. It does not contact
Hugging Face and it does not implement any model stage.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datasets import Dataset, concatenate_datasets
from PIL import Image


EXPECTED_COLUMNS = [
    "Image",
    "Scan (n/49)",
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
    "Eye_ID",
    "BCVA",
    "CST",
    "Patient_ID",
    "Disease Label",
]

BIOMARKER_COLUMNS = [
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


def find_arrow_shards(cache_root: Path) -> list[Path]:
    """Find exactly the cached train shards and fail on an incomplete cache."""
    shards = sorted(
        cache_root.glob(
            "datasets/gOLIVES___olives_dataset/disease_classification/0.0.0/*/"
            "olives_dataset-train-*-of-00038.arrow"
        )
    )
    expected = [f"olives_dataset-train-{index:05d}-of-00038.arrow" for index in range(38)]
    actual = [path.name for path in shards]
    missing = sorted(set(expected) - set(actual))
    if missing or len(actual) != len(set(actual)) or len(shards) != 38:
        raise FileNotFoundError(f"Expected 38 cached shards; missing or invalid: {missing}")
    return shards


def load_cached_dataset(cache_root: Path) -> Dataset:
    """Load the local Arrow cache without invoking dataset or Hub resolution."""
    shards = find_arrow_shards(cache_root)
    dataset = concatenate_datasets([Dataset.from_file(str(shard)) for shard in shards])
    missing_columns = [column for column in EXPECTED_COLUMNS if column not in dataset.column_names]
    if missing_columns:
        raise ValueError(f"Dataset schema is missing columns: {missing_columns}")
    return dataset


def preprocess_image(image: Image.Image, image_size: tuple[int, int] | None = None) -> Image.Image:
    """Return a deterministic RGB image for a future model input pipeline."""
    image = image.convert("RGB")
    if image_size is not None:
        image = image.resize(image_size, Image.Resampling.BILINEAR)
    return image


def is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def inspect_row(row_index: int, row: dict[str, Any]) -> dict[str, Any]:
    image = row["Image"]
    image_error = ""
    width = height = channels = None
    mode = ""
    try:
        width, height = image.size
        mode = image.mode
        channels = len(image.getbands())
        if width <= 0 or height <= 0:
            image_error = "non_positive_dimensions"
    except Exception as error:  # pragma: no cover - protects a long audit run
        image_error = f"decode_error:{type(error).__name__}"

    metadata_missing = [
        column for column in EXPECTED_COLUMNS if column != "Image" and not is_finite_number(row[column])
    ]
    return {
        "row_index": row_index,
        "patient_id": int(row["Patient_ID"]) if is_finite_number(row["Patient_ID"]) else "",
        "eye_id": row["Eye_ID"] if is_finite_number(row["Eye_ID"]) else "",
        "disease_label": row["Disease Label"] if is_finite_number(row["Disease Label"]) else "",
        "image_width": width or "",
        "image_height": height or "",
        "image_mode": mode,
        "image_channels": channels or "",
        "image_error": image_error,
        "metadata_missing": ";".join(metadata_missing),
    }


def assign_patient_splits(
    records: list[dict[str, Any]], seed: int, proportions: tuple[float, float, float]
) -> tuple[dict[int, str], list[int]]:
    """Assign whole patients to train/validation/test with deterministic label strata."""
    patients: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record["patient_id"] != "":
            patients[record["patient_id"]].append(record)

    patient_labels: dict[int, Any] = {}
    conflicting: list[int] = []
    for patient_id, patient_records in patients.items():
        labels = {record["disease_label"] for record in patient_records if record["disease_label"] != ""}
        if len(labels) > 1:
            conflicting.append(patient_id)
        patient_labels[patient_id] = sorted(labels, key=str)[0] if labels else "missing"

    by_label: dict[Any, list[int]] = defaultdict(list)
    for patient_id, label in patient_labels.items():
        by_label[label].append(patient_id)

    rng = random.Random(seed)
    assignments: dict[int, str] = {}
    split_names = ("train", "validation", "test")
    for label, patient_ids in sorted(by_label.items(), key=lambda item: str(item[0])):
        rng.shuffle(patient_ids)
        total = len(patient_ids)
        train_end = round(total * proportions[0])
        validation_end = train_end + round(total * proportions[1])
        for index, patient_id in enumerate(patient_ids):
            split = "test" if index >= validation_end else "validation" if index >= train_end else "train"
            assignments[patient_id] = split
    return assignments, sorted(conflicting)


def build_audit(cache_root: Path, output_dir: Path, seed: int) -> dict[str, Any]:
    dataset = load_cached_dataset(cache_root)
    records = [inspect_row(index, row) for index, row in enumerate(dataset)]
    patient_splits, conflicting_patients = assign_patient_splits(records, seed, (0.70, 0.15, 0.15))

    for record in records:
        record["split"] = patient_splits.get(record["patient_id"], "unassigned")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "olives_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    biomarker_path = output_dir / "olives_biomarkers.csv"
    biomarker_fields = ["row_index", "patient_id", "eye_id", "disease_label", "split"] + BIOMARKER_COLUMNS
    with biomarker_path.open("w", newline="", encoding="utf-8") as biomarker_file:
        writer = csv.DictWriter(biomarker_file, fieldnames=biomarker_fields)
        writer.writeheader()
        for row_index, row in enumerate(dataset):
            record = {
                "row_index": row_index,
                "patient_id": row["Patient_ID"] if is_finite_number(row["Patient_ID"]) else "",
                "eye_id": row["Eye_ID"] if is_finite_number(row["Eye_ID"]) else "",
                "disease_label": row["Disease Label"] if is_finite_number(row["Disease Label"]) else "",
                "split": patient_splits.get(
                    int(row["Patient_ID"]) if is_finite_number(row["Patient_ID"]) else "", "unassigned"
                ),
            }
            record.update({column: row[column] if is_finite_number(row[column]) else "" for column in BIOMARKER_COLUMNS})
            writer.writerow(record)

    split_rows = Counter(record["split"] for record in records)
    split_patients = Counter(patient_splits.values())
    labels = Counter(str(record["disease_label"]) for record in records)
    labels_by_split = Counter(
        (record["split"], str(record["disease_label"])) for record in records
    )
    missing_by_column = Counter(
        column
        for record in records
        for column in record["metadata_missing"].split(";")
        if column
    )
    dimensions = Counter((record["image_width"], record["image_height"]) for record in records)
    audit = {
        "dataset": "gOLIVES/OLIVES_Dataset",
        "config": "disease_classification",
        "source": "local Arrow cache",
        "cache_root": str(cache_root.resolve()),
        "shard_count": len(find_arrow_shards(cache_root)),
        "row_count": len(records),
        "patient_count": len(patient_splits),
        "unique_eye_count": len({record["eye_id"] for record in records if record["eye_id"] != ""}),
        "expected_columns": EXPECTED_COLUMNS,
        "seed": seed,
        "split_proportions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "rows_by_split": dict(split_rows),
        "patients_by_split": dict(split_patients),
        "labels_by_row": dict(labels),
        "labels_by_split": {
            f"{split}/{label}": count
            for (split, label), count in sorted(labels_by_split.items())
        },
        "missing_values_by_column": dict(missing_by_column),
        "biomarker_fields": BIOMARKER_COLUMNS,
        "rows_with_any_biomarker": sum(
            any(is_finite_number(dataset[index][column]) for column in BIOMARKER_COLUMNS)
            for index in range(len(dataset))
        ),
        "rows_with_complete_biomarkers": sum(
            all(is_finite_number(dataset[index][column]) for column in BIOMARKER_COLUMNS)
            for index in range(len(dataset))
        ),
        "rows_with_no_biomarkers": sum(
            not any(is_finite_number(dataset[index][column]) for column in BIOMARKER_COLUMNS)
            for index in range(len(dataset))
        ),
        "image_dimensions": {f"{width}x{height}": count for (width, height), count in dimensions.items()},
        "missing_image_rows": sum(bool(record["image_error"]) for record in records),
        "missing_metadata_rows": sum(bool(record["metadata_missing"]) for record in records),
        "patients_with_conflicting_labels": conflicting_patients,
        "manifest": str(manifest_path.resolve()),
        "biomarker_manifest": str(biomarker_path.resolve()),
    }
    (output_dir / "olives_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def export_biomarker_images(dataset: Dataset, output_dir: Path, records: list[dict[str, Any]]) -> int:
    """Export only rows with all ocular biomarkers and return the exported count."""
    image_root = output_dir / "biomarker_images"
    image_manifest_path = output_dir / "olives_biomarker_images.csv"
    exported = 0
    with image_manifest_path.open("w", newline="", encoding="utf-8") as image_manifest_file:
        fields = ["row_index", "patient_id", "eye_id", "disease_label", "split", "image_path"]
        writer = csv.DictWriter(image_manifest_file, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row_index = record["row_index"]
            row = dataset[row_index]
            if not all(is_finite_number(row[column]) for column in BIOMARKER_COLUMNS):
                continue
            split = record["split"]
            filename = f"patient_{record['patient_id']}_eye_{record['eye_id']}_row_{row_index:05d}.png"
            image_path = image_root / split / filename
            image_path.parent.mkdir(parents=True, exist_ok=True)
            row["Image"].save(image_path, format="PNG")
            writer.writerow(
                {
                    "row_index": row_index,
                    "patient_id": record["patient_id"],
                    "eye_id": record["eye_id"],
                    "disease_label": record["disease_label"],
                    "split": split,
                    "image_path": str(image_path.resolve()),
                }
            )
            exported += 1
    return exported


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=Path("downloads/huggingface_cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("audit_outputs"))
    parser.add_argument("--seed", type=int, default=20260827)
    parser.add_argument(
        "--export-biomarker-images",
        action="store_true",
        help="Export complete-biomarker images into output_dir/biomarker_images.",
    )
    args = parser.parse_args()
    audit = build_audit(args.cache_root, args.output_dir, args.seed)
    if args.export_biomarker_images:
        dataset = load_cached_dataset(args.cache_root)
        records = [inspect_row(index, row) for index, row in enumerate(dataset)]
        patient_splits, _ = assign_patient_splits(records, args.seed, (0.70, 0.15, 0.15))
        for record in records:
            record["split"] = patient_splits.get(record["patient_id"], "unassigned")
        exported = export_biomarker_images(dataset, args.output_dir, records)
        print(f"Exported {exported} complete-biomarker images")
    print(json.dumps({key: value for key, value in audit.items() if key not in {"expected_columns", "manifest"}}, indent=2))


if __name__ == "__main__":
    main()