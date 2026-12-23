# OLIVES preprocessing and audit

Run the audit from the project root with the existing project interpreter:

```powershell
.\venv\Scripts\python.exe .\olives_audit.py
```

To export the images associated with complete biomarker annotations:

```powershell
.\venv\Scripts\python.exe .\olives_audit.py --export-biomarker-images
```

The command reads only the 38 Arrow shards under `downloads/huggingface_cache`.
It does not download data, create an environment, or contact Hugging Face.
It writes:

- `audit_outputs/olives_audit.json`: schema, image quality, missingness, label balance, and split summary.
- `audit_outputs/olives_manifest.csv`: one row per image with patient ID, eye ID, label, image properties, quality flags, and split.
- `audit_outputs/olives_biomarkers.csv`: only patient/eye identifiers, disease label, split, and the 16 ocular biomarker fields.
- `audit_outputs/biomarker_images/<split>/`: original grayscale PNGs for rows with all 16 ocular biomarkers.
- `audit_outputs/olives_biomarker_images.csv`: one link row for every exported biomarker image.

Splits are deterministic for a given `--seed` and are assigned at `Patient_ID` level.
No patient can occur in more than one split. The current cache audit found 78,822
rows, 87 patients, 96 eyes, `504x496` grayscale images, no image decode failures,
and no patients with conflicting disease labels.

The biomarker columns are frequently missing in this dataset. The audit records
missingness per column; it does not impute or silently discard those values.
`preprocess_image` in `olives_audit.py` only provides deterministic RGB conversion
and optional resizing for a later model-input pipeline. U-Net, CNN, LSTM, ensemble,
and diabetes prediction logic are intentionally out of scope here.