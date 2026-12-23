"""
metrics.py
----------
Per-biomarker and macro-averaged accuracy / precision / recall / F1 / ROC-AUC
for multi-label predictions, matching the evaluation protocol from the
proposal (accuracy, precision, recall, F1-score, ROC-AUC).
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Return the expected calibration error for binary predictions."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if len(y_true) == 0:
        return float("nan")

    predictions = (y_prob >= 0.5).astype(int)
    confidence = np.where(predictions == 1, y_prob, 1.0 - y_prob)
    correctness = (predictions == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        in_bin = (confidence >= lower) & (confidence <= upper if upper == 1.0 else confidence < upper)
        if not np.any(in_bin):
            continue
        ece += in_bin.mean() * abs(correctness[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, label_names, threshold: float = 0.5) -> pd.DataFrame:
    """
    y_true, y_prob: shape (N, num_labels)
    Returns a DataFrame with one row per label plus a final 'macro_avg' row.
    """
    y_pred = (y_prob >= threshold).astype(int)
    rows = []
    for i, name in enumerate(label_names):
        yt, yp, ys = y_true[:, i], y_pred[:, i], y_prob[:, i]
        acc = accuracy_score(yt, yp)
        prec = precision_score(yt, yp, zero_division=0)
        rec = recall_score(yt, yp, zero_division=0)
        f1 = f1_score(yt, yp, zero_division=0)
        if len(np.unique(yt)) < 2:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                auc = float("nan")
        else:
            auc = roc_auc_score(yt, ys)
        rows.append({
            "label": name, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "roc_auc": auc,
            "ece": expected_calibration_error(yt, ys),
            "positive_count": int(yt.sum()), "n": len(yt),
        })

    df = pd.DataFrame(rows)
    macro = {
        "label": "MACRO_AVG",
        "accuracy": df["accuracy"].mean(),
        "precision": df["precision"].mean(),
        "recall": df["recall"].mean(),
        "f1": df["f1"].mean(),
        "roc_auc": df["roc_auc"].mean(skipna=True),
        "ece": df["ece"].mean(),
        "positive_count": df["positive_count"].sum(),
        "n": df["n"].iloc[0] if len(df) else 0,
    }
    df = pd.concat([df, pd.DataFrame([macro])], ignore_index=True)
    return df
