"""Random-forest and XGBoost baselines on handcrafted GLCM/HOG image features."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from skimage.feature import graycomatrix, graycoprops, hog

import config as config


GLCM_PROPERTIES = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")


def extract_texture_features(image_path, image_size=128):
    image = Image.open(image_path).convert("L").resize((image_size, image_size))
    pixels = np.asarray(image, dtype=np.uint8)
    quantized = (pixels // 8).astype(np.uint8)
    glcm = graycomatrix(
        quantized,
        distances=(1, 2, 4),
        angles=(0, np.pi / 4, np.pi / 2, 3 * np.pi / 4),
        levels=32,
        symmetric=True,
        normed=True,
    )
    glcm_features = [graycoprops(glcm, prop).mean() for prop in GLCM_PROPERTIES]
    hog_features = hog(
        pixels,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )
    return np.concatenate([np.asarray(glcm_features, dtype=np.float32), hog_features.astype(np.float32)])


def load_split(manifest_path):
    frame = pd.read_csv(manifest_path)
    features = np.stack([extract_texture_features(path) for path in frame["filepath"]])
    labels = frame.drop(columns=["filepath"]).to_numpy(dtype=np.int32)
    return features, labels, frame.drop(columns=["filepath"]).columns.tolist()


def _label_metrics(y_true, probabilities, label_names):
    rows = []
    predictions = (probabilities >= 0.5).astype(int)
    for index, name in enumerate(label_names):
        auc = np.nan if len(np.unique(y_true[:, index])) < 2 else roc_auc_score(y_true[:, index], probabilities[:, index])
        rows.append({
            "label": name,
            "accuracy": accuracy_score(y_true[:, index], predictions[:, index]),
            "precision": precision_score(y_true[:, index], predictions[:, index], zero_division=0),
            "recall": recall_score(y_true[:, index], predictions[:, index], zero_division=0),
            "f1": f1_score(y_true[:, index], predictions[:, index], zero_division=0),
            "roc_auc": auc,
        })
    result = pd.DataFrame(rows)
    return pd.concat([result, pd.DataFrame([{
        "label": "MACRO_AVG",
        "accuracy": result.accuracy.mean(),
        "precision": result.precision.mean(),
        "recall": result.recall.mean(),
        "f1": result.f1.mean(),
        "roc_auc": result.roc_auc.mean(),
    }])], ignore_index=True)


def run_baselines(args):
    try:
        from xgboost import XGBClassifier
    except ImportError as error:
        raise SystemExit(
            "xgboost is required for the XGB baseline. Install it with: "
            "python -m pip install xgboost"
        ) from error

    train_x, train_y, label_names = load_split(config.MANIFEST_DIR / "manifest_train.csv")
    test_x, test_y, _ = load_split(config.MANIFEST_DIR / "manifest_test.csv")
    estimators = {
        "random_forest": RandomForestClassifier(
            n_estimators=args.trees, random_state=config.SEED, n_jobs=-1, class_weight="balanced_subsample"
        ),
        "xgboost": XGBClassifier(
            n_estimators=args.trees,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=config.SEED,
            n_jobs=-1,
        ),
    }
    output_rows = []
    for name, estimator_factory in estimators.items():
        per_label_probabilities = []
        for label_index in range(train_y.shape[1]):
            estimator = estimator_factory.__class__(**estimator_factory.get_params())
            estimator.fit(train_x, train_y[:, label_index])
            per_label_probabilities.append(estimator.predict_proba(test_x)[:, 1])
        probabilities = np.stack(per_label_probabilities, axis=1)
        report = _label_metrics(test_y, probabilities, label_names)
        macro = report.loc[report.label == "MACRO_AVG"].iloc[0].to_dict()
        macro["model"] = name
        output_rows.append(macro)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(output_rows).to_csv(output_path, index=False)
    print(pd.DataFrame(output_rows).to_string(index=False))
    print(f"Saved classical baseline report to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trees", type=int, default=200)
    parser.add_argument("--output", default=str(config.RESULTS_DIR / "classical_baselines.csv"))
    run_baselines(parser.parse_args())


if __name__ == "__main__":
    main()
