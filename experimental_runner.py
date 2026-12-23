"""
Run the experimental design ablations on one fixed data split.

The cross-attention experiment is reported as unavailable when the configured
manifests contain only one image stream.

Example:
    python experimental_runner.py --backbone efficientnet_b0 --epochs 5 --members 2
"""
import argparse
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

import common as common
import config as config
from dataset import get_dataloaders
from experimental_models import EfficientNetHybridNet, ExperimentalHybridNet, TemperatureScaling
from metrics import compute_metrics


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


EXPERIMENTS = [
    ("AttentionUNet", "attention", "lstm", 1, False, "Change 1 only"),
    ("EfficientNetBiLSTM", "attention", "lstm", 1, False, "Exact EfficientNet-B0 plus Change 1 and LSTM"),
    ("EfficientNetTransformer", "attention", "transformer", 1, False,
     "Exact EfficientNet-B0 plus Changes 1 and 3"),
    ("CalibratedEfficientNetEnsemble", "attention", "transformer", None, True,
     "Changes 1, 3, 4, and exact EfficientNet-B0; Change 2 unavailable because no second modality exists"),
]


def make_model(name, segmentation, sequence, num_labels, backbone, pretrained):
    if name == "AttentionUNet":
        return ExperimentalHybridNet(num_labels=num_labels, backbone=backbone,
                                     segmentation=segmentation, sequence=sequence,
                                     pretrained=pretrained)
    return EfficientNetHybridNet(num_labels=num_labels, sequence=sequence, pretrained=pretrained)


def compute_pos_weight(train_loader, device):
    """Compute per-label pos_weight = (negative count / positive count) from the
    training manifest, so BCEWithLogitsLoss stops favoring the majority class
    (this is why accuracy looks high but precision/recall stay low)."""
    df = train_loader.dataset.df
    label_cols = train_loader.dataset.label_cols
    pos_counts = df[label_cols].sum(axis=0).to_numpy()
    total = len(df)
    neg_counts = total - pos_counts
    # avoid divide-by-zero for labels with zero positives in the training split
    pos_counts_safe = np.clip(pos_counts, 1, None)
    weights = neg_counts / pos_counts_safe
    print("Per-label pos_weight (neg/pos ratio), used to correct class imbalance:")
    for name, w, p in zip(label_cols, weights, pos_counts):
        print(f"  {name:<40s} pos={int(p):>6d}  pos_weight={w:8.2f}")
    return torch.tensor(weights, dtype=torch.float32, device=device)


@torch.no_grad()
def collect_logits(model, loader, device, desc="eval"):
    model.eval()
    logits_list, labels_list = [], []
    for images, labels in tqdm(loader, desc=desc, leave=False):
        logits, _ = model(images.to(device))
        logits_list.append(logits.cpu())
        labels_list.append(labels)
    return torch.cat(logits_list), torch.cat(labels_list)


def train_member(model, train_loader, val_loader, label_cols, device, epochs, lr, pos_weight, member_tag=""):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    cls_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    recon_criterion = nn.MSELoss()
    best_f1 = -1.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        n_batches = len(train_loader)
        progress = tqdm(
            train_loader,
            desc=f"{member_tag} epoch {epoch + 1}/{epochs}",
            unit="batch",
        )
        for step, (images, labels) in enumerate(progress, start=1):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits, reconstruction = model(images)
            loss = cls_criterion(logits, labels) + config.RECON_LOSS_WEIGHT * recon_criterion(reconstruction, images)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            progress.set_postfix(loss=f"{running_loss / step:.4f}")

        val_logits, val_labels = collect_logits(model, val_loader, device, desc=f"{member_tag} val")
        val_report = compute_metrics(val_labels.numpy(), torch.sigmoid(val_logits).numpy(), label_cols)
        val_f1 = val_report.loc[val_report["label"] == "MACRO_AVG", "f1"].item()
        print(f"{member_tag} epoch {epoch + 1}/{epochs} done -- "
              f"train_loss={running_loss / n_batches:.4f}  val_macro_f1={val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_f1


def evaluate_experiment(name, segmentation, sequence, members, calibrate, note,
                        train_loader, selection_loader, calibration_loader, test_loader,
                        label_cols, args, device, pos_weight):
    members = args.members if members is None else members
    val_logits, test_logits = [], []
    true_labels = None

    for member_index in range(members):
        common.set_seed(config.SEED + member_index)
        member_tag = f"[{name} member {member_index + 1}/{members}]"
        model = make_model(
            name,
            segmentation,
            sequence,
            len(label_cols),
            args.backbone,
            pretrained=not args.no_pretrained,
        ).to(device)
        model, val_f1 = train_member(
            model, train_loader, selection_loader, label_cols, device,
            args.epochs, args.lr, pos_weight, member_tag=member_tag,
        )
        config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        checkpoint_path = config.CHECKPOINT_DIR / (
            f"{name}_{args.backbone}_member_{member_index + 1}.pt"
        )
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "val_macro_f1": val_f1,
                "epoch": args.epochs,
                "model_name": name,
                "backbone": args.backbone,
                "sequence": sequence,
                "num_labels": len(label_cols),
            },
            checkpoint_path,
        )
        print(f"Saved checkpoint to {checkpoint_path}")
        member_val, val_labels = collect_logits(model, calibration_loader, device, desc=f"{member_tag} calib")
        member_test, true_labels = collect_logits(model, test_loader, device, desc=f"{member_tag} test")
        val_logits.append(member_val)
        test_logits.append(member_test)

    val_logits = torch.stack(val_logits)
    test_logits = torch.stack(test_logits)
    if calibrate:
        calibrator = TemperatureScaling().to(device)
        calibrator.fit(val_logits.to(device), val_labels.to(device))
        probabilities = torch.sigmoid(calibrator(test_logits.to(device))).detach().cpu().numpy()
        confidence = 1.0 - torch.sigmoid(test_logits).std(dim=0, unbiased=False).numpy()
        note = f"{note}; fitted temperature={calibrator.temperature.item():.4f}"
    else:
        probabilities = torch.sigmoid(test_logits).mean(dim=0).numpy()
        confidence = np.maximum(probabilities, 1.0 - probabilities)

    report = compute_metrics(true_labels.numpy(), probabilities, label_cols)
    macro = report.loc[report["label"] == "MACRO_AVG"].iloc[0]
    return {
        "experiment": name,
        "status": "evaluated",
        "Accuracy": macro["accuracy"],
        "Precision": macro["precision"],
        "Recall": macro["recall"],
        "F1": macro["f1"],
        "ROC-AUC": macro["roc_auc"],
        "ECE": macro["ece"],
        "mean_confidence": float(confidence.mean()),
        "notes": note,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="efficientnet_b0", choices=["efficientnet_b0", "resnet18", "densenet121"])
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--members", type=int, default=3, help="Deep-ensemble members (3-5) for the final calibrated row")
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--output", type=str, default=str(config.RESULTS_DIR / "ablation_results.csv"))
    args = parser.parse_args()

    if not 3 <= args.members <= 5:
        raise SystemExit("--members must be between 3 and 5")
    common.set_seed()
    device = get_device()
    train_loader, val_loader, test_loader, label_cols = get_dataloaders()
    calibration_size = max(1, int(len(val_loader.dataset) * 0.2))
    generator = np.random.default_rng(config.SEED)
    indices = generator.permutation(len(val_loader.dataset))
    calibration_indices = indices[:calibration_size].tolist()
    selection_indices = indices[calibration_size:].tolist()
    selection_loader = DataLoader(
        Subset(val_loader.dataset, selection_indices), batch_size=val_loader.batch_size,
        shuffle=False, num_workers=config.NUM_WORKERS,
    )
    calibration_loader = DataLoader(
        Subset(val_loader.dataset, calibration_indices), batch_size=val_loader.batch_size,
        shuffle=False, num_workers=config.NUM_WORKERS,
    )
    print(f"Using device: {device}; fixed split sizes: "
          f"{len(train_loader.dataset)}/{len(selection_loader.dataset)}/"
          f"{len(calibration_loader.dataset)}/{len(test_loader.dataset)}")

    pos_weight = compute_pos_weight(train_loader, device)

    rows = []
    for name, segmentation, sequence, members, calibrate, note in EXPERIMENTS:
        print(f"\n{'=' * 60}\nRunning {name}...\n{'=' * 60}")
        rows.append(evaluate_experiment(
            name, segmentation, sequence, members, calibrate, note,
            train_loader, selection_loader, calibration_loader, test_loader,
            label_cols, args, device, pos_weight,
        ))

    rows.append({
        "experiment": "cross_attention_fusion",
        "status": "unavailable",
        "Accuracy": np.nan,
        "Precision": np.nan,
        "Recall": np.nan,
        "F1": np.nan,
        "ROC-AUC": np.nan,
        "ECE": np.nan,
        "mean_confidence": np.nan,
        "notes": "Not run: audit_outputs contains one grayscale OCT image stream and no aligned second modality.",
    })
    output = pd.DataFrame(rows)
    output_path = config.PROJECT_ROOT / args.output if not args.output.startswith(("/", "\\")) else args.output
    output_path = pd.io.common.stringify_path(output_path)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"\nSaved ablation results to {output_path}")
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()