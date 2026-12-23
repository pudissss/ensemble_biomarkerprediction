"""
dataset.py
----------
PyTorch Dataset/DataLoader for the manifests produced by build_manifest.py.
Images are OCT B-scans (grayscale) -> loaded as single-channel tensors.
"""
from pathlib import Path
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import config as config


class OlivesBiomarkerDataset(Dataset):
    def __init__(self, manifest_path, image_size=config.IMAGE_SIZE, augment=False):
        self.df = pd.read_csv(manifest_path)
        self.label_cols = [c for c in self.df.columns if c != "filepath"]
        if len(self.df) == 0:
            raise ValueError(f"Manifest {manifest_path} is empty -- did build_manifest.py match anything?")

        tfms = [transforms.Resize((image_size, image_size))]
        if augment:
            tfms += [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(5),
            ]
        tfms += [transforms.ToTensor(), transforms.Normalize(mean=[0.5], std=[0.5])]
        self.transform = transforms.Compose(tfms)

    def __len__(self):
        return len(self.df)

    @property
    def num_labels(self):
        return len(self.label_cols)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["filepath"]).convert("L")  # grayscale, 1 channel
        img = self.transform(img)
        labels = torch.tensor(row[self.label_cols].values.astype("float32"))
        return img, labels


def get_dataloaders(batch_size=config.BATCH_SIZE, num_workers=config.NUM_WORKERS):
    train_ds = OlivesBiomarkerDataset(config.MANIFEST_DIR / "manifest_train.csv", augment=True)
    val_ds = OlivesBiomarkerDataset(config.MANIFEST_DIR / "manifest_val.csv", augment=False)
    test_ds = OlivesBiomarkerDataset(config.MANIFEST_DIR / "manifest_test.csv", augment=False)

    assert train_ds.label_cols == val_ds.label_cols == test_ds.label_cols, (
        "Label columns differ between splits -- re-run build_manifest.py"
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, train_ds.label_cols
