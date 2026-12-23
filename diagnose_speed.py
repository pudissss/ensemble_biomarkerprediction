"""
Training speed diagnostic tool.

Run this BEFORE assuming Attention U-Net itself is slow. It isolates which
stage is actually the bottleneck: GPU availability, DataLoader/CPU preprocessing,
forward pass, backward pass, or batch size underutilization.

Usage:
    python diagnose_training_speed.py

Edit the CONFIG section below to point at your real dataset/model if you want
an exact measurement. It will fall back to synthetic data + a dummy Attention
U-Net if it can't import your project's dataset.py / models.py, so it still
runs and gives useful numbers even with zero setup.
"""

import time
import statistics
import sys

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ============================================================
# CONFIG — edit these to match your real setup where possible
# ============================================================
IMG_SIZE = 256          # try 256 first even if you train at 512+, to compare
BATCH_SIZE = 8
NUM_WORKERS_OPTIONS = [0, 2, 4, 8]   # will benchmark each
N_WARMUP_BATCHES = 3
N_TIMED_BATCHES = 10
USE_REAL_PROJECT_MODULES = True      # set False to force synthetic-only test


# ============================================================
# STEP 0 — GPU check
# ============================================================
def check_gpu():
    print("=" * 60)
    print("STEP 0: GPU / CUDA check")
    print("=" * 60)
    available = torch.cuda.is_available()
    print(f"torch.cuda.is_available(): {available}")
    if available:
        print(f"Device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version (torch built with): {torch.version.cuda}")
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"Total GPU memory: {total_mem:.1f} GB")
    else:
        print("!! NO GPU DETECTED. If you expected a GPU, this alone explains")
        print("   'eternal' epoch times. On Colab: Runtime > Change runtime type > GPU.")
        print("   Locally: check `nvidia-smi` and your torch/CUDA install match.")
    print()
    return available


# ============================================================
# STEP 1 — try to import the real project; else build a synthetic stand-in
# ============================================================
def get_model_and_dataset(device):
    print("=" * 60)
    print("STEP 1: Loading model + dataset")
    print("=" * 60)

    model = None
    dataset = None

    if USE_REAL_PROJECT_MODULES:
        try:
            sys.path.insert(0, ".")
            import models as user_models      # noqa
            import dataset as user_dataset    # noqa

            # Try common naming patterns; adjust to your actual class/function names
            for name in ["AttentionUNet", "attention_unet", "get_attention_unet"]:
                if hasattr(user_models, name):
                    obj = getattr(user_models, name)
                    model = obj() if callable(obj) else obj
                    print(f"Loaded real model: models.{name}")
                    break

            for name in ["get_dataloader", "OlivesDataset", "get_dataset"]:
                if hasattr(user_dataset, name):
                    print(f"Found dataset helper: dataset.{name} "
                          f"(not auto-wired — edit this script to call it directly "
                          f"with your real args if you want exact numbers)")
                    break

        except Exception as e:
            print(f"Could not import real project modules ({e}).")
            print("Falling back to synthetic benchmark — still useful for isolating "
                  "GPU vs CPU vs architecture bottlenecks.")

    if model is None:
        print("Using a synthetic Attention-U-Net-shaped model (same depth/attention "
              "pattern, dummy weights) so timings are architecturally representative.")
        model = SyntheticAttentionUNet()

    if dataset is None:
        print(f"Using synthetic dataset: {IMG_SIZE}x{IMG_SIZE} random images, "
              f"with a CPU-side fake-preprocessing delay to simulate CLAHE/denoise.")
        dataset = SyntheticImageDataset(n=200, img_size=IMG_SIZE, simulate_cpu_work=True)

    print()
    return model.to(device), dataset


class SyntheticImageDataset(Dataset):
    """Stands in for your real dataset.py. simulate_cpu_work=True adds a small
    busy-loop to mimic CLAHE/denoise/augmentation happening in __getitem__,
    which is a very common hidden bottleneck."""

    def __init__(self, n, img_size, simulate_cpu_work=False):
        self.n = n
        self.img_size = img_size
        self.simulate_cpu_work = simulate_cpu_work

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        if self.simulate_cpu_work:
            # crude stand-in for CLAHE + denoise + resize done live per-sample
            x = 0
            for _ in range(200_000):
                x += 1
        img = torch.randn(3, self.img_size, self.img_size)
        mask = torch.randint(0, 2, (1, self.img_size, self.img_size)).float()
        return img, mask


class AttentionGate(nn.Module):
    """Minimal attention gate, same shape of computation as Oktay et al."""

    def __init__(self, ch):
        super().__init__()
        self.theta = nn.Conv2d(ch, ch // 2, 1)
        self.phi = nn.Conv2d(ch, ch // 2, 1)
        self.psi = nn.Conv2d(ch // 2, 1, 1)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, g):
        theta_x = self.theta(x)
        phi_g = self.phi(g)
        f = self.relu(theta_x + phi_g)
        alpha = self.sigmoid(self.psi(f))
        return x * alpha


class SyntheticAttentionUNet(nn.Module):
    """Architecturally representative (conv blocks + attention gates at skip
    connections) so timing behaves like the real thing, without needing your
    actual implementation."""

    def __init__(self, in_ch=3, base=32):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, base, 3, padding=1), nn.ReLU(),
                                   nn.Conv2d(base, base, 3, padding=1), nn.ReLU())
        self.enc2 = nn.Sequential(nn.Conv2d(base, base * 2, 3, padding=1), nn.ReLU(),
                                   nn.Conv2d(base * 2, base * 2, 3, padding=1), nn.ReLU())
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.att = AttentionGate(base)
        self.reduce = nn.Conv2d(base * 2, base, 1)
        self.dec1 = nn.Sequential(nn.Conv2d(base * 2, base, 3, padding=1), nn.ReLU())
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        g = self.reduce(self.up(e2))
        attended = self.att(e1, g)
        d1 = self.dec1(torch.cat([attended, g], dim=1))
        return self.out(d1)


# ============================================================
# STEP 2 — DataLoader benchmark across num_workers
# ============================================================
def benchmark_dataloader(dataset):
    print("=" * 60)
    print("STEP 2: DataLoader throughput vs num_workers")
    print("=" * 60)
    for nw in NUM_WORKERS_OPTIONS:
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=nw,
                             pin_memory=True, persistent_workers=(nw > 0))
        it = iter(loader)
        for _ in range(min(N_WARMUP_BATCHES, len(loader))):
            next(it)

        times = []
        it = iter(loader)
        for _ in range(min(N_TIMED_BATCHES, len(loader))):
            t0 = time.time()
            next(it)
            times.append(time.time() - t0)
        avg = statistics.mean(times) if times else float("nan")
        print(f"num_workers={nw:>2}  ->  avg batch load time: {avg*1000:.1f} ms")
    print()
    print("If higher num_workers doesn't help much, your bottleneck is GPU compute, "
          "not data loading (skip to Step 3/4). If it helps a lot, raise num_workers "
          "in your real train.py and/or precompute preprocessing offline.\n")


# ============================================================
# STEP 3 — forward/backward timing, fp32 vs mixed precision
# ============================================================
def benchmark_model(model, dataset, device):
    print("=" * 60)
    print("STEP 3: Forward/backward timing (fp32 vs mixed precision)")
    print("=" * 60)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=2, pin_memory=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    def run(use_amp):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp and device.type == "cuda")
        it = iter(loader)
        fwd_times, bwd_times = [], []
        for i in range(N_WARMUP_BATCHES + N_TIMED_BATCHES):
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(loader)
                x, y = next(it)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            optimizer.zero_grad()
            t0 = time.time()
            with torch.cuda.amp.autocast(enabled=use_amp and device.type == "cuda"):
                out = model(x)
                loss = criterion(out, y)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.time()

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.time()

            if i >= N_WARMUP_BATCHES:
                fwd_times.append(t1 - t0)
                bwd_times.append(t2 - t1)

        return statistics.mean(fwd_times), statistics.mean(bwd_times)

    fwd_fp32, bwd_fp32 = run(use_amp=False)
    print(f"FP32          -> forward: {fwd_fp32*1000:.1f} ms | backward: {bwd_fp32*1000:.1f} ms "
          f"| total/batch: {(fwd_fp32+bwd_fp32)*1000:.1f} ms")

    if device.type == "cuda":
        fwd_amp, bwd_amp = run(use_amp=True)
        print(f"Mixed precision -> forward: {fwd_amp*1000:.1f} ms | backward: {bwd_amp*1000:.1f} ms "
              f"| total/batch: {(fwd_amp+bwd_amp)*1000:.1f} ms")
        speedup = (fwd_fp32 + bwd_fp32) / max(fwd_amp + bwd_amp, 1e-9)
        print(f"Mixed precision speedup: {speedup:.2f}x")
    else:
        print("Mixed precision test skipped (no CUDA device).")
    print()


# ============================================================
# STEP 4 — estimate full epoch time
# ============================================================
def estimate_epoch_time(dataset, per_batch_seconds):
    n_batches = len(dataset) // BATCH_SIZE
    est = n_batches * per_batch_seconds
    print("=" * 60)
    print("STEP 4: Estimated full epoch time (based on measured per-batch time)")
    print("=" * 60)
    print(f"Dataset size: {len(dataset)} | batch size: {BATCH_SIZE} | batches/epoch: {n_batches}")
    print(f"Estimated epoch time at this per-batch speed: {est:.1f} s "
          f"({est/60:.1f} min)")
    print()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_ok = check_gpu()
    model, dataset = get_model_and_dataset(device)
    benchmark_dataloader(dataset)
    benchmark_model(model, dataset, device)

    # rough total-per-batch estimate for epoch projection (fp32 path)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=2, pin_memory=True)
    t0 = time.time()
    it = iter(loader)
    x, y = next(it)
    x, y = x.to(device), y.to(device)
    _ = model(x)
    per_batch = time.time() - t0
    estimate_epoch_time(dataset, per_batch)

    print("=" * 60)
    print("SUMMARY — send me this whole printed output and I'll tell you exactly")
    print("what to fix (data loading vs GPU compute vs missing GPU vs batch size).")
    print("=" * 60)