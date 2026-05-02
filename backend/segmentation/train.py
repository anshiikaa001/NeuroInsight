"""
Training pipeline for U-Net on BraTS dataset.
Supports Dice + BCE combined loss, LR scheduling, and checkpoint saving.
"""
import csv
import math
import os
import random
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from backend.config import (
    DEVICE, MODEL_DIR, IMAGE_SIZE,
    UNET_IN_CHANNELS, UNET_OUT_CHANNELS,
    LEARNING_RATE, BATCH_SIZE, NUM_EPOCHS, WEIGHT_DECAY,
)
from backend.segmentation.unet import build_model
from backend.segmentation.preprocessing import load_nifti, zscore_normalize, pad_or_crop


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.softmax(pred, dim=1)
        num_classes = pred.shape[1]
        loss = 0.0
        for c in range(num_classes):
            p = pred[:, c].contiguous().view(-1)
            t = target[:, c].contiguous().view(-1)
            intersection = (p * t).sum()
            loss += 1.0 - (2.0 * intersection + self.smooth) / (p.sum() + t.sum() + self.smooth)
        return loss / num_classes


class CombinedLoss(nn.Module):
    def __init__(self, dice_weight=0.5, ce_weight=0.5):
        super().__init__()
        self.dice_loss = DiceLoss()
        self.ce_loss = nn.CrossEntropyLoss()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

    def forward(self, pred, target_onehot, target_labels):
        return (
            self.dice_weight * self.dice_loss(pred, target_onehot)
            + self.ce_weight * self.ce_loss(pred, target_labels)
        )


class BraTSDataset(Dataset):
    """
    BraTS dataset loader.
    Expects directory structure: data_dir/<subject_id>/<subject_id>_t1.nii.gz, etc.

    Volumes are pre-loaded into RAM on init to avoid repeated disk I/O per batch.
    """

    MODALITY_SUFFIXES = ["_t1.nii.gz", "_t1ce.nii.gz", "_t2.nii.gz", "_flair.nii.gz"]
    SEG_SUFFIX = "_seg.nii.gz"

    def __init__(self, data_dir, target_size=IMAGE_SIZE, augment=False, max_subjects=None):
        self.target_size = target_size
        self.augment = augment
        self.samples = []      # list of (subj_dir, slice_idx)
        self._vol_cache = {}   # subj_dir -> (list_of_mod_arrays, seg_array)

        subject_dirs = sorted(glob.glob(os.path.join(data_dir, "*")))
        if max_subjects:
            subject_dirs = subject_dirs[:max_subjects]
        valid_subjects = 0
        for subj_dir in subject_dirs:
            if not os.path.isdir(subj_dir):
                continue
            modality_files = []
            for suffix in self.MODALITY_SUFFIXES:
                candidates = glob.glob(os.path.join(subj_dir, f"*{suffix}"))
                if candidates:
                    modality_files.append(candidates[0])

            seg_candidates = glob.glob(os.path.join(subj_dir, f"*{self.SEG_SUFFIX}"))
            if len(modality_files) != 4 or not seg_candidates:
                continue

            # --- Pre-load all volumes for this subject into RAM ---
            mod_arrays = []
            for mf in modality_files:
                data, _, _ = load_nifti(mf)
                data = zscore_normalize(data)
                mod_arrays.append(data)

            seg_data, _, _ = load_nifti(seg_candidates[0])
            self._vol_cache[subj_dir] = (mod_arrays, seg_data)

            # Only keep slices that contain at least one tumor voxel
            num_slices = seg_data.shape[-1]
            for s in range(num_slices):
                if seg_data[:, :, s].any():
                    self.samples.append((subj_dir, s))
            valid_subjects += 1

        print(f"BraTS dataset: {len(self.samples)} slices from {valid_subjects} subjects")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        subj_dir, slice_idx = self.samples[idx]
        mod_arrays, seg_data = self._vol_cache[subj_dir]

        channels = []
        for mod in mod_arrays:
            s = mod[:, :, slice_idx]
            s = pad_or_crop(s[np.newaxis, ...], self.target_size)[0]
            channels.append(s)

        image = np.stack(channels, axis=0)  # (4, H, W)

        seg_slice = seg_data[:, :, slice_idx]
        seg_slice = pad_or_crop(seg_slice[np.newaxis, ...], self.target_size)[0]

        # BraTS labels: 0=bg, 1=NCR, 2=ED, 4=ET -> remap 4->3
        seg_slice[seg_slice == 4] = 3
        label = seg_slice.astype(np.int64)

        # One-hot encode for Dice loss
        onehot = np.zeros((UNET_OUT_CHANNELS, self.target_size, self.target_size), dtype=np.float32)
        for c in range(UNET_OUT_CHANNELS):
            onehot[c] = (label == c).astype(np.float32)

        # --- Data augmentation (training only) ---
        if self.augment:
            if random.random() > 0.5:
                image = np.flip(image, axis=-1).copy()    # horizontal flip
                label = np.flip(label, axis=-1).copy()
                onehot = np.flip(onehot, axis=-1).copy()
            if random.random() > 0.5:
                image = np.flip(image, axis=-2).copy()    # vertical flip
                label = np.flip(label, axis=-2).copy()
                onehot = np.flip(onehot, axis=-2).copy()

        return (
            torch.tensor(image, dtype=torch.float32),
            torch.tensor(onehot, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
        )


class _PureAdamW:
    """
    Pure-Python AdamW optimizer.
    Avoids torch.optim C extensions that crash on some Windows/PyTorch 2.5 setups.
    Implements decoupled weight decay (AdamW) with cosine LR annealing built in.
    """
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-5):
        self.params = list(params)
        self.lr = lr
        self.init_lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [torch.zeros_like(p.data) for p in self.params]
        self.v = [torch.zeros_like(p.data) for p in self.params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    def step(self):
        self.t += 1
        b1, b2 = self.betas
        with torch.no_grad():
            for i, p in enumerate(self.params):
                if p.grad is None:
                    continue
                g = p.grad.data
                # Decoupled weight decay
                if self.weight_decay != 0:
                    p.data.mul_(1.0 - self.lr * self.weight_decay)
                # Moment updates
                self.m[i].mul_(b1).add_(g, alpha=1 - b1)
                self.v[i].mul_(b2).addcmul_(g, g, value=1 - b2)
                # Bias-corrected estimates
                m_hat = self.m[i] / (1 - b1 ** self.t)
                v_hat = self.v[i] / (1 - b2 ** self.t)
                # Parameter update
                p.data.addcdiv_(m_hat, v_hat.sqrt().add_(self.eps), value=-self.lr)

    def cosine_anneal(self, epoch, total_epochs):
        """Update learning rate using cosine annealing schedule."""
        self.lr = self.init_lr * 0.5 * (1.0 + math.cos(math.pi * epoch / total_epochs))


class _AugmentedSubset(torch.utils.data.Dataset):
    """Wraps a Subset and applies random flips for augmentation."""
    def __init__(self, subset):
        self.subset = subset

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        image, onehot, label = self.subset[idx]
        # Convert to numpy for flipping, then back to tensors
        image = image.numpy()
        onehot = onehot.numpy()
        label = label.numpy()
        if random.random() > 0.5:
            image = np.flip(image, axis=-1).copy()
            label = np.flip(label, axis=-1).copy()
            onehot = np.flip(onehot, axis=-1).copy()
        if random.random() > 0.5:
            image = np.flip(image, axis=-2).copy()
            label = np.flip(label, axis=-2).copy()
            onehot = np.flip(onehot, axis=-2).copy()
        return (
            torch.tensor(image, dtype=torch.float32),
            torch.tensor(onehot, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
        )


def run_training(data_dir, epochs=None, batch_size=None, lr=None, max_subjects=50):
    """Full training loop for U-Net on BraTS data."""
    epochs = epochs or NUM_EPOCHS
    batch_size = batch_size or BATCH_SIZE
    lr = lr or LEARNING_RATE

    print(f"Device: {DEVICE}")
    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("WARNING: CUDA not available, training on CPU")

    # Load ONE dataset (no augmentation flag needed here)
    dataset = BraTSDataset(data_dir, augment=False, max_subjects=max_subjects)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_subset, val_set = torch.utils.data.random_split(dataset, [train_size, val_size])

    # Wrap train split with augmentation (no extra data copies in RAM)
    train_set = _AugmentedSubset(train_subset)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=pin)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)

    model = build_model(UNET_IN_CHANNELS, UNET_OUT_CHANNELS, DEVICE)
    criterion = CombinedLoss()
    optimizer = _PureAdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)

    best_val_loss = float("inf")
    save_path = os.path.join(MODEL_DIR, "unet_best.pth")
    log_path = os.path.join(MODEL_DIR, "training_log.csv")

    # --- Resume from checkpoint if available ---
    start_epoch = 0
    if os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path, map_location=DEVICE))
        print(f"Resumed from checkpoint: {save_path}")
        # Infer best_val_loss from log if it exists
        if os.path.exists(log_path):
            with open(log_path, newline="") as f:
                rows = list(csv.DictReader(f))
            if rows:
                best_val_loss = min(float(r["val_loss"]) for r in rows)
                start_epoch = len(rows)
                print(f"  Resuming after epoch {start_epoch}, best val loss so far: {best_val_loss:.4f}")

    # --- CSV log: write header if file doesn't exist yet ---
    if not os.path.exists(log_path):
        os.makedirs(MODEL_DIR, exist_ok=True)
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "lr"])

    for epoch in range(start_epoch, epochs):
        model.train()
        train_loss = 0.0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} [train]", leave=False)
        for images, onehots, labels in train_bar:
            images = images.to(DEVICE)
            onehots = onehots.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, onehots, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        optimizer.cosine_anneal(epoch + 1, epochs)

        model.eval()
        val_loss = 0.0
        val_bar = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{epochs} [val]  ", leave=False)
        with torch.no_grad():
            for images, onehots, labels in val_bar:
                images = images.to(DEVICE)
                onehots = onehots.to(DEVICE)
                labels = labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, onehots, labels)
                val_loss += loss.item()
                val_bar.set_postfix(loss=f"{loss.item():.4f}")

        avg_train = train_loss / max(len(train_loader), 1)
        avg_val = val_loss / max(len(val_loader), 1)
        current_lr = optimizer.lr

        print(f"Epoch {epoch + 1}/{epochs} | Train: {avg_train:.4f} | Val: {avg_val:.4f} | LR: {current_lr:.6f}")

        # --- Append to CSV log ---
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, f"{avg_train:.6f}", f"{avg_val:.6f}", f"{current_lr:.8f}"])

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), save_path)
            print(f"  -> Saved best model (val_loss={avg_val:.4f})")

    print(f"Training complete. Best validation loss: {best_val_loss:.4f}")
    return model