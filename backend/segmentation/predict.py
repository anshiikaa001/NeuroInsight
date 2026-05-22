"""
Inference pipeline for U-Net segmentation.
Loads a trained model, runs prediction on 2D slices, and post-processes masks.
"""
import os
import numpy as np
import torch
from scipy import ndimage

from backend.config import DEVICE, MODEL_DIR, UNET_IN_CHANNELS, UNET_OUT_CHANNELS, IMAGE_SIZE
from backend.segmentation.unet import build_model


_model_cache = {}


def load_model(model_path=None, device=None):
    """Load a trained U-Net model, with caching."""
    if device is None:
        device = DEVICE
    if model_path is None:
        model_path = os.path.join(MODEL_DIR, "unet_best.pth")

    if model_path in _model_cache:
        return _model_cache[model_path]

    model = build_model(
        in_channels=UNET_IN_CHANNELS,
        out_channels=UNET_OUT_CHANNELS,
        device=device,
    )

    if os.path.exists(model_path):
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        print(f"Loaded model weights from {model_path}")
    else:
        print(f"No pretrained weights found at {model_path}, using random init (demo mode)")

    model.eval()
    _model_cache[model_path] = model
    return model


def predict_slices(slices, model=None, device=None, batch_size=8):
    """
    Run segmentation on a stack of slices.

    Args:
        slices: np.ndarray of shape (N, C, H, W)
        model: optional pre-loaded model
        device: compute device
        batch_size: inference batch size

    Returns:
        masks: np.ndarray of shape (N, H, W) with integer labels
        probabilities: np.ndarray of shape (N, num_classes, H, W)
    """
    if device is None:
        device = DEVICE
    if model is None:
        model = load_model(device=device)

    model.eval()
    all_probs = []

    total = len(slices)
    with torch.no_grad():
        for i in range(0, total, batch_size):
            batch = torch.tensor(slices[i:i + batch_size], dtype=torch.float32).to(device)
            logits = model(batch)
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs.cpu().numpy())
            done = min(i + batch_size, total)
            print(f"  Segmenting: {done}/{total} slices", flush=True)

    probabilities = np.concatenate(all_probs, axis=0)  # (N, C, H, W)
    masks = np.argmax(probabilities, axis=1)  # (N, H, W)

    return masks, probabilities


def postprocess_masks(masks, min_component_size=50):
    """
    Post-process segmentation masks:
    - Remove small connected components per label.
    - Skips labels that dominate >90% of voxels (nothing useful to clean).
    """
    total_voxels = masks.size
    cleaned = np.zeros_like(masks)
    unique_labels = np.unique(masks)

    for label in unique_labels:
        if label == 0:
            continue
        binary = (masks == label).astype(np.int32)
        label_fraction = binary.sum() / total_voxels

        # Skip expensive per-slice component analysis for dominant labels
        if label_fraction > 0.9:
            cleaned[binary == 1] = label
            print(f"  Label {label}: {label_fraction:.0%} of volume, skipping component filter")
            continue

        for slice_idx in range(binary.shape[0]):
            slice_bin = binary[slice_idx]
            if slice_bin.sum() == 0:
                continue
            labeled_array, num_features = ndimage.label(slice_bin)
            for comp_id in range(1, num_features + 1):
                component = labeled_array == comp_id
                if component.sum() >= min_component_size:
                    cleaned[slice_idx][component] = label

    return cleaned


def compute_metrics(masks, ground_truth=None, voxel_spacing=None):
    """
    Compute volumetric metrics from segmentation masks.
    Returns dict with per-label volumes and optionally Dice scores.
    """
    from backend.config import LABEL_NAMES

    voxel_vol = 1.0
    if voxel_spacing is not None:
        voxel_vol = float(np.prod(voxel_spacing))

    metrics = {"labels": {}}
    for label_id, label_name in LABEL_NAMES.items():
        if label_id == 0:
            continue
        count = int((masks == label_id).sum())
        volume_ml = count * voxel_vol / 1000.0
        metrics["labels"][label_id] = {
            "name": label_name,
            "voxel_count": count,
            "volume_ml": round(volume_ml, 2),
        }

    metrics["total_tumor_voxels"] = sum(
        m["voxel_count"] for m in metrics["labels"].values()
    )

    if ground_truth is not None:
        metrics["dice_scores"] = {}
        for label_id, label_name in LABEL_NAMES.items():
            if label_id == 0:
                continue
            pred = (masks == label_id).astype(np.float32)
            gt = (ground_truth == label_id).astype(np.float32)
            intersection = (pred * gt).sum()
            denom = pred.sum() + gt.sum()
            dice = (2.0 * intersection / denom) if denom > 0 else 1.0
            union = pred.sum() + gt.sum() - intersection

            iou = (intersection / union) if union > 0 else 1.0
            
            tp = intersection
            fp = ((pred == 1) & (gt == 0)).sum()
            fn = ((pred == 0) & (gt == 1)).sum()

            precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        metrics["dice_scores"][label_id] = {
            "name": label_name,
            "dice": round(float(dice), 4),
            "iou": round(float(iou), 4),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
        }

    return metrics