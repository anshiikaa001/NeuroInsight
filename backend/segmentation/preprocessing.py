"""
Preprocessing pipeline for medical scan data.
Handles NIfTI loading, normalization, slice extraction, and resizing.
"""
import numpy as np
import nibabel as nib
from PIL import Image

from backend.config import IMAGE_SIZE


def load_nifti(filepath):
    """Load a NIfTI file and return the data array and header metadata."""
    img = nib.load(filepath)
    data = img.get_fdata().astype(np.float32)
    affine = img.affine
    header = img.header
    voxel_spacing = header.get_zooms()[:3]
    return data, affine, voxel_spacing


def zscore_normalize(volume):
    """Z-score normalization on non-zero voxels."""
    mask = volume > 0
    if mask.sum() == 0:
        return volume
    mean = volume[mask].mean()
    std = volume[mask].std()
    if std < 1e-8:
        return volume
    volume = (volume - mean) / std
    return volume


def resize_slice(slice_2d, target_size=IMAGE_SIZE):
    """Resize a 2D slice to target_size x target_size using bilinear interpolation."""
    img = Image.fromarray(slice_2d)
    img = img.resize((target_size, target_size), Image.BILINEAR)
    return np.array(img, dtype=np.float32)


def pad_or_crop(volume, target_size=IMAGE_SIZE):
    """Center-pad or center-crop spatial dimensions to target_size."""
    h, w = volume.shape[-2], volume.shape[-1]
    if h == target_size and w == target_size:
        return volume

    result_shape = list(volume.shape)
    result_shape[-2] = target_size
    result_shape[-1] = target_size
    result = np.zeros(result_shape, dtype=volume.dtype)

    src_h_start = max(0, (h - target_size) // 2)
    src_w_start = max(0, (w - target_size) // 2)
    dst_h_start = max(0, (target_size - h) // 2)
    dst_w_start = max(0, (target_size - w) // 2)

    copy_h = min(h, target_size)
    copy_w = min(w, target_size)

    result[..., dst_h_start:dst_h_start + copy_h, dst_w_start:dst_w_start + copy_w] = \
        volume[..., src_h_start:src_h_start + copy_h, src_w_start:src_w_start + copy_w]
    return result


def preprocess_brats_volume(modality_paths):
    """
    Preprocess a BraTS subject with 4 modality files.
    Returns: (slices_tensor, voxel_spacing)
      slices_tensor: np.ndarray of shape (num_slices, 4, H, W)
    """
    volumes = []
    voxel_spacing = None
    for path in modality_paths:
        data, _, spacing = load_nifti(path)
        if voxel_spacing is None:
            voxel_spacing = spacing
        data = zscore_normalize(data)
        volumes.append(data)

    stacked = np.stack(volumes, axis=0)  # (4, H, W, D)

    num_slices = stacked.shape[-1]
    slices = []
    for i in range(num_slices):
        s = stacked[:, :, :, i]  # (4, H, W)
        s = pad_or_crop(s, IMAGE_SIZE)
        slices.append(s)

    return np.array(slices, dtype=np.float32), voxel_spacing


def preprocess_single_volume(filepath, target_channels=4):
    """
    Preprocess a single-modality NIfTI scan (CT, Ultrasound, single MRI).
    Replicates the single channel to match expected input channels.
    Returns: (slices_tensor, voxel_spacing)
    """
    data, affine, voxel_spacing = load_nifti(filepath)

    if data.ndim == 4:
        num_channels = data.shape[-1]
        volumes = [zscore_normalize(data[..., c]) for c in range(num_channels)]
        while len(volumes) < target_channels:
            volumes.append(volumes[-1])
        volumes = volumes[:target_channels]
    else:
        data = zscore_normalize(data)
        volumes = [data] * target_channels

    stacked = np.stack(volumes, axis=0)  # (C, H, W, D)
    num_slices = stacked.shape[-1]
    slices = []
    for i in range(num_slices):
        s = stacked[:, :, :, i]
        s = pad_or_crop(s, IMAGE_SIZE)
        slices.append(s)

    return np.array(slices, dtype=np.float32), voxel_spacing


def slice_to_image(slice_data, normalize=True):
    """Convert a 2D slice array to a uint8 image for display."""
    if normalize:
        smin, smax = slice_data.min(), slice_data.max()
        if smax - smin > 1e-8:
            slice_data = (slice_data - smin) / (smax - smin)
        else:
            slice_data = np.zeros_like(slice_data)
    return (slice_data * 255).clip(0, 255).astype(np.uint8)