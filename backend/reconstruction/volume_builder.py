"""
Volume builder: stacks 2D segmentation masks into a 3D numpy volume,
preserving voxel spacing for correct physical dimensions.
"""
import numpy as np
import nibabel as nib

from backend.config import LABEL_NAMES


def build_volume(masks, voxel_spacing=None):
    """
    Stack 2D segmentation masks into a 3D volume.

    Args:
        masks: np.ndarray of shape (N, H, W) with integer labels
        voxel_spacing: tuple of (sx, sy, sz) in mm

    Returns:
        volume: np.ndarray of shape (H, W, N)
        voxel_spacing: the spacing tuple
    """
    if voxel_spacing is None:
        voxel_spacing = (1.0, 1.0, 1.0)

    volume = np.transpose(masks, (1, 2, 0))  # (H, W, N)
    return volume, voxel_spacing


def extract_label_volumes(volume, voxel_spacing):
    """
    Extract binary volumes for each label.

    Returns:
        dict mapping label_id -> binary np.ndarray of shape (H, W, D)
    """
    label_volumes = {}
    for label_id in LABEL_NAMES:
        if label_id == 0:
            continue
        binary = (volume == label_id).astype(np.uint8)
        if binary.sum() > 0:
            label_volumes[label_id] = binary
    return label_volumes


def compute_label_statistics(volume, voxel_spacing):
    """Compute voxel counts and physical volumes per label."""
    voxel_vol_mm3 = float(np.prod(voxel_spacing))
    stats = {}
    for label_id, label_name in LABEL_NAMES.items():
        if label_id == 0:
            continue
        count = int((volume == label_id).sum())
        stats[label_id] = {
            "name": label_name,
            "voxel_count": count,
            "volume_mm3": round(count * voxel_vol_mm3, 2),
            "volume_ml": round(count * voxel_vol_mm3 / 1000.0, 2),
        }
    return stats


def extract_brain_volume_from_mri(slices):
    """
    Extract the brain volume directly from MRI scan intensity data.
    Uses intensity thresholding on the raw MRI signal to create an accurate
    brain envelope — this is derived from actual training data, not procedural
    geometry.

    slices: (N, C, H, W) float32 array of preprocessed (z-scored) MRI slices,
            channel 0 is the primary modality (FLAIR or T1).
    Returns binary volume (H, W, N) matching label_volumes shape convention.
    """
    from scipy import ndimage

    # Channel 0, rearranged to (H, W, N)
    mri_vol = slices[:, 0, :, :]              # (N, H, W)
    mri_vol = np.transpose(mri_vol, (1, 2, 0))  # (H, W, N)

    # Non-zero MRI signal marks brain tissue; z-scored data has negatives
    # for background, so threshold at a small positive value that separates
    # real tissue from zero-padded regions.
    vol_max = mri_vol.max()
    if vol_max <= 0:
        return np.zeros(mri_vol.shape, dtype=np.uint8)

    threshold = vol_max * 0.05
    brain_mask = (mri_vol > threshold)

    if not brain_mask.any():
        return np.zeros(mri_vol.shape, dtype=np.uint8)

    # Keep only the largest connected component (the brain)
    labeled, n = ndimage.label(brain_mask)
    if n > 1:
        sizes = ndimage.sum(brain_mask, labeled, range(1, n + 1))
        largest_label = int(np.argmax(sizes)) + 1
        brain_mask = labeled == largest_label

    # Fill intra-cranial holes and close small surface gaps
    brain_mask = ndimage.binary_fill_holes(brain_mask)
    brain_mask = ndimage.binary_dilation(brain_mask, iterations=3)
    brain_mask = ndimage.binary_fill_holes(brain_mask)

    return brain_mask.astype(np.uint8)


def extract_brain_tissue_volume(masks):
    """
    Fallback: approximate peri-tumoral brain tissue by morphologically dilating
    the tumor volume to form a surrounding shell.  Used only when the raw MRI
    slices are unavailable (e.g. ground-truth seg-only uploads).

    masks: (N, H, W) integer labels (0=bg, 1-3=tumor)
    Returns binary volume (H, W, N) matching label_volumes shape convention.
    """
    from scipy import ndimage

    # Rearrange to (H, W, N) to match label_volumes convention
    tumor_3d = np.transpose((masks > 0).astype(np.uint8), (1, 2, 0))

    if tumor_3d.sum() == 0:
        return tumor_3d  # nothing to expand from

    # Dilate outward to approximate surrounding brain parenchyma
    dilated = ndimage.binary_dilation(tumor_3d, iterations=22)
    # Fill interior holes so the shell is solid
    filled = ndimage.binary_fill_holes(dilated)
    # Subtract the tumor itself — what remains is peri-tumoral brain tissue
    brain_tissue = filled & ~tumor_3d.astype(bool)
    return brain_tissue.astype(np.uint8)


def save_volume_as_nifti(volume, voxel_spacing, output_path):
    """Save a 3D volume as a NIfTI file."""
    affine = np.diag(list(voxel_spacing) + [1.0])
    img = nib.Nifti1Image(volume.astype(np.float32), affine)
    nib.save(img, output_path)
    return output_path