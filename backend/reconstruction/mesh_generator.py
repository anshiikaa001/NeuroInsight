"""
Mesh generation from 3D segmentation volumes.
Uses marching cubes for isosurface extraction, PyVista for smoothing/decimation,
and exports to OBJ format for Three.js rendering.
"""
import os
import numpy as np
from skimage import measure

try:
    import pyvista as pv
    HAS_PYVISTA = True
except ImportError:
    HAS_PYVISTA = False

from backend.config import MESH_DIR, LABEL_NAMES, LABEL_COLORS


def generate_mesh(binary_volume, voxel_spacing=(1.0, 1.0, 1.0), level=0.5, max_dim=120):
    """
    Generate a triangle mesh from a binary 3D volume using marching cubes.
    Downsamples large volumes to keep mesh generation fast and memory-safe.

    Returns:
        verts: np.ndarray of shape (V, 3)
        faces: np.ndarray of shape (F, 3)
        normals: np.ndarray of shape (V, 3)
    """
    if binary_volume.sum() == 0:
        return None, None, None

    vol = binary_volume.astype(np.float32)
    spacing = np.array(voxel_spacing, dtype=np.float32)

    # Downsample large volumes to avoid memory issues
    largest = max(vol.shape)
    if largest > max_dim:
        factor = int(np.ceil(largest / max_dim))
        vol = vol[::factor, ::factor, ::factor]
        spacing = spacing * factor
        print(f"    Downsampled volume {binary_volume.shape} -> {vol.shape} (factor {factor})")

    # Pad with zeros so marching cubes always finds a boundary surface
    padded = np.pad(vol, pad_width=1, mode="constant", constant_values=0)

    try:
        verts, faces, normals, _ = measure.marching_cubes(
            padded,
            level=level,
            spacing=tuple(spacing),
        )
        verts -= spacing
        return verts, faces, normals
    except Exception as e:
        print(f"Marching cubes failed: {e}")
        return None, None, None


def smooth_and_decimate(verts, faces, smooth_iterations=30, target_reduction=0.7, max_verts=50000):
    """
    Apply Laplacian smoothing and mesh decimation using PyVista.
    Automatically increases decimation for very large meshes.

    Returns:
        smoothed_verts, smoothed_faces
    """
    if not HAS_PYVISTA or verts is None:
        return verts, faces

    try:
        # Auto-increase decimation for huge meshes
        if len(verts) > max_verts:
            target_reduction = max(target_reduction, 1.0 - (max_verts / len(verts)))
            print(f"    Large mesh ({len(verts)} verts), decimating by {target_reduction:.0%}")

        pv_faces = np.column_stack([
            np.full(len(faces), 3, dtype=np.int32),
            faces.astype(np.int32),
        ])
        mesh = pv.PolyData(verts, pv_faces)

        mesh = mesh.smooth(n_iter=smooth_iterations, relaxation_factor=0.1)

        if target_reduction > 0:
            mesh = mesh.decimate(target_reduction)

        out_verts = np.array(mesh.points)
        out_faces = mesh.faces.reshape(-1, 4)[:, 1:4]
        return out_verts, out_faces
    except Exception as e:
        print(f"PyVista smoothing failed: {e}")
        return verts, faces


def export_obj(verts, faces, output_path, normals=None):
    """Export mesh as Wavefront OBJ file."""
    with open(output_path, "w") as f:
        f.write("# NeuroInsight generated mesh\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

        if normals is not None:
            for n in normals:
                f.write(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")

        for face in faces:
            indices = " ".join(str(int(idx) + 1) for idx in face)
            f.write(f"f {indices}\n")

    return output_path


def generate_all_meshes(label_volumes, voxel_spacing, scan_id, smooth=True):
    """
    Generate OBJ meshes for all segmented labels.

    Args:
        label_volumes: dict mapping label_id -> binary volume (H, W, D)
        voxel_spacing: tuple (sx, sy, sz)
        scan_id: identifier for output naming
        smooth: whether to apply smoothing/decimation

    Returns:
        mesh_paths: dict mapping label_id -> path to OBJ file
    """
    scan_mesh_dir = os.path.join(MESH_DIR, scan_id)
    os.makedirs(scan_mesh_dir, exist_ok=True)

    mesh_paths = {}
    for label_id, binary_vol in label_volumes.items():
        label_name = LABEL_NAMES.get(label_id, f"label_{label_id}").replace(" ", "_")
        obj_path = os.path.join(scan_mesh_dir, f"{label_name}.obj")

        verts, faces, normals = generate_mesh(binary_vol, voxel_spacing)
        if verts is None:
            continue

        if smooth:
            verts, faces = smooth_and_decimate(verts, faces)

        export_obj(verts, faces, obj_path, normals)
        mesh_paths[label_id] = obj_path
        print(f"  Generated mesh for {label_name}: {len(verts)} verts, {len(faces)} faces")

    return mesh_paths


def generate_combined_mesh(label_volumes, voxel_spacing, scan_id, smooth=True):
    """
    Generate a single combined OBJ with all labels as groups.
    """
    scan_mesh_dir = os.path.join(MESH_DIR, scan_id)
    os.makedirs(scan_mesh_dir, exist_ok=True)
    combined_path = os.path.join(scan_mesh_dir, "combined.obj")

    vertex_offset = 0
    with open(combined_path, "w") as f:
        f.write("# NeuroInsight combined segmentation mesh\n\n")

        for label_id, binary_vol in label_volumes.items():
            label_name = LABEL_NAMES.get(label_id, f"label_{label_id}").replace(" ", "_")
            verts, faces, normals = generate_mesh(binary_vol, voxel_spacing)
            if verts is None:
                continue

            if smooth:
                verts, faces = smooth_and_decimate(verts, faces)

            color = LABEL_COLORS.get(label_id, (200, 200, 200))
            r, g, b = [c / 255.0 for c in color]

            f.write(f"o {label_name}\n")
            for v in verts:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {r:.3f} {g:.3f} {b:.3f}\n")

            for face in faces:
                indices = " ".join(str(int(idx) + 1 + vertex_offset) for idx in face)
                f.write(f"f {indices}\n")

            vertex_offset += len(verts)
            f.write("\n")

    return combined_path