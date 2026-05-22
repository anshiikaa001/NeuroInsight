"""
NeuroInsight Flask API Server.
Serves the frontend, handles scan uploads, runs segmentation + reconstruction,
and provides slice/mesh/metrics endpoints.
"""
import os
import io
import json
import time
import traceback
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory, send_file
from flask_cors import CORS

from backend.config import (
    BASE_DIR, UPLOAD_DIR, MESH_DIR, SLICE_DIR, ANALYSIS_DIR,
    FLASK_HOST, FLASK_PORT, MAX_CONTENT_LENGTH, DEVICE,
    LABEL_NAMES, LABEL_COLORS,
)
from backend.utils.io_helpers import generate_scan_id, save_upload, save_analysis, load_analysis, get_scan_list
from backend.segmentation.preprocessing import load_nifti, preprocess_single_volume, slice_to_image, pad_or_crop
from backend.segmentation.predict import load_model, predict_slices, postprocess_masks, compute_metrics
from backend.reconstruction.volume_builder import build_volume, extract_label_volumes, compute_label_statistics, extract_brain_tissue_volume, extract_brain_volume_from_mri
from backend.reconstruction.mesh_generator import generate_all_meshes, generate_combined_mesh, generate_mesh, smooth_and_decimate, export_obj


_scan_data_cache = {}


def create_app():
    app = Flask(
        __name__,
        static_folder=os.path.join(BASE_DIR, "frontend"),
        static_url_path="",
    )
    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
    CORS(app)

    @app.route("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.route("/<path:path>")
    def static_files(path):
        return send_from_directory(app.static_folder, path)

    @app.route("/api/health", methods=["GET"])
    def health():
        model_loaded = False
        try:
            load_model()
            model_loaded = True
        except Exception:
            pass

        return jsonify({
            "status": "ok",
            "device": DEVICE,
            "model_loaded": model_loaded,
        })

    @app.route("/api/scans", methods=["GET"])
    def list_scans():
        return jsonify({"scans": get_scan_list()})

    @app.route("/api/upload", methods=["POST"])
    def upload_scan():
        if "file" not in request.files:
            return jsonify({"error": "No file provided"}), 400

        file = request.files["file"]
        if not file.filename:
            return jsonify({"error": "Empty filename"}), 400

        scan_id = generate_scan_id()

        try:
            print(f"[{scan_id}] Saving upload: {file.filename}")
            filepath = save_upload(file, scan_id)

            is_seg_file = "_seg" in (file.filename or "").lower()

            if is_seg_file:
                print(f"[{scan_id}] Detected segmentation file -- using ground truth labels directly")
                masks, slices, voxel_spacing = _load_seg_file(filepath, scan_id)
            else:
                print(f"[{scan_id}] Preprocessing...")
                slices, voxel_spacing = preprocess_single_volume(filepath)
                print(f"[{scan_id}] Preprocessed: {slices.shape[0]} slices, shape {slices.shape}")

                print(f"[{scan_id}] Loading model...")
                model = load_model()

                print(f"[{scan_id}] Running segmentation on {slices.shape[0]} slices (CPU)...")
                t0 = time.time()
                masks, _probs = predict_slices(slices, model)
                del _probs
                print(f"[{scan_id}] Segmentation done in {time.time() - t0:.1f}s")

                print(f"[{scan_id}] Post-processing masks...")
                t1 = time.time()
                masks = postprocess_masks(masks)
                print(f"[{scan_id}] Post-processing done in {time.time() - t1:.1f}s")

            print(f"[{scan_id}] Building 3D volume...")
            volume, voxel_spacing = build_volume(masks, voxel_spacing)
            label_vols = extract_label_volumes(volume, voxel_spacing)
            stats = compute_label_statistics(volume, voxel_spacing)
            metrics = compute_metrics(masks, voxel_spacing=voxel_spacing)

            _scan_data_cache[scan_id] = {
                "slices": slices,
                "masks": masks,
                "volume": volume,
                "voxel_spacing": voxel_spacing,
            }

            print(f"[{scan_id}] Saving slice images...")
            t2 = time.time()
            _save_slice_images(scan_id, slices, masks)
            print(f"[{scan_id}] Slice images saved in {time.time() - t2:.1f}s")

            mesh_paths = {}
            if label_vols:
                print(f"[{scan_id}] Generating 3D meshes for {len(label_vols)} labels...")
                t3 = time.time()
                mesh_paths = generate_all_meshes(label_vols, voxel_spacing, scan_id)
                generate_combined_mesh(label_vols, voxel_spacing, scan_id)
                print(f"[{scan_id}] Meshes generated in {time.time() - t3:.1f}s")

            # Brain tissue mesh — derived from MRI training data when available,
            # falling back to morphological dilation for seg-only uploads.
            if label_vols:
                print(f"[{scan_id}] Generating brain tissue mesh...")
                try:
                    if not is_seg_file:
                        # Real MRI: extract brain boundary from actual scan intensities
                        print(f"[{scan_id}] Using MRI intensity data for brain mesh")
                        brain_vol = extract_brain_volume_from_mri(slices)
                    else:
                        # Seg-only file: fall back to tumor dilation heuristic
                        print(f"[{scan_id}] Seg file detected — using dilation fallback for brain mesh")
                        brain_vol = extract_brain_tissue_volume(masks)

                    print(f"[{scan_id}] Brain tissue voxels: {brain_vol.sum():,}")
                    if brain_vol.sum() > 500:
                        verts, faces, normals = generate_mesh(brain_vol, voxel_spacing, max_dim=100)
                        if verts is not None:
                            verts, faces = smooth_and_decimate(
                                verts, faces, smooth_iterations=20, target_reduction=0.75
                            )
                            scan_mesh_dir = os.path.join(MESH_DIR, scan_id)
                            os.makedirs(scan_mesh_dir, exist_ok=True)
                            brain_obj = os.path.join(scan_mesh_dir, "Background.obj")
                            export_obj(verts, faces, brain_obj)
                            mesh_paths[0] = brain_obj
                            print(f"[{scan_id}] Brain mesh: {len(verts)} verts, {len(faces)} faces")
                        else:
                            print(f"[{scan_id}] Brain mesh: marching cubes returned no geometry")
                    else:
                        print(f"[{scan_id}] Brain mesh: too few voxels, skipping")
                except Exception as e:
                    import traceback as _tb
                    print(f"[{scan_id}] Brain mesh error: {e}")
                    _tb.print_exc()

            analysis = {
                "scan_id": scan_id,
                "filename": file.filename,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "status": "complete",
                "num_slices": int(slices.shape[0]),
                "image_size": [int(slices.shape[2]), int(slices.shape[3])],
                "voxel_spacing": [float(v) for v in voxel_spacing],
                "statistics": {str(k): v for k, v in stats.items()},
                "metrics": metrics,
                "meshes": {str(k): os.path.basename(v) for k, v in mesh_paths.items()},
                "has_3d_model": len(mesh_paths) > 0,
            }
            save_analysis(scan_id, analysis)

            print(f"[{scan_id}] COMPLETE - {len(mesh_paths)} meshes generated")
            return jsonify(analysis)

        except Exception as e:
            traceback.print_exc()
            return jsonify({"error": str(e), "scan_id": scan_id}), 500

    @app.route("/api/segment", methods=["POST"])
    def segment_only():
        """Run segmentation only, return mask info."""
        if "file" not in request.files:
            return jsonify({"error": "No file provided"}), 400

        file = request.files["file"]
        scan_id = generate_scan_id()

        try:
            filepath = save_upload(file, scan_id)
            slices, voxel_spacing = preprocess_single_volume(filepath)

            model = load_model()
            masks, probabilities = predict_slices(slices, model)
            masks = postprocess_masks(masks)

            _scan_data_cache[scan_id] = {
                "slices": slices,
                "masks": masks,
                "probabilities": probabilities,
                "voxel_spacing": voxel_spacing,
            }

            _save_slice_images(scan_id, slices, masks)

            metrics = compute_metrics(masks, voxel_spacing=voxel_spacing)

            return jsonify({
                "scan_id": scan_id,
                "num_slices": int(slices.shape[0]),
                "metrics": metrics,
            })

        except Exception as e:
            traceback.print_exc()
            return jsonify({"error": str(e)}), 500

    @app.route("/api/slice/<scan_id>/<axis>/<int:index>", methods=["GET"])
    def get_slice(scan_id, axis, index):
        """Return a slice image as PNG (original with optional overlay)."""
        overlay = request.args.get("overlay", "false").lower() == "true"
        slice_dir = os.path.join(SLICE_DIR, scan_id)

        suffix = "_overlay" if overlay else ""
        axis_map = {"x": "sagittal", "y": "coronal", "z": "axial"}
        axis_name = axis_map.get(axis.lower(), axis.lower())
        filename = f"{axis_name}_{index}{suffix}.png"
        filepath = os.path.join(slice_dir, filename)

        if os.path.exists(filepath):
            return send_file(filepath, mimetype="image/png")

        if scan_id in _scan_data_cache:
            data = _scan_data_cache[scan_id]
            img = _generate_slice_image(data, axis.lower(), index, overlay)
            if img is not None:
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                buf.seek(0)
                return send_file(buf, mimetype="image/png")

        return jsonify({"error": "Slice not found"}), 404

    @app.route("/api/slice/<scan_id>/info", methods=["GET"])
    def get_slice_info(scan_id):
        """Return slice count per axis."""
        if scan_id in _scan_data_cache:
            data = _scan_data_cache[scan_id]
            masks = data["masks"]
            return jsonify({
                "axial": int(masks.shape[0]),
                "sagittal": int(masks.shape[1]) if masks.ndim > 2 else int(masks.shape[1]),
                "coronal": int(masks.shape[2]) if masks.ndim > 2 else int(masks.shape[1]),
            })

        analysis = load_analysis(scan_id)
        if analysis:
            return jsonify({
                "axial": analysis.get("num_slices", 0),
                "sagittal": analysis.get("image_size", [0, 0])[0],
                "coronal": analysis.get("image_size", [0, 0])[1],
            })

        return jsonify({"error": "Scan not found"}), 404

    @app.route("/api/model3d/<scan_id>", methods=["GET"])
    def get_3d_model(scan_id):
        """Serve the combined OBJ mesh."""
        label = request.args.get("label", None)
        mesh_dir = os.path.join(MESH_DIR, scan_id)

        if not os.path.exists(mesh_dir):
            return jsonify({"error": "No mesh found"}), 404

        if label:
            try:
                label_int = int(label)
                label_name = LABEL_NAMES.get(label_int, f"label_{label}").replace(" ", "_")
            except ValueError:
                label_name = label.replace(" ", "_")
            filename = f"{label_name}.obj"
        else:
            filename = "combined.obj"

        filepath = os.path.join(mesh_dir, filename)
        if os.path.exists(filepath):
            return send_file(filepath, mimetype="text/plain")

        return jsonify({"error": "Mesh file not found"}), 404

    @app.route("/api/model3d/<scan_id>/list", methods=["GET"])
    def list_meshes(scan_id):
        """List available mesh files for a scan."""
        mesh_dir = os.path.join(MESH_DIR, scan_id)
        if not os.path.exists(mesh_dir):
            return jsonify({"meshes": []})

        meshes = []
        for f in os.listdir(mesh_dir):
            if f.endswith(".obj"):
                meshes.append({
                    "filename": f,
                    "url": f"/api/model3d/{scan_id}?label={f.replace('.obj', '')}",
                })
        return jsonify({"meshes": meshes})

    @app.route("/api/metrics/<scan_id>", methods=["GET"])
    def get_metrics(scan_id):
        analysis = load_analysis(scan_id)
        if analysis:
            return jsonify({
                "statistics": analysis.get("statistics", {}),
                "metrics": analysis.get("metrics", {}),
                "num_slices": analysis.get("num_slices"),
                "image_size": analysis.get("image_size"),
                "voxel_spacing": analysis.get("voxel_spacing"),
                "has_3d_model": analysis.get("has_3d_model", False),
                "filename": analysis.get("filename", ""),
            })
        return jsonify({"error": "Scan not found"}), 404

    @app.route("/api/explain/<scan_id>/<int:label_id>", methods=["GET"])
    def explain_region(scan_id, label_id):
        analysis = load_analysis(scan_id)
        if not analysis:
            return jsonify({"error": "Scan not found"}), 404

        label_name = LABEL_NAMES.get(label_id, f"Label {label_id}")
        stats  = (analysis.get("statistics") or {}).get(str(label_id), {})
        volume = stats.get("volume_ml", 0)
        voxels = stats.get("voxel_count", 0)

        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if api_key:
            import anthropic
            prompt = (
                f"You are a medical imaging assistant. A brain MRI was segmented and "
                f"the user clicked on the '{label_name}' region.\n"
                f"- Volume: {volume:.2f} mL\n"
                f"- Voxels: {voxels:,}\n"
                f"In 3-4 sentences: what is this region biologically, why does its size "
                f"matter clinically, and what does this measurement suggest? "
                f"Be clear and educational, not alarmist. For research/educational use only."
            )
            client = anthropic.Anthropic(api_key=api_key)
            msg = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}],
            )
            explanation = msg.content[0].text
        else:
            explanation = _static_explanation(label_id)

        return jsonify({
            "label_name": label_name,
            "volume_ml": volume,
            "voxel_count": voxels,
            "explanation": explanation,
        })

    @app.route("/api/federated/status", methods=["GET"])
    def federated_status():
        return jsonify({
            "fl_available": True,
            "server_address": "0.0.0.0:8080",
            "description": "Start FL server with: python run.py fl-server",
        })
    @app.route("/evaluation")
    def evaluation_page():
        return send_from_directory(
        "../frontend",
        "evaluation.html"
    )


    @app.route("/report")
    def report_page():
        return send_from_directory(
        "../frontend",
        "report.html"
    )
    return app


def _static_explanation(label_id):
    return {
        1: ("The Necrotic Core (NCR) is the dead tissue at the center of the tumor, "
            "where cells have lost their blood supply. Its volume reflects the extent "
            "of tumor cell death. Larger NCR volumes often indicate a more aggressive "
            "tumor grade or longer disease progression."),
        2: ("Edema (ED) is the swelling of brain tissue surrounding the tumor, caused "
            "by disruption of the blood-brain barrier. It can compress healthy tissue "
            "and cause neurological symptoms. Edema volume is important for surgical "
            "planning and assessing treatment response."),
        3: ("The Enhancing Tumor (ET) region shows active tumor growth visible on "
            "contrast-enhanced MRI. It represents areas of blood-brain barrier breakdown "
            "and active malignant cells. ET volume is a key prognostic marker and primary "
            "target for surgical resection and radiation therapy."),
    }.get(label_id, "No description available for this region.")


def _save_slice_images(scan_id, slices, masks):
    """Pre-render axial slice images to disk."""
    slice_dir = os.path.join(SLICE_DIR, scan_id)
    os.makedirs(slice_dir, exist_ok=True)

    for i in range(slices.shape[0]):
        base_slice = slices[i, 0]  # first channel
        img_data = slice_to_image(base_slice)
        img = Image.fromarray(img_data, mode="L")
        img.save(os.path.join(slice_dir, f"axial_{i}.png"))

        overlay = _create_overlay(img_data, masks[i])
        overlay.save(os.path.join(slice_dir, f"axial_{i}_overlay.png"))


def _create_overlay(base_gray, mask):
    """Create an RGB overlay of segmentation mask on grayscale image."""
    rgb = np.stack([base_gray] * 3, axis=-1)

    for label_id, color in LABEL_COLORS.items():
        region = mask == label_id
        if region.any():
            alpha = 0.4
            for c in range(3):
                rgb[region, c] = (
                    (1 - alpha) * rgb[region, c] + alpha * color[c]
                ).clip(0, 255)

    return Image.fromarray(rgb.astype(np.uint8))


def _generate_slice_image(data, axis, index, overlay=False):
    """Generate a slice image on-the-fly from cached data."""
    slices = data["slices"]
    masks = data["masks"]

    try:
        if axis == "z":
            img_data = slice_to_image(slices[index, 0])
            mask_slice = masks[index]
        elif axis == "x":
            img_data = slice_to_image(slices[:, 0, index, :])
            mask_slice = masks[:, index, :]
        elif axis == "y":
            img_data = slice_to_image(slices[:, 0, :, index])
            mask_slice = masks[:, :, index]
        else:
            return None

        if overlay:
            return _create_overlay(img_data, mask_slice)
        else:
            return Image.fromarray(img_data, mode="L")
    except (IndexError, ValueError):
        return None


def _load_seg_file(filepath, scan_id):
    """
    Load a BraTS ground truth segmentation file directly.
    Skips U-Net entirely -- uses the real labels for 3D reconstruction.
    BraTS labels: 0=bg, 1=NCR, 2=ED, 4=ET (remap 4->3).
    """
    data, affine, voxel_spacing = load_nifti(filepath)

    # Remap BraTS label 4 -> 3
    data[data == 4] = 3
    masks = data.astype(np.int64)

    # masks is (H, W, D) -- transpose to (D, H, W) for slice-first ordering
    masks = np.transpose(masks, (2, 0, 1))

    unique, counts = np.unique(masks, return_counts=True)
    for u, c in zip(unique, counts):
        label_name = LABEL_NAMES.get(int(u), "Background")
        print(f"  Label {int(u)} ({label_name}): {c} voxels")

    # Build grayscale slices for the 2D viewer (use label values as intensity)
    num_slices = masks.shape[0]
    slices = np.zeros((num_slices, 4, masks.shape[1], masks.shape[2]), dtype=np.float32)
    for i in range(num_slices):
        gray = masks[i].astype(np.float32)
        for c in range(4):
            slices[i, c] = gray

    return masks, slices, voxel_spacing

    