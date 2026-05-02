"""
I/O helper utilities for file management, scan loading, and result storage.
"""
import os
import json
import uuid
import shutil

from backend.config import UPLOAD_DIR, ANALYSIS_DIR


def generate_scan_id():
    return str(uuid.uuid4())[:8]


def save_upload(file_storage, scan_id):
    """Save an uploaded file and return the path."""
    scan_dir = os.path.join(UPLOAD_DIR, scan_id)
    os.makedirs(scan_dir, exist_ok=True)

    filename = os.path.basename(file_storage.filename or "scan.nii.gz")
    filepath = os.path.join(scan_dir, filename)
    file_storage.save(filepath)
    return filepath


def save_analysis(scan_id, analysis_data):
    """Save analysis results as JSON."""
    filepath = os.path.join(ANALYSIS_DIR, f"{scan_id}.json")
    with open(filepath, "w") as f:
        json.dump(analysis_data, f, indent=2, default=str)
    return filepath


def load_analysis(scan_id):
    """Load analysis results from JSON."""
    filepath = os.path.join(ANALYSIS_DIR, f"{scan_id}.json")
    if not os.path.exists(filepath):
        return None
    with open(filepath, "r") as f:
        return json.load(f)


def get_scan_list():
    """Return a list of all processed scans."""
    scans = []
    if not os.path.exists(ANALYSIS_DIR):
        return scans
    for fname in os.listdir(ANALYSIS_DIR):
        if fname.endswith(".json"):
            scan_id = fname.replace(".json", "")
            data = load_analysis(scan_id)
            if data:
                scans.append({
                    "scan_id": scan_id,
                    "filename": data.get("filename", "unknown"),
                    "timestamp": data.get("timestamp", ""),
                    "status": data.get("status", "complete"),
                })
    return scans


def cleanup_scan(scan_id):
    """Remove all data associated with a scan."""
    upload_dir = os.path.join(UPLOAD_DIR, scan_id)
    if os.path.exists(upload_dir):
        shutil.rmtree(upload_dir)
    analysis_file = os.path.join(ANALYSIS_DIR, f"{scan_id}.json")
    if os.path.exists(analysis_file):
        os.remove(analysis_file)