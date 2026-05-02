import os
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

UPLOAD_DIR = os.path.join(BASE_DIR, "outputs", "uploads")
MESH_DIR = os.path.join(BASE_DIR, "outputs", "meshes")
SLICE_DIR = os.path.join(BASE_DIR, "outputs", "slices")
ANALYSIS_DIR = os.path.join(BASE_DIR, "outputs", "analysis")
MODEL_DIR = os.path.join(BASE_DIR, "models")

for d in [UPLOAD_DIR, MESH_DIR, SLICE_DIR, ANALYSIS_DIR, MODEL_DIR]:
    os.makedirs(d, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# U-Net configuration
UNET_IN_CHANNELS = 4      # BraTS: T1, T1ce, T2, FLAIR
UNET_OUT_CHANNELS = 4     # background + 3 tumor sub-regions (NCR, ED, ET)
UNET_BASE_FEATURES = 32
IMAGE_SIZE = 128          # GPU can handle full resolution

# BraTS label mapping
LABEL_NAMES = {
    0: "Background",
    1: "Necrotic Core (NCR)",
    2: "Edema (ED)",
    3: "Enhancing Tumor (ET)",
}
LABEL_COLORS = {
    1: (255, 0, 0),
    2: (0, 255, 0),
    3: (0, 0, 255),
}

# Training defaults
LEARNING_RATE = 1e-4
BATCH_SIZE = 8
NUM_EPOCHS = 50
WEIGHT_DECAY = 1e-5

# Federated Learning
FL_SERVER_ADDRESS = "0.0.0.0:8080"
FL_NUM_ROUNDS = 10
FL_MIN_CLIENTS = 2
FL_FRACTION_FIT = 1.0
FL_DP_NOISE_SCALE = 0.01

# Flask
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500 MB