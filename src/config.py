import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_PATH = os.path.join(BASE_DIR, "models", "vision_cnn.pth")

# --- HYPERPARAMETERS ---
IMG_SIZE = 64        # Images will be 64x64 pixels
BATCH_SIZE = 16
EPOCHS = 10          # CNNs learn these simple features quickly
LEARNING_RATE = 0.001
