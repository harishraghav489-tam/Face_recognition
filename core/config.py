"""Central configuration for the face registration and recognition project."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATABASE_DIR = PROJECT_ROOT / "database"
EMBEDDING_DIR = DATABASE_DIR / "embeddings"
DATABASE_PATH = DATABASE_DIR / "people.db"

MODELS_DIR = PROJECT_ROOT / "models"
YOLO_MODEL_PATH = MODELS_DIR / "yolov11-face.pt"
ARCFACE_MODEL_PATH = MODELS_DIR / "arcface.onnx"

LOG_DIR = PROJECT_ROOT / "logs"
REGISTER_LOG_PATH = LOG_DIR / "register.log"
RECOGNIZE_LOG_PATH = LOG_DIR / "recognize.log"

CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

DETECTION_CONFIDENCE = 0.5
RECOGNITION_THRESHOLD = 0.65
REGISTRATION_SAMPLES = 1
ARCFACE_INPUT_SIZE = (112, 112)
EMBEDDING_DIM = 512

WINDOW_REGISTER = "Face Registration"
WINDOW_RECOGNIZE = "Face Recognition"
