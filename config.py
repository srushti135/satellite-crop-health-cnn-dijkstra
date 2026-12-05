"""Central configuration for the Satellite Crop Health & Route Planning System."""

import logging
from pathlib import Path

# ---------------------------------------------------------------------------
# Directory Paths (relative to project root, no hardcoded absolute paths)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"

MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
REPORTS_DIR = BASE_DIR / "reports"

# Ensure critical directories exist at runtime
for _directory in (
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SAMPLE_DATA_DIR,
    MODELS_DIR,
    ASSETS_DIR,
    REPORTS_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Database & Model Artifact Paths
# ---------------------------------------------------------------------------
DB_PATH = DATA_DIR / "analysis_history.db"

MODEL_PATH = MODELS_DIR / "eurosat_cnn.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
TRAINING_HISTORY_PATH = MODELS_DIR / "training_history.json"
EVALUATION_METRICS_PATH = MODELS_DIR / "evaluation_metrics.json"

EUROSAT_HF_DATASET_ID = "giswqs/EuroSAT_RGB"
EUROSAT_LOCAL_DIR = RAW_DATA_DIR / "EuroSAT_RGB"

# Official 10 land-use classes in EuroSAT RGB
EUROSAT_CLASSES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

# ---------------------------------------------------------------------------
# Reproducibility & CNN Hyperparameters
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
IMAGE_SIZE = (64, 64)  # Native EuroSAT RGB resolution (64x64)
IMAGE_CHANNELS = 3
BATCH_SIZE = 32
DEFAULT_EPOCHS = 15
DEV_EPOCHS = 3
DEV_MAX_SAMPLES_PER_CLASS = 100
LEARNING_RATE = 1e-3

TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# ---------------------------------------------------------------------------
# Image Upload & Preprocessing Constraints
# ---------------------------------------------------------------------------
ALLOWED_RGB_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_GEOTIFF_EXTENSIONS = {".tif", ".tiff"}
ALLOWED_UPLOAD_EXTENSIONS = ALLOWED_RGB_EXTENSIONS | ALLOWED_GEOTIFF_EXTENSIONS
MAX_UPLOAD_SIZE_MB = 100

# ---------------------------------------------------------------------------
# Vegetation Analysis (NDVI) Defaults
# ---------------------------------------------------------------------------
DEFAULT_NDVI_LOW_THRESHOLD = 0.20
DEFAULT_NDVI_MODERATE_THRESHOLD = 0.50

# Default grid resolution for healthy/stressed zone segmentation
DEFAULT_GRID_ROWS = 12
DEFAULT_GRID_COLS = 12

# ---------------------------------------------------------------------------
# Dijkstra Route Planning Defaults
# ---------------------------------------------------------------------------
ORTHOGONAL_STEP_COST = 1.0
DIAGONAL_STEP_COST = 1.4142135623730951  # sqrt(2)

# Optional terrain traversal multipliers by zone state
DEFAULT_ZONE_PENALTIES = {
    "HEALTHY": 1.0,
    "MODERATE": 1.2,
    "STRESSED": 1.5,
}

# ---------------------------------------------------------------------------
# Project Metadata
# ---------------------------------------------------------------------------
PROJECT_TITLE = (
    "Satellite-Based Crop Health Monitoring and Nearest Healthy-Zone Detection "
    "Using CNN and Dijkstra's Algorithm"
)
SHORT_TITLE = "AgriSat Vision & Route Planner"


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure application-wide logging once and return the package logger."""
    logger = logging.getLogger("agnirva_crop_health")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
