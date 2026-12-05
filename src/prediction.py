"""Inference module for EuroSAT RGB satellite land-use classification."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import (
    CLASS_NAMES_PATH,
    EUROSAT_CLASSES,
    IMAGE_SIZE,
    MODEL_PATH,
    configure_logging,
)
from src.preprocessing import preprocess_for_cnn

logger = configure_logging()

LAND_USE_AGRICULTURAL_CONTEXT = {
    "AnnualCrop": "Seasonal cultivated cropland (e.g., wheat, corn, vegetables).",
    "PermanentCrop": "Perennial agricultural land (e.g., orchards, vineyards).",
    "Pasture": "Managed grassland used for grazing or forage.",
    "HerbaceousVegetation": "Natural grassland, shrub, or herbaceous cover.",
    "Forest": "Dense tree canopy and woodland cover.",
    "River": "Flowing inland water body / riparian corridor.",
    "SeaLake": "Open water surface (lake, reservoir, or coastal water).",
    "Highway": "Major transport corridor / paved infrastructure.",
    "Industrial": "Built-up industrial or commercial complexes.",
    "Residential": "Urban or rural residential settlements.",
}


class ModelNotTrainedError(FileNotFoundError):
    """Raised when CNN inference is requested before a trained model exists."""


def is_model_available(model_path: Path = MODEL_PATH) -> bool:
    """Return True if a trained Keras model exists on disk."""
    return Path(model_path).exists()


def load_trained_model(
    model_path: Path = MODEL_PATH,
    class_names_path: Path = CLASS_NAMES_PATH,
) -> Tuple[Any, List[str]]:
    """Load the saved Keras model and its ordered class label list."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise ModelNotTrainedError(
            "No trained EuroSAT CNN model was found at "
            f"'{model_path}'. Please train the model first using "
            "'python -m src.train --dev --download' (quick CPU mode) or "
            "'python -m src.train --download' (full dataset)."
        )

    import tensorflow as tf

    model = tf.keras.models.load_model(str(model_path))

    if Path(class_names_path).exists():
        class_names = json.loads(Path(class_names_path).read_text(encoding="utf-8"))
    else:
        class_names = list(EUROSAT_CLASSES)

    return model, class_names


def predict_land_use(
    rgb_image: np.ndarray,
    model_path: Path = MODEL_PATH,
    class_names_path: Path = CLASS_NAMES_PATH,
    model_bundle: Optional[Tuple[Any, List[str]]] = None,
) -> Dict[str, Any]:
    """Classify an RGB satellite image tile into EuroSAT land-use categories.

    Returns:
        Dictionary with predicted_class, confidence, probabilities (sorted desc),
        preprocessed_image, context_note, and scientific disclaimer.
    """
    if model_bundle is not None:
        model, class_names = model_bundle
    else:
        model, class_names = load_trained_model(model_path, class_names_path)

    batch_tensor, processed_preview = preprocess_for_cnn(
        rgb_image, target_size=IMAGE_SIZE, norm_mode="unit"
    )
    probs = model.predict(batch_tensor, verbose=0)[0]
    probs = np.asarray(probs, dtype=float)

    if len(probs) != len(class_names):
        class_names = [f"Class_{i}" for i in range(len(probs))]

    top_idx = int(np.argmax(probs))
    predicted_class = class_names[top_idx]
    confidence = float(probs[top_idx])

    sorted_indices = np.argsort(probs)[::-1]
    probability_distribution = {
        class_names[int(i)]: float(probs[int(i)]) for i in sorted_indices
    }

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probability_distribution": probability_distribution,
        "preprocessed_image": processed_preview,
        "context_note": LAND_USE_AGRICULTURAL_CONTEXT.get(
            predicted_class, "Satellite land-use category from EuroSAT."
        ),
        "scientific_disclaimer": (
            "EuroSAT classifies satellite land-use/land-cover categories only. "
            "It does NOT diagnose crop diseases. Use the Vegetation Health Analysis "
            "module with multispectral Red + NIR imagery for vegetation vigor indicators."
        ),
    }
