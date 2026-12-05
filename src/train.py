"""CPU-friendly CNN training script for EuroSAT RGB satellite land-use classification."""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from config import (
    BATCH_SIZE,
    CLASS_NAMES_PATH,
    DEFAULT_EPOCHS,
    DEV_EPOCHS,
    DEV_MAX_SAMPLES_PER_CLASS,
    EUROSAT_LOCAL_DIR,
    EVALUATION_METRICS_PATH,
    IMAGE_SIZE,
    LEARNING_RATE,
    MODEL_PATH,
    RANDOM_SEED,
    TRAINING_HISTORY_PATH,
    configure_logging,
)
from src.cnn_model import build_eurosat_cnn
from src.data_loader import create_train_val_test_datasets, download_eurosat_dataset, inspect_dataset
from src.evaluation import evaluate_model

logger = configure_logging()


def set_global_seeds(seed: int = RANDOM_SEED) -> None:
    """Fix Python, NumPy, and TensorFlow seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def train_cnn_model(
    dataset_dir: Path = EUROSAT_LOCAL_DIR,
    epochs: Optional[int] = None,
    batch_size: int = BATCH_SIZE,
    dev_mode: bool = False,
    auto_download: bool = False,
    learning_rate: float = LEARNING_RATE,
    model_output_path: Path = MODEL_PATH,
) -> Dict[str, Any]:
    """Train, validate, save, and evaluate the EuroSAT land-use CNN.

    Args:
        dataset_dir: Path to class-organized EuroSAT RGB images.
        epochs: Number of epochs (defaults to DEV_EPOCHS in dev_mode else DEFAULT_EPOCHS).
        batch_size: Mini-batch size.
        dev_mode: If True, caps samples per class for fast CPU verification.
        auto_download: If True and dataset is missing, downloads giswqs/EuroSAT_RGB.
        learning_rate: Adam optimizer learning rate.
        model_output_path: Filepath for saving the best Keras model.

    Returns:
        Dictionary summarizing training history, split sizes, and test evaluation metrics.
    """
    set_global_seeds(RANDOM_SEED)

    info = inspect_dataset(dataset_dir)
    if not info["exists"]:
        if auto_download:
            cap = DEV_MAX_SAMPLES_PER_CLASS if dev_mode else None
            download_eurosat_dataset(output_dir=dataset_dir, max_per_class=cap)
        else:
            raise FileNotFoundError(
                f"EuroSAT dataset not found at '{dataset_dir}'. "
                "Run 'python -m src.data_loader --download' (or pass --download to train.py)."
            )

    chosen_epochs = epochs if epochs is not None else (DEV_EPOCHS if dev_mode else DEFAULT_EPOCHS)

    train_ds, val_ds, test_ds, class_names, split_sizes = create_train_val_test_datasets(
        dataset_dir=dataset_dir,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        dev_mode=dev_mode,
        random_seed=RANDOM_SEED,
    )

    model = build_eurosat_cnn(
        input_shape=(IMAGE_SIZE[1], IMAGE_SIZE[0], 3),
        num_classes=len(class_names),
        learning_rate=learning_rate,
    )

    model_output_path = Path(model_output_path)
    model_output_path.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            filepath=str(model_output_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    logger.info(
        "Starting CNN training (dev_mode=%s, epochs=%d, batch_size=%d)...",
        dev_mode,
        chosen_epochs,
        batch_size,
    )
    history_obj = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=chosen_epochs,
        callbacks=callbacks,
        verbose=1,
    )

    # Ensure the best model is persisted even if checkpoint didn't trigger on edge runs
    if not model_output_path.exists():
        model.save(str(model_output_path))

    # Reload best saved model for honest independent test-set evaluation
    best_model = tf.keras.models.load_model(str(model_output_path))

    CLASS_NAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
    CLASS_NAMES_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    serializable_history = {
        k: [float(v) for v in vals] for k, vals in history_obj.history.items()
    }
    serializable_history["dev_mode"] = dev_mode
    serializable_history["epochs_requested"] = chosen_epochs
    serializable_history["split_sizes"] = split_sizes
    TRAINING_HISTORY_PATH.write_text(
        json.dumps(serializable_history, indent=2), encoding="utf-8"
    )

    metrics = evaluate_model(
        model=best_model,
        test_dataset=test_ds,
        class_names=class_names,
        save_path=EVALUATION_METRICS_PATH,
    )

    logger.info(
        "Training complete. Independent Test Accuracy: %.4f | Macro F1: %.4f",
        metrics["test_accuracy"],
        metrics["macro_f1"],
    )
    return {
        "model_path": str(model_output_path),
        "class_names": class_names,
        "split_sizes": split_sizes,
        "history": serializable_history,
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EuroSAT RGB land-use CNN.")
    parser.add_argument("--dev", action="store_true", help="Run fast CPU development mode.")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Mini-batch size.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Automatically download EuroSAT_RGB if missing.",
    )
    args = parser.parse_args()

    result = train_cnn_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        dev_mode=args.dev,
        auto_download=args.download,
    )
    print(f"Model saved to: {result['model_path']}")
    print(f"Independent Test Accuracy: {result['metrics']['test_accuracy']:.4f}")


if __name__ == "__main__":
    main()
