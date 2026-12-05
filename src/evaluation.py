"""Independent test-set evaluation and metric persistence for the EuroSAT CNN."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from config import (
    EVALUATION_METRICS_PATH,
    TRAINING_HISTORY_PATH,
    configure_logging,
)

logger = configure_logging()


def evaluate_model(
    model: Any,
    test_dataset: Any,
    class_names: List[str],
    save_path: Optional[Path] = EVALUATION_METRICS_PATH,
) -> Dict[str, Any]:
    """Evaluate a trained Keras model on an independent test dataset.

    Computes accuracy, macro/weighted precision, recall, F1-score, confusion matrix,
    and per-class classification report without fabricating any metrics.
    """
    y_true_batches = []
    y_pred_batches = []

    for x_batch, y_batch in test_dataset:
        probs = model.predict(x_batch, verbose=0)
        preds = np.argmax(probs, axis=1)
        y_true_batches.append(y_batch.numpy())
        y_pred_batches.append(preds)

    if not y_true_batches:
        raise ValueError("Test dataset yielded zero batches for evaluation.")

    y_true = np.concatenate(y_true_batches, axis=0)
    y_pred = np.concatenate(y_pred_batches, axis=0)

    label_indices = list(range(len(class_names)))
    acc = float(accuracy_score(y_true, y_pred))

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_indices, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_indices, average="weighted", zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=label_indices).tolist()
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=class_names,
        zero_division=0,
    )

    metrics = {
        "test_samples": int(len(y_true)),
        "class_names": list(class_names),
        "test_accuracy": acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "confusion_matrix": cm,
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
    }

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        logger.info("Saved test evaluation metrics to %s", save_path)

    return metrics


def load_evaluation_artifacts(
    metrics_path: Path = EVALUATION_METRICS_PATH,
    history_path: Path = TRAINING_HISTORY_PATH,
) -> Dict[str, Any]:
    """Load saved evaluation metrics and training history JSON files if present."""
    metrics: Optional[Dict[str, Any]] = None
    history: Optional[Dict[str, Any]] = None

    if Path(metrics_path).exists():
        metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    if Path(history_path).exists():
        history = json.loads(Path(history_path).read_text(encoding="utf-8"))

    return {"metrics": metrics, "history": history}
