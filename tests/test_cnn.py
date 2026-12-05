"""Unit tests for CNN model construction and prediction interface."""

import json
import numpy as np
import pytest

from src.cnn_model import build_eurosat_cnn
from src.prediction import ModelNotTrainedError, load_trained_model, predict_land_use


def test_build_eurosat_cnn_output_shape():
    model = build_eurosat_cnn(input_shape=(64, 64, 3), num_classes=10)
    dummy_input = np.zeros((2, 64, 64, 3), dtype=np.float32)
    preds = model.predict(dummy_input, verbose=0)
    assert preds.shape == (2, 10)
    assert np.allclose(np.sum(preds, axis=1), 1.0, atol=1e-4)


def test_load_trained_model_missing_raises(tmp_path):
    missing_model = tmp_path / "does_not_exist.keras"
    with pytest.raises(ModelNotTrainedError):
        load_trained_model(model_path=missing_model)


def test_predict_land_use_interface(tmp_path):
    class_names = ["AnnualCrop", "Forest", "River"]
    model = build_eurosat_cnn(input_shape=(64, 64, 3), num_classes=len(class_names))
    model_path = tmp_path / "test_cnn.keras"
    cls_path = tmp_path / "class_names.json"
    model.save(str(model_path))
    cls_path.write_text(json.dumps(class_names), encoding="utf-8")

    rgb_img = np.random.randint(0, 256, size=(90, 90, 3), dtype=np.uint8)
    result = predict_land_use(rgb_img, model_path=model_path, class_names_path=cls_path)

    assert result["predicted_class"] in class_names
    assert 0.0 <= result["confidence"] <= 1.0
    assert set(result["probability_distribution"].keys()) == set(class_names)
    assert np.isclose(sum(result["probability_distribution"].values()), 1.0, atol=1e-4)
    assert "does NOT diagnose crop diseases" in result["scientific_disclaimer"]
