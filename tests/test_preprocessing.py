"""Unit tests for image validation, loading, resizing, and normalization."""

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from src.preprocessing import (
    ImageValidationError,
    normalize_image,
    preprocess_for_cnn,
    preprocess_raster_band,
    resize_image,
    validate_image_file,
    load_rgb_image,
)


def _make_png_bytes(width: int = 32, height: int = 24, mode: str = "RGB") -> bytes:
    arr = np.full((height, width, 3 if mode == "RGB" else 4), 120, dtype=np.uint8)
    img = Image.fromarray(arr, mode=mode)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_validate_image_file_valid_and_invalid():
    png_bytes = _make_png_bytes()
    assert validate_image_file("field.PNG", png_bytes) == ".png"
    assert validate_image_file("scene.tif", b"1234") == ".tif"

    with pytest.raises(ImageValidationError):
        validate_image_file("virus.exe", b"1234")

    with pytest.raises(ImageValidationError):
        validate_image_file("empty.jpg", b"")


def test_load_rgb_image_and_rgba_conversion():
    rgba_bytes = _make_png_bytes(width=40, height=30, mode="RGBA")
    arr, meta = load_rgb_image(rgba_bytes)
    assert arr.shape == (30, 40, 3)
    assert arr.dtype == np.uint8
    assert meta["channels"] == 3
    assert meta["has_nir_band"] is False


def test_load_rgb_image_corrupted_bytes():
    with pytest.raises(ImageValidationError):
        load_rgb_image(b"not-a-valid-image-file")


def test_resize_and_normalize():
    img = np.array([[[0, 127, 255], [255, 0, 127]]], dtype=np.uint8)
    resized = resize_image(img, target_size=(64, 64))
    assert resized.shape == (64, 64, 3)

    norm_unit = normalize_image(resized, mode="unit")
    assert norm_unit.dtype == np.float32
    assert 0.0 <= float(np.min(norm_unit)) <= float(np.max(norm_unit)) <= 1.0


def test_preprocess_for_cnn_tensor_shape():
    img = np.random.randint(0, 256, size=(100, 80, 3), dtype=np.uint8)
    tensor, preview = preprocess_for_cnn(img, target_size=(64, 64))
    assert tensor.shape == (1, 64, 64, 3)
    assert preview.shape == (64, 64, 3)
    assert tensor.dtype == np.float32


def test_preprocess_raster_band_nodata_and_scaling():
    band = np.array([[500.0, 2500.0], [-9999.0, np.nan]], dtype=np.float32)
    cleaned, mask = preprocess_raster_band(band, nodata_value=-9999.0, scale_sentinel_dn=True)
    assert bool(mask[0, 0]) is True
    assert bool(mask[0, 1]) is True
    assert bool(mask[1, 0]) is False
    assert bool(mask[1, 1]) is False
    assert np.isclose(cleaned[0, 1], 0.25, atol=1e-5)
