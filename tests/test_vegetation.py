"""Unit tests for multispectral NDVI computation and healthy-zone segmentation."""

import numpy as np
import pytest

from src.healthy_zone import ZONE_BLOCKED, ZONE_HEALTHY, ZONE_STRESSED, detect_field_zones_from_ndvi
from src.vegetation_analysis import (
    MultispectralBandError,
    classify_vegetation_signals,
    compute_ndvi,
    compute_ndvi_statistics,
    validate_multispectral_bands,
)


def test_compute_ndvi_and_zero_denominator():
    # Pixel (0,0): Red=0.2, NIR=0.6 -> NDVI = 0.4 / 0.8 = 0.5
    # Pixel (0,1): Red=0.0, NIR=0.0 -> zero denominator -> NaN
    # Pixel (1,0): Red=0.4, NIR=0.2 -> NDVI = -0.2 / 0.6 = -0.3333
    # Pixel (1,1): nodata=-9999 -> NaN
    red = np.array([[0.2, 0.0], [0.4, -9999.0]], dtype=np.float32)
    nir = np.array([[0.6, 0.0], [0.2, -9999.0]], dtype=np.float32)

    ndvi, valid_mask = compute_ndvi(red, nir, nodata_value=-9999.0, scale_sentinel_dn=False)
    assert bool(valid_mask[0, 0]) is True
    assert bool(valid_mask[0, 1]) is False
    assert bool(valid_mask[1, 0]) is True
    assert bool(valid_mask[1, 1]) is False

    assert np.isclose(ndvi[0, 0], 0.5, atol=1e-5)
    assert np.isnan(ndvi[0, 1])
    assert np.isclose(ndvi[1, 0], -1.0 / 3.0, atol=1e-5)
    assert np.isnan(ndvi[1, 1])

    stats = compute_ndvi_statistics(ndvi)
    assert stats["valid_pixels"] == 2
    assert stats["invalid_pixels"] == 2


def test_validate_multispectral_bands_rejects_invalid():
    with pytest.raises(MultispectralBandError):
        validate_multispectral_bands(num_channels=1, red_band_index=0, nir_band_index=1)

    with pytest.raises(MultispectralBandError):
        validate_multispectral_bands(num_channels=4, red_band_index=2, nir_band_index=2)


def test_classify_vegetation_and_zone_grid():
    ndvi = np.array(
        [
            [0.05, 0.05, 0.75, 0.75],
            [0.08, 0.08, 0.72, 0.72],
            [np.nan, np.nan, 0.35, 0.35],
            [np.nan, np.nan, 0.35, 0.35],
        ],
        dtype=np.float32,
    )
    cls_res = classify_vegetation_signals(ndvi, low_threshold=0.2, moderate_threshold=0.5)
    assert cls_res["counts"]["Low Vegetation Signal"] == 4
    assert cls_res["counts"]["High Vegetation Signal"] == 4
    assert cls_res["counts"]["Invalid / No-Data"] == 4

    zones = detect_field_zones_from_ndvi(
        ndvi, grid_rows=2, grid_cols=2, stressed_threshold=0.2, healthy_threshold=0.5
    )
    assert zones["zone_matrix"][0][0] == ZONE_STRESSED
    assert zones["zone_matrix"][0][1] == ZONE_HEALTHY
    assert zones["zone_matrix"][1][0] == ZONE_BLOCKED
