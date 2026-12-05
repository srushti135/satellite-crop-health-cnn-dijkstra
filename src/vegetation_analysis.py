"""Multispectral vegetation health analysis using Red and Near-Infrared (NIR) bands.

Scientific Note:
    Genuine NDVI requires both a Red band and a Near-Infrared (NIR) band, such as
    Sentinel-2 Band 4 (Red) and Band 8 (NIR). Ordinary 3-channel RGB photographs
    do NOT contain NIR measurements and must never be used to compute fake NDVI.
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np

from config import (
    DEFAULT_NDVI_LOW_THRESHOLD,
    DEFAULT_NDVI_MODERATE_THRESHOLD,
    configure_logging,
)
from src.preprocessing import preprocess_raster_band

logger = configure_logging()

VEGETATION_SIGNAL_LABELS = {
    0: "Invalid / No-Data",
    1: "Low Vegetation Signal",
    2: "Moderate Vegetation Signal",
    3: "High Vegetation Signal",
}


class MultispectralBandError(ValueError):
    """Raised when required Red or NIR bands are missing or invalid."""


def validate_multispectral_bands(
    num_channels: int,
    red_band_index: int,
    nir_band_index: int,
) -> None:
    """Validate that the raster has enough bands and valid 0-based band indices."""
    if num_channels < 2:
        raise MultispectralBandError(
            "NDVI requires at least 2 spectral bands (Red and NIR). "
            "Single-band images cannot be used."
        )
    if red_band_index == nir_band_index:
        raise MultispectralBandError(
            "Red band index and NIR band index must be different."
        )
    if not (0 <= red_band_index < num_channels) or not (0 <= nir_band_index < num_channels):
        raise MultispectralBandError(
            f"Band indices (Red={red_band_index}, NIR={nir_band_index}) are out of range "
            f"for a raster with {num_channels} bands."
        )


def compute_ndvi(
    red_band: np.ndarray,
    nir_band: np.ndarray,
    nodata_value: Optional[float] = None,
    scale_sentinel_dn: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calculate Normalized Difference Vegetation Index: NDVI = (NIR - RED) / (NIR + RED).

    Safely handles:
        - Zero denominators: pixels where (NIR + RED) == 0 become np.nan.
        - No-data pixels and NaN/Inf inputs: masked out as np.nan.
        - Floating-point range bounds: valid NDVI values are clamped to [-1.0, 1.0].

    Returns:
        ndvi: 2D float32 array with invalid pixels set to np.nan.
        valid_mask: 2D boolean array indicating valid NDVI pixels.
    """
    if red_band is None or nir_band is None:
        raise MultispectralBandError("Both Red and NIR bands are required for NDVI.")
    if red_band.ndim != 2 or nir_band.ndim != 2:
        raise MultispectralBandError(
            f"Red and NIR bands must be 2D arrays, got {red_band.shape} and {nir_band.shape}."
        )
    if red_band.shape != nir_band.shape:
        raise MultispectralBandError(
            f"Red band shape {red_band.shape} does not match NIR band shape {nir_band.shape}."
        )

    red_clean, red_valid = preprocess_raster_band(
        red_band, nodata_value=nodata_value, scale_sentinel_dn=scale_sentinel_dn
    )
    nir_clean, nir_valid = preprocess_raster_band(
        nir_band, nodata_value=nodata_value, scale_sentinel_dn=scale_sentinel_dn
    )

    valid_mask = red_valid & nir_valid
    denominator = nir_clean + red_clean
    numerator = nir_clean - red_clean

    # Zero or near-zero denominator must produce NaN rather than division errors
    nonzero_denom = valid_mask & (np.abs(denominator) > 1e-8)

    ndvi = np.full(red_clean.shape, np.nan, dtype=np.float32)
    ndvi[nonzero_denom] = np.clip(
        numerator[nonzero_denom] / denominator[nonzero_denom], -1.0, 1.0
    )

    final_valid_mask = np.isfinite(ndvi)
    return ndvi, final_valid_mask


def compute_ndvi_statistics(ndvi: np.ndarray) -> Dict[str, Any]:
    """Compute descriptive statistics over valid NDVI pixels."""
    if ndvi is None or ndvi.ndim != 2 or ndvi.size == 0:
        raise MultispectralBandError("NDVI array must be a non-empty 2D array.")

    valid_mask = np.isfinite(ndvi)
    valid_count = int(np.sum(valid_mask))
    total_count = int(ndvi.size)
    invalid_count = total_count - valid_count

    if valid_count == 0:
        return {
            "valid_pixels": 0,
            "invalid_pixels": invalid_count,
            "total_pixels": total_count,
            "mean_ndvi": None,
            "min_ndvi": None,
            "max_ndvi": None,
            "std_ndvi": None,
            "median_ndvi": None,
        }

    vals = ndvi[valid_mask]
    return {
        "valid_pixels": valid_count,
        "invalid_pixels": invalid_count,
        "total_pixels": total_count,
        "mean_ndvi": float(np.mean(vals)),
        "min_ndvi": float(np.min(vals)),
        "max_ndvi": float(np.max(vals)),
        "std_ndvi": float(np.std(vals)),
        "median_ndvi": float(np.median(vals)),
    }


def classify_vegetation_signals(
    ndvi: np.ndarray,
    low_threshold: float = DEFAULT_NDVI_LOW_THRESHOLD,
    moderate_threshold: float = DEFAULT_NDVI_MODERATE_THRESHOLD,
) -> Dict[str, Any]:
    """Group NDVI pixels into configurable vegetation vigor signal categories.

    Categories:
        0 -> Invalid / No-Data
        1 -> Low Vegetation Signal (NDVI < low_threshold)
        2 -> Moderate Vegetation Signal (low_threshold <= NDVI < moderate_threshold)
        3 -> High Vegetation Signal (NDVI >= moderate_threshold)
    """
    if low_threshold >= moderate_threshold:
        raise ValueError(
            f"low_threshold ({low_threshold}) must be strictly less than "
            f"moderate_threshold ({moderate_threshold})."
        )

    valid_mask = np.isfinite(ndvi)
    class_map = np.zeros(ndvi.shape, dtype=np.uint8)

    low_mask = valid_mask & (ndvi < low_threshold)
    mod_mask = valid_mask & (ndvi >= low_threshold) & (ndvi < moderate_threshold)
    high_mask = valid_mask & (ndvi >= moderate_threshold)

    class_map[low_mask] = 1
    class_map[mod_mask] = 2
    class_map[high_mask] = 3

    valid_total = int(np.sum(valid_mask))
    counts = {
        "Invalid / No-Data": int(np.sum(~valid_mask)),
        "Low Vegetation Signal": int(np.sum(low_mask)),
        "Moderate Vegetation Signal": int(np.sum(mod_mask)),
        "High Vegetation Signal": int(np.sum(high_mask)),
    }

    percentages = {
        k: (float(v) / valid_total * 100.0 if valid_total > 0 and k != "Invalid / No-Data" else 0.0)
        for k, v in counts.items()
    }

    return {
        "class_map": class_map,
        "counts": counts,
        "percentages": percentages,
        "low_threshold": float(low_threshold),
        "moderate_threshold": float(moderate_threshold),
        "disclaimer": (
            "Vegetation signal classes reflect configurable NDVI thresholds (greenness/vigor "
            "indicators) and are NOT confirmed crop disease diagnoses. Soil background, "
            "growth stage, moisture, and cloud shadows also affect NDVI."
        ),
    }


def analyze_multispectral_raster(
    bands_hwc: np.ndarray,
    red_band_index: int = 2,
    nir_band_index: int = 3,
    nodata_value: Optional[float] = None,
    low_threshold: float = DEFAULT_NDVI_LOW_THRESHOLD,
    moderate_threshold: float = DEFAULT_NDVI_MODERATE_THRESHOLD,
) -> Dict[str, Any]:
    """Run complete NDVI computation, statistics, and signal classification on a raster."""
    if bands_hwc.ndim != 3:
        raise MultispectralBandError("Expected a 3D raster array of shape (H, W, Bands).")

    validate_multispectral_bands(bands_hwc.shape[2], red_band_index, nir_band_index)

    red_band = bands_hwc[:, :, red_band_index]
    nir_band = bands_hwc[:, :, nir_band_index]

    ndvi, valid_mask = compute_ndvi(
        red_band=red_band,
        nir_band=nir_band,
        nodata_value=nodata_value,
    )
    stats = compute_ndvi_statistics(ndvi)
    classification = classify_vegetation_signals(
        ndvi,
        low_threshold=low_threshold,
        moderate_threshold=moderate_threshold,
    )

    return {
        "ndvi": ndvi,
        "valid_mask": valid_mask,
        "statistics": stats,
        "classification": classification,
        "red_band_index": red_band_index,
        "nir_band_index": nir_band_index,
    }
