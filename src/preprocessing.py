"""Image and satellite raster preprocessing utilities.

Handles validation, RGB image loading/resizing/normalization, and GeoTIFF
multispectral raster reading with explicit separation between ordinary RGB
images and genuine multispectral imagery.
"""

from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from config import (
    ALLOWED_GEOTIFF_EXTENSIONS,
    ALLOWED_RGB_EXTENSIONS,
    ALLOWED_UPLOAD_EXTENSIONS,
    IMAGE_SIZE,
    MAX_UPLOAD_SIZE_MB,
    configure_logging,
)

logger = configure_logging()

try:
    import rasterio
    from rasterio.errors import RasterioIOError

    RASTERIO_AVAILABLE = True
except ImportError:  # pragma: no cover - fallback when rasterio isn't installed
    rasterio = None
    RasterioIOError = OSError
    RASTERIO_AVAILABLE = False


class ImageValidationError(ValueError):
    """Raised when an uploaded or local image fails validation."""


def validate_image_file(
    filename: str,
    file_bytes: Optional[bytes] = None,
    max_size_mb: int = MAX_UPLOAD_SIZE_MB,
) -> str:
    """Validate file extension, size, and basic readability.

    Returns:
        Normalized lowercase file extension (e.g., '.png', '.tif').
    """
    if not filename:
        raise ImageValidationError("Filename cannot be empty.")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_UPLOAD_EXTENSIONS))
        raise ImageValidationError(
            f"Unsupported file extension '{ext}'. Allowed formats: {allowed}."
        )

    if file_bytes is not None:
        if len(file_bytes) == 0:
            raise ImageValidationError("Uploaded file is empty (0 bytes).")
        size_mb = len(file_bytes) / (1024 * 1024)
        if size_mb > max_size_mb:
            raise ImageValidationError(
                f"File size ({size_mb:.2f} MB) exceeds the {max_size_mb} MB limit."
            )

    return ext


def is_geotiff_extension(filename_or_path: Union[str, Path]) -> bool:
    """Return True if the filename has a GeoTIFF extension."""
    return Path(filename_or_path).suffix.lower() in ALLOWED_GEOTIFF_EXTENSIONS


def is_rgb_extension(filename_or_path: Union[str, Path]) -> bool:
    """Return True if the filename has a standard RGB image extension."""
    return Path(filename_or_path).suffix.lower() in ALLOWED_RGB_EXTENSIONS


def load_rgb_image(source: Union[str, Path, bytes]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load an RGB image from a path or raw bytes into a uint8 (H, W, 3) array.

    RGBA or grayscale images are cleanly converted to 3-channel RGB.
    """
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise ImageValidationError(f"Image file not found: {path}")
            pil_img = Image.open(path)
            filename = path.name
        elif isinstance(source, (bytes, bytearray)):
            pil_img = Image.open(BytesIO(source))
            filename = "uploaded_bytes"
        else:
            raise ImageValidationError("Unsupported image source type.")

        with pil_img:
            pil_img.load()
            original_mode = pil_img.mode
            original_format = pil_img.format or "Unknown"
            exif_data = {}
            if hasattr(pil_img, "info") and isinstance(pil_img.info, dict):
                for key, val in pil_img.info.items():
                    if isinstance(val, (str, int, float)):
                        exif_data[str(key)] = val

            rgb_img = pil_img.convert("RGB")
            array = np.asarray(rgb_img, dtype=np.uint8)
    except UnidentifiedImageError as exc:
        raise ImageValidationError(
            "File could not be decoded as a valid image. Please upload a valid JPG, PNG, or GeoTIFF."
        ) from exc
    except OSError as exc:
        raise ImageValidationError(f"Failed to read image file: {exc}") from exc

    if array.ndim != 3 or array.shape[2] != 3 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ImageValidationError(f"Invalid RGB image dimensions: {array.shape}")

    metadata = {
        "source": filename,
        "image_type": "RGB",
        "width": int(array.shape[1]),
        "height": int(array.shape[0]),
        "channels": int(array.shape[2]),
        "original_mode": original_mode,
        "format": original_format,
        "dtype": str(array.dtype),
        "has_nir_band": False,
        "extra": exif_data,
    }
    return array, metadata


def load_geotiff_image(
    source: Union[str, Path, bytes],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load a GeoTIFF raster using rasterio.

    Returns:
        bands_hwc: NumPy array of shape (H, W, Bands) in float32.
        metadata: Dictionary containing CRS, transform, bounds, nodata, and band count.
    """
    if not RASTERIO_AVAILABLE:
        raise RuntimeError(
            "rasterio is required to read GeoTIFF satellite files. Install it with 'pip install rasterio'."
        )

    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise ImageValidationError(f"GeoTIFF file not found: {path}")
            dataset_cm = rasterio.open(path)
            source_name = path.name
        elif isinstance(source, (bytes, bytearray)):
            memfile = rasterio.MemoryFile(bytes(source))
            dataset_cm = memfile.open()
            source_name = "uploaded_geotiff"
        else:
            raise ImageValidationError("Unsupported GeoTIFF source type.")

        with dataset_cm as src:
            data_chw = src.read().astype(np.float32)  # (Bands, H, W)
            if data_chw.ndim != 3 or data_chw.shape[0] == 0:
                raise ImageValidationError("GeoTIFF contains no valid raster bands.")

            # Transpose from (Bands, H, W) to (H, W, Bands)
            bands_hwc = np.transpose(data_chw, (1, 2, 0))
            nodata_val = src.nodata

            metadata = {
                "source": source_name,
                "image_type": "Multispectral GeoTIFF"
                if src.count >= 4
                else "GeoTIFF Raster",
                "width": int(src.width),
                "height": int(src.height),
                "channels": int(src.count),
                "dtype": str(src.dtypes[0]) if src.dtypes else "float32",
                "crs": str(src.crs) if src.crs else "Unspecified",
                "bounds": [float(v) for v in src.bounds] if src.bounds else None,
                "nodata": float(nodata_val) if nodata_val is not None else None,
                "descriptions": list(src.descriptions),
                "has_nir_band": bool(src.count >= 4),
            }
            return bands_hwc, metadata
    except RasterioIOError as exc:
        raise ImageValidationError(f"Invalid or corrupted GeoTIFF file: {exc}") from exc


def create_rgb_preview_from_raster(
    bands_hwc: np.ndarray,
    red_idx: int = 2,
    green_idx: int = 1,
    blue_idx: int = 0,
    nodata_value: Optional[float] = None,
) -> np.ndarray:
    """Create a uint8 (H, W, 3) RGB preview from a multi-band raster using percentile stretching.

    Defaults assume Sentinel-2 4-band ordering: Band 1=Blue (0), Band 2=Green (1),
    Band 3=Red (2), Band 4=NIR (3). Falls back gracefully for 1- or 3-band rasters.
    """
    if bands_hwc.ndim != 3 or bands_hwc.shape[2] == 0:
        raise ImageValidationError("Raster must have shape (H, W, Bands).")

    num_bands = bands_hwc.shape[2]
    if num_bands == 1:
        rgb = np.repeat(bands_hwc[:, :, :1], 3, axis=2)
    elif num_bands == 2:
        rgb = np.stack([bands_hwc[:, :, 0], bands_hwc[:, :, 1], bands_hwc[:, :, 0]], axis=2)
    elif num_bands == 3:
        rgb = bands_hwc[:, :, :3].copy()
    else:
        indices = [
            min(red_idx, num_bands - 1),
            min(green_idx, num_bands - 1),
            min(blue_idx, num_bands - 1),
        ]
        rgb = bands_hwc[:, :, indices].copy()

    rgb = rgb.astype(np.float32)
    if nodata_value is not None:
        rgb[rgb == nodata_value] = np.nan

    preview = np.zeros_like(rgb, dtype=np.uint8)
    for ch in range(3):
        band = rgb[:, :, ch]
        valid = np.isfinite(band)
        if not np.any(valid):
            continue
        valid_vals = band[valid]
        low = float(np.percentile(valid_vals, 2))
        high = float(np.percentile(valid_vals, 98))
        if high <= low:
            high = float(np.max(valid_vals))
            low = float(np.min(valid_vals))
        if high > low:
            scaled = np.clip((band - low) / (high - low), 0.0, 1.0)
        else:
            scaled = np.zeros_like(band)
        scaled = np.nan_to_num(scaled, nan=0.0)
        preview[:, :, ch] = (scaled * 255.0).astype(np.uint8)

    return preview


def resize_image(
    image: np.ndarray,
    target_size: Tuple[int, int] = IMAGE_SIZE,
    interpolation: int = cv2.INTER_AREA,
) -> np.ndarray:
    """Resize an image array (H, W, C) to target_size=(width, height)."""
    if image is None or image.size == 0:
        raise ImageValidationError("Cannot resize an empty image.")
    if target_size[0] <= 0 or target_size[1] <= 0:
        raise ImageValidationError(f"Invalid target size: {target_size}")

    # cv2.resize expects (width, height)
    resized = cv2.resize(image, (target_size[0], target_size[1]), interpolation=interpolation)
    return resized


def normalize_image(image: np.ndarray, mode: str = "unit") -> np.ndarray:
    """Normalize pixel intensities to float32.

    Args:
        image: Input image array.
        mode:
            'unit' -> scales [0, 255] into [0.0, 1.0] (or preserves [0, 1] float arrays).
            'zscore' -> zero mean, unit variance per image.
    """
    if image is None or image.size == 0:
        raise ImageValidationError("Cannot normalize an empty image.")

    arr = image.astype(np.float32)
    if mode == "unit":
        max_val = float(np.nanmax(arr)) if arr.size > 0 else 0.0
        if max_val > 1.0:
            arr = arr / 255.0
        return np.clip(arr, 0.0, 1.0)
    if mode == "zscore":
        mean = float(np.nanmean(arr))
        std = float(np.nanstd(arr))
        if std < 1e-6:
            return arr - mean
        return (arr - mean) / std

    raise ValueError(f"Unsupported normalization mode '{mode}'. Use 'unit' or 'zscore'.")


def preprocess_raster_band(
    band: np.ndarray,
    nodata_value: Optional[float] = None,
    scale_sentinel_dn: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clean a single satellite raster band and return (cleaned_float32, valid_mask).

    Handles nodata markers, NaN/Inf values, and optional Sentinel-2 L2A DN scaling
    (0-10000 -> 0.0-1.0 reflectance).
    """
    if band is None or band.ndim != 2 or band.size == 0:
        raise ImageValidationError("Raster band must be a non-empty 2D array.")

    arr = band.astype(np.float32).copy()
    valid_mask = np.isfinite(arr)

    if nodata_value is not None:
        valid_mask &= arr != float(nodata_value)

    if scale_sentinel_dn and np.any(valid_mask):
        max_valid = float(np.max(arr[valid_mask]))
        if max_valid > 1.5:
            # Sentinel-2 surface reflectance products are commonly scaled by 10,000
            divisor = 10000.0 if max_valid > 255.0 else 255.0
            arr = arr / divisor

    arr[~valid_mask] = np.nan
    return arr, valid_mask


def preprocess_for_cnn(
    image: np.ndarray,
    target_size: Tuple[int, int] = IMAGE_SIZE,
    norm_mode: str = "unit",
) -> Tuple[np.ndarray, np.ndarray]:
    """Prepare an RGB image for CNN inference.

    Returns:
        batch_tensor: Shape (1, H, W, 3) float32 normalized tensor.
        processed_preview: Shape (H, W, 3) float32 normalized image for visualization.
    """
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    elif image.ndim == 3 and image.shape[2] > 3:
        image = image[:, :, :3]
    elif image.ndim != 3 or image.shape[2] != 3:
        raise ImageValidationError(
            f"CNN preprocessing expects a 3-channel RGB image, got shape {image.shape}."
        )

    resized = resize_image(image, target_size=target_size)
    normalized = normalize_image(resized, mode=norm_mode)
    batch_tensor = np.expand_dims(normalized, axis=0)
    return batch_tensor, normalized


def extract_image_metadata(
    image: np.ndarray, extra_meta: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Build a standardized metadata summary dictionary for UI display and DB storage."""
    h, w = image.shape[:2]
    c = image.shape[2] if image.ndim == 3 else 1
    summary = {
        "width": int(w),
        "height": int(h),
        "channels": int(c),
        "dtype": str(image.dtype),
        "min_pixel": float(np.nanmin(image)),
        "max_pixel": float(np.nanmax(image)),
        "mean_pixel": float(np.nanmean(image)),
    }
    if extra_meta:
        summary.update(extra_meta)
    return summary
