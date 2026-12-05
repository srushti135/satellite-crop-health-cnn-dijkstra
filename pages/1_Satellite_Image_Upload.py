"""Page 1: Satellite Image Upload & Validation."""

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import streamlit as st

from config import ALLOWED_UPLOAD_EXTENSIONS, MAX_UPLOAD_SIZE_MB, SAMPLE_DATA_DIR
from database import create_analysis_record
from src.data_loader import ensure_sample_assets
from src.preprocessing import (
    ImageValidationError,
    create_rgb_preview_from_raster,
    extract_image_metadata,
    is_geotiff_extension,
    load_geotiff_image,
    load_rgb_image,
    validate_image_file,
)
from src.ui_helpers import render_page_header


def _activate_loaded_image(
    filename: str,
    rgb_preview: np.ndarray,
    metadata: Dict[str, Any],
    raster_bands: Optional[np.ndarray] = None,
) -> int:
    """Store loaded image in session state, reset downstream results, and create DB record."""
    st.session_state["active_filename"] = filename
    st.session_state["active_image_type"] = metadata.get("image_type", "RGB")
    st.session_state["active_rgb_image"] = rgb_preview
    st.session_state["active_raster_bands"] = raster_bands
    st.session_state["active_metadata"] = metadata

    # Clear stale downstream computations from any previous image
    st.session_state["preprocessed_tensor"] = None
    st.session_state["preprocessed_preview"] = None
    st.session_state["cnn_prediction"] = None
    st.session_state["ndvi_result"] = None
    st.session_state["zone_grid_result"] = None
    st.session_state["dijkstra_result"] = None

    analysis_id = create_analysis_record(
        filename=filename,
        image_type=metadata.get("image_type", "RGB"),
        width=metadata.get("width"),
        height=metadata.get("height"),
        channels=metadata.get("channels"),
        status="Uploaded",
    )
    st.session_state["active_analysis_id"] = analysis_id
    return analysis_id


def render() -> None:
    render_page_header(
        title="📤 Satellite Image Upload",
        subtitle=(
            "Upload RGB satellite tiles (JPG, JPEG, PNG) for CNN land-use classification, "
            "or multispectral GeoTIFFs (.tif, .tiff) with Red + NIR bands for NDVI analysis."
        ),
    )

    sample_paths = ensure_sample_assets()

    st.markdown("### Option A: Upload Your Own Satellite File")
    uploaded_file = st.file_uploader(
        f"Supported formats: {', '.join(sorted(ALLOWED_UPLOAD_EXTENSIONS))} (max {MAX_UPLOAD_SIZE_MB} MB)",
        type=[ext.lstrip(".") for ext in sorted(ALLOWED_UPLOAD_EXTENSIONS)],
        help="Ordinary RGB images are used for CNN land-use classification only; NDVI requires a multispectral GeoTIFF with NIR.",
    )

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        try:
            ext = validate_image_file(uploaded_file.name, raw_bytes)
            if is_geotiff_extension(ext):
                bands_hwc, meta = load_geotiff_image(raw_bytes)
                rgb_preview = create_rgb_preview_from_raster(
                    bands_hwc, nodata_value=meta.get("nodata")
                )
                full_meta = extract_image_metadata(bands_hwc, meta)
                raster_bands = bands_hwc
            else:
                rgb_preview, meta = load_rgb_image(raw_bytes)
                full_meta = extract_image_metadata(rgb_preview, meta)
                raster_bands = None

            col_prev, col_meta = st.columns([1.2, 1])
            with col_prev:
                st.image(
                    rgb_preview,
                    caption=f"Preview: {uploaded_file.name} ({full_meta['image_type']})",
                    use_container_width=True,
                )
            with col_meta:
                st.markdown("#### File Metadata & Dimensions")
                st.write(f"**Filename:** `{uploaded_file.name}`")
                st.write(f"**Image Type:** `{full_meta['image_type']}`")
                st.write(
                    f"**Dimensions:** `{full_meta['width']} px × {full_meta['height']} px × {full_meta['channels']} ch`"
                )
                st.write(f"**Has NIR Band for NDVI:** `{'Yes' if full_meta.get('has_nir_band') else 'No'}`")
                if "crs" in full_meta:
                    st.write(f"**CRS:** `{full_meta['crs']}`")
                if "nodata" in full_meta:
                    st.write(f"**No-Data Marker:** `{full_meta['nodata']}`")

                if not full_meta.get("has_nir_band"):
                    st.info(
                        "This is an RGB image without a Near-Infrared (NIR) band. "
                        "It is valid for CNN land-use classification, but NDVI will NOT "
                        "be computed from RGB pixels."
                    )

            if st.button("Select Uploaded Image for Analysis", type="primary", use_container_width=True):
                aid = _activate_loaded_image(
                    filename=uploaded_file.name,
                    rgb_preview=rgb_preview,
                    metadata=full_meta,
                    raster_bands=raster_bands,
                )
                st.success(
                    f"Selected '{uploaded_file.name}' (Analysis ID #{aid}). "
                    "Proceed to **Image Preprocessing**, **CNN Classification**, or **Vegetation Health Analysis**."
                )

        except (ImageValidationError, RuntimeError, Exception) as exc:
            st.error(f"Upload validation failed: {exc}")

    st.markdown("---")
    st.markdown("### Option B: Load Built-In Sample Datasets")
    st.caption(
        "Quickly test the entire workflow using our generated sample RGB tile or "
        "demonstration 4-band Sentinel-2 GeoTIFF (Blue, Green, Red, NIR)."
    )

    s_col1, s_col2 = st.columns(2)
    with s_col1:
        st.markdown("**Sample RGB Satellite Patch**")
        st.caption("3-channel PNG suitable for preprocessing & CNN land-use testing.")
        if st.button("Load Sample RGB Image", use_container_width=True):
            path = Path(sample_paths["sample_rgb"])
            rgb_img, meta = load_rgb_image(path)
            full_meta = extract_image_metadata(rgb_img, meta)
            aid = _activate_loaded_image(path.name, rgb_img, full_meta, raster_bands=None)
            st.success(f"Loaded `{path.name}` as Analysis #{aid}.")

    with s_col2:
        st.markdown("**Demonstration 4-Band Sentinel-2 GeoTIFF**")
        st.caption("Synthetic 4-band GeoTIFF (Blue, Green, Red, NIR) with healthy, stressed, and canal/nodata regions.")
        if st.button("Load Demo Multispectral GeoTIFF", use_container_width=True):
            path = Path(sample_paths["sample_geotiff"])
            bands_hwc, meta = load_geotiff_image(path)
            rgb_preview = create_rgb_preview_from_raster(
                bands_hwc, nodata_value=meta.get("nodata")
            )
            full_meta = extract_image_metadata(bands_hwc, meta)
            aid = _activate_loaded_image(path.name, rgb_preview, full_meta, raster_bands=bands_hwc)
            st.success(f"Loaded `{path.name}` as Analysis #{aid}.")

    # Show currently active image summary if already loaded
    if st.session_state.get("active_rgb_image") is not None:
        st.markdown("---")
        st.markdown("### Currently Selected Image for Analysis")
        c1, c2 = st.columns([1, 1.5])
        with c1:
            st.image(
                st.session_state["active_rgb_image"],
                caption=st.session_state["active_filename"],
                use_container_width=True,
            )
        with c2:
            st.json(st.session_state.get("active_metadata") or {})


render()
