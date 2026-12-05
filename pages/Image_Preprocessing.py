"""Module 3 Page: Image & Raster Preprocessing."""

import cv2
import numpy as np
import streamlit as st

from config import IMAGE_SIZE
from src.preprocessing import (
    normalize_image,
    preprocess_for_cnn,
    preprocess_raster_band,
    resize_image,
)
from src.ui_helpers import render_page_header

INTERPOLATION_OPTIONS = {
    "Area (cv2.INTER_AREA - Best for downsampling)": cv2.INTER_AREA,
    "Bilinear (cv2.INTER_LINEAR)": cv2.INTER_LINEAR,
    "Bicubic (cv2.INTER_CUBIC)": cv2.INTER_CUBIC,
}


def render() -> None:
    render_page_header(
        title="🧪 Image & Raster Preprocessing",
        subtitle=(
            "Inspect resizing, RGB channel normalization, and multispectral band cleaning "
            "before passing imagery to the CNN or NDVI pipelines."
        ),
    )

    rgb_img = st.session_state.get("active_rgb_image")
    raster_bands = st.session_state.get("active_raster_bands")
    meta = st.session_state.get("active_metadata") or {}

    if rgb_img is None:
        st.warning(
            "No active image is loaded. Please go to **Satellite Image Upload** first "
            "to upload an image or load a sample file."
        )
        return

    st.markdown("### Preprocessing Controls")
    c1, c2, c3 = st.columns(3)
    with c1:
        target_dim = st.selectbox(
            "Target Resize Dimensions (W × H)",
            options=[64, 128, 224],
            index=0,
            help="EuroSAT CNN expects 64×64 RGB inputs by default.",
        )
    with c2:
        interp_label = st.selectbox(
            "Resampling Interpolation",
            options=list(INTERPOLATION_OPTIONS.keys()),
            index=0,
        )
    with c3:
        norm_mode = st.selectbox(
            "Normalization Strategy",
            options=["unit", "zscore"],
            format_func=lambda m: "Unit Scaling [0.0, 1.0]" if m == "unit" else "Z-Score Standardization",
        )

    resized = resize_image(
        rgb_img,
        target_size=(target_dim, target_dim),
        interpolation=INTERPOLATION_OPTIONS[interp_label],
    )
    normalized = normalize_image(resized, mode=norm_mode)

    # For display when z-score is selected, linearly map to [0, 1] for visualization only
    if norm_mode == "zscore":
        n_min, n_max = float(np.min(normalized)), float(np.max(normalized))
        display_norm = (normalized - n_min) / (n_max - n_min + 1e-8)
    else:
        display_norm = normalized

    col_orig, col_proc = st.columns(2)
    with col_orig:
        st.markdown("#### Original Image / RGB Composite")
        st.image(rgb_img, use_container_width=True)
        st.caption(
            f"Shape: `{rgb_img.shape}` | dtype: `{rgb_img.dtype}` | "
            f"Range: `[{int(np.min(rgb_img))}, {int(np.max(rgb_img))}]`"
        )

    with col_proc:
        st.markdown(f"#### Processed Image ({target_dim}×{target_dim}, {norm_mode})")
        st.image(display_norm, clamp=True, use_container_width=True)
        st.caption(
            f"Shape: `{normalized.shape}` | dtype: `{normalized.dtype}` | "
            f"Range: `[{float(np.min(normalized)):.3f}, {float(np.max(normalized)):.3f}]`"
        )

    if st.button("Cache Preprocessed CNN Tensor (64×64 Unit Scaled)", type="primary"):
        tensor, preview = preprocess_for_cnn(rgb_img, target_size=IMAGE_SIZE, norm_mode="unit")
        st.session_state["preprocessed_tensor"] = tensor
        st.session_state["preprocessed_preview"] = preview
        st.success(f"Cached CNN input tensor with shape `{tensor.shape}` and dtype `{tensor.dtype}`.")

    if raster_bands is not None:
        st.markdown("---")
        st.markdown("### Multispectral Raster Band Preprocessing")
        num_bands = raster_bands.shape[2]
        band_idx = st.selectbox(
            "Inspect Spectral Band",
            options=list(range(num_bands)),
            format_func=lambda idx: f"Band {idx + 1}",
        )
        scale_dn = st.checkbox("Scale Sentinel-2 DN (0–10000) to Reflectance [0, 1]", value=True)
        cleaned, valid_mask = preprocess_raster_band(
            raster_bands[:, :, band_idx],
            nodata_value=meta.get("nodata"),
            scale_sentinel_dn=scale_dn,
        )
        b_col1, b_col2, b_col3 = st.columns(3)
        b_col1.metric("Valid Pixels", int(np.sum(valid_mask)))
        b_col2.metric("No-Data / Invalid Pixels", int(np.sum(~valid_mask)))
        b_col3.metric(
            "Cleaned Band Mean",
            f"{float(np.nanmean(cleaned)):.4f}" if np.any(valid_mask) else "N/A",
        )


render()
