"""Page 3: Multispectral Vegetation Health Analysis (NDVI)."""

from pathlib import Path

import streamlit as st

from config import DEFAULT_NDVI_LOW_THRESHOLD, DEFAULT_NDVI_MODERATE_THRESHOLD
from database import create_analysis_record, update_analysis_record
from src.data_loader import ensure_sample_assets
from src.preprocessing import (
    create_rgb_preview_from_raster,
    extract_image_metadata,
    load_geotiff_image,
)
from src.ui_helpers import render_page_header
from src.vegetation_analysis import MultispectralBandError, analyze_multispectral_raster
from src.visualization import (
    plot_ndvi_heatmap,
    plot_ndvi_histogram,
    plot_vegetation_signal_breakdown,
)


def render() -> None:
    render_page_header(
        title="🌿 Satellite Vegetation Health Analysis (NDVI)",
        subtitle=(
            "Compute Normalized Difference Vegetation Index (NDVI = (NIR - RED) / (NIR + RED)) "
            "from genuine multispectral Red and Near-Infrared satellite bands."
        ),
    )

    raster_bands = st.session_state.get("active_raster_bands")
    meta = st.session_state.get("active_metadata") or {}

    if raster_bands is None or raster_bands.shape[2] < 2:
        st.error(
            "NDVI cannot be calculated because the current active image does not contain "
            "multispectral Red and Near-Infrared (NIR) bands. Ordinary RGB images (JPG/PNG) "
            "never contain NIR reflectance, so fake NDVI is never computed."
        )
        st.info(
            "Upload a multispectral GeoTIFF (e.g., Sentinel-2 bands) on the Upload page, "
            "or load our clearly labeled **Demonstration 4-Band Sentinel-2 GeoTIFF** below."
        )
        if st.button("Load Demonstration 4-Band Sentinel-2 GeoTIFF", type="primary"):
            sample_tif = Path(ensure_sample_assets()["sample_geotiff"])
            bands_hwc, tif_meta = load_geotiff_image(sample_tif)
            rgb_prev = create_rgb_preview_from_raster(
                bands_hwc, nodata_value=tif_meta.get("nodata")
            )
            full_meta = extract_image_metadata(bands_hwc, tif_meta)
            aid = create_analysis_record(
                filename=sample_tif.name,
                image_type=full_meta["image_type"],
                width=full_meta["width"],
                height=full_meta["height"],
                channels=full_meta["channels"],
                status="Uploaded",
            )
            st.session_state["active_analysis_id"] = aid
            st.session_state["active_filename"] = sample_tif.name
            st.session_state["active_image_type"] = full_meta["image_type"]
            st.session_state["active_rgb_image"] = rgb_prev
            st.session_state["active_raster_bands"] = bands_hwc
            st.session_state["active_metadata"] = full_meta
            st.session_state["ndvi_result"] = None
            st.rerun()
        return

    num_bands = raster_bands.shape[2]
    band_labels = meta.get("descriptions") or [None] * num_bands

    def _band_fmt(idx: int) -> str:
        desc = band_labels[idx] if idx < len(band_labels) and band_labels[idx] else ""
        return f"Band {idx + 1}" + (f" ({desc})" if desc else "")

    st.markdown("### Spectral Band Selection & Threshold Configuration")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        default_red = 2 if num_bands >= 4 else 0
        red_idx = st.selectbox(
            "Red Band",
            options=list(range(num_bands)),
            index=default_red,
            format_func=_band_fmt,
        )
    with col2:
        default_nir = 3 if num_bands >= 4 else min(1, num_bands - 1)
        nir_idx = st.selectbox(
            "NIR Band",
            options=list(range(num_bands)),
            index=default_nir,
            format_func=_band_fmt,
        )
    with col3:
        low_thresh = st.slider(
            "Low Vegetation Threshold",
            min_value=-0.2,
            max_value=0.6,
            value=DEFAULT_NDVI_LOW_THRESHOLD,
            step=0.05,
        )
    with col4:
        mod_thresh = st.slider(
            "High Vegetation Threshold",
            min_value=0.1,
            max_value=0.9,
            value=DEFAULT_NDVI_MODERATE_THRESHOLD,
            step=0.05,
        )

    if st.button("Compute NDVI & Vegetation Indicators", type="primary"):
        if low_thresh >= mod_thresh:
            st.error("Low Vegetation Threshold must be strictly less than High Vegetation Threshold.")
        else:
            try:
                ndvi_res = analyze_multispectral_raster(
                    bands_hwc=raster_bands,
                    red_band_index=red_idx,
                    nir_band_index=nir_idx,
                    nodata_value=meta.get("nodata"),
                    low_threshold=low_thresh,
                    moderate_threshold=mod_thresh,
                )
                st.session_state["ndvi_result"] = ndvi_res
                st.session_state["zone_grid_result"] = None
                st.session_state["dijkstra_result"] = None

                stats = ndvi_res["statistics"]
                aid = st.session_state.get("active_analysis_id")
                if aid is not None:
                    update_analysis_record(
                        aid,
                        {
                            "mean_ndvi": stats["mean_ndvi"],
                            "min_ndvi": stats["min_ndvi"],
                            "max_ndvi": stats["max_ndvi"],
                            "status": "NDVI Analyzed",
                        },
                    )
                st.success("NDVI computation complete and saved to SQLite history.")
            except MultispectralBandError as exc:
                st.error(str(exc))

    ndvi_res = st.session_state.get("ndvi_result")
    if ndvi_res is not None:
        stats = ndvi_res["statistics"]
        cls_info = ndvi_res["classification"]

        st.markdown("---")
        st.markdown("### NDVI Summary Statistics")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Mean NDVI", f"{stats['mean_ndvi']:.4f}" if stats["mean_ndvi"] is not None else "N/A")
        m2.metric("Min NDVI", f"{stats['min_ndvi']:.4f}" if stats["min_ndvi"] is not None else "N/A")
        m3.metric("Max NDVI", f"{stats['max_ndvi']:.4f}" if stats["max_ndvi"] is not None else "N/A")
        m4.metric("Valid Pixels", f"{stats['valid_pixels']:,}")
        m5.metric("No-Data / Masked", f"{stats['invalid_pixels']:,}")

        st.info(cls_info["disclaimer"])

        v1, v2 = st.columns(2)
        with v1:
            st.plotly_chart(plot_ndvi_heatmap(ndvi_res["ndvi"]), use_container_width=True)
        with v2:
            st.plotly_chart(plot_ndvi_histogram(ndvi_res["ndvi"]), use_container_width=True)

        st.plotly_chart(
            plot_vegetation_signal_breakdown(cls_info["counts"]),
            use_container_width=True,
        )


render()
