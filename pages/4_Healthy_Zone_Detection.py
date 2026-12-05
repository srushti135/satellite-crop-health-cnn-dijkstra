"""Page 4: Healthy-Zone & Stressed-Zone Field Grid Detection."""

import streamlit as st

from config import (
    DEFAULT_GRID_COLS,
    DEFAULT_GRID_ROWS,
    DEFAULT_NDVI_LOW_THRESHOLD,
    DEFAULT_NDVI_MODERATE_THRESHOLD,
)
from database import update_analysis_record
from src.healthy_zone import (
    ZONE_BLOCKED,
    ZONE_HEALTHY,
    ZONE_MODERATE,
    ZONE_STRESSED,
    create_demonstration_zone_grid,
    detect_field_zones_from_ndvi,
)
from src.ui_helpers import render_page_header
from src.visualization import plot_zone_and_route_grid


def render() -> None:
    render_page_header(
        title="🗺️ Healthy-Zone & Stressed-Zone Detection",
        subtitle=(
            "Divide the field NDVI map into grid cells and classify candidate Healthy (Green), "
            "Moderate (Yellow), Stressed (Red), and Blocked (Grey) zones."
        ),
    )

    ndvi_res = st.session_state.get("ndvi_result")
    has_real_ndvi = ndvi_res is not None

    if has_real_ndvi:
        st.success("Using computed NDVI raster from the **Vegetation Health Analysis** module.")
        use_demo = st.checkbox("Override with synthetic Demonstration Field Grid instead", value=False)
    else:
        st.warning(
            "No multispectral NDVI raster is currently computed. "
            "You can compute NDVI on **Vegetation Health Analysis** first, OR use the "
            "clearly labeled **Demonstration Field Grid** below to test zone segmentation and Dijkstra routing."
        )
        use_demo = True

    st.markdown("### Grid & Threshold Configuration")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        grid_rows = st.slider("Grid Rows", min_value=4, max_value=24, value=DEFAULT_GRID_ROWS)
    with c2:
        grid_cols = st.slider("Grid Columns", min_value=4, max_value=24, value=DEFAULT_GRID_COLS)
    with c3:
        stressed_t = st.slider(
            "Stressed Cutoff (<)",
            min_value=0.0,
            max_value=0.5,
            value=DEFAULT_NDVI_LOW_THRESHOLD,
            step=0.05,
        )
    with c4:
        healthy_t = st.slider(
            "Healthy Cutoff (>=)",
            min_value=0.2,
            max_value=0.85,
            value=DEFAULT_NDVI_MODERATE_THRESHOLD,
            step=0.05,
        )

    if st.button("Detect Candidate Healthy & Stressed Zones", type="primary"):
        if stressed_t >= healthy_t:
            st.error("Stressed Cutoff must be strictly less than Healthy Cutoff.")
        else:
            if use_demo or not has_real_ndvi:
                zone_res = create_demonstration_zone_grid(
                    grid_rows=grid_rows,
                    grid_cols=grid_cols,
                    stressed_threshold=stressed_t,
                    healthy_threshold=healthy_t,
                )
            else:
                zone_res = detect_field_zones_from_ndvi(
                    ndvi=ndvi_res["ndvi"],
                    grid_rows=grid_rows,
                    grid_cols=grid_cols,
                    stressed_threshold=stressed_t,
                    healthy_threshold=healthy_t,
                )

            st.session_state["zone_grid_result"] = zone_res
            st.session_state["dijkstra_result"] = None

            aid = st.session_state.get("active_analysis_id")
            if aid is not None:
                counts = zone_res["counts"]
                update_analysis_record(
                    aid,
                    {
                        "healthy_zones_count": counts[ZONE_HEALTHY],
                        "moderate_zones_count": counts[ZONE_MODERATE],
                        "stressed_zones_count": counts[ZONE_STRESSED],
                        "blocked_zones_count": counts[ZONE_BLOCKED],
                    },
                )
            st.success("Field zone grid generated.")

    zone_res = st.session_state.get("zone_grid_result")
    if zone_res is not None:
        if zone_res.get("is_demonstration"):
            st.info(
                "**Demonstration Mode Active:** Showing a synthetic agricultural grid "
                "for prototype testing (not derived from an uploaded GeoTIFF)."
            )

        counts = zone_res["counts"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Candidate Healthy (Green)", counts[ZONE_HEALTHY])
        k2.metric("Moderate Vegetation (Yellow)", counts[ZONE_MODERATE])
        k3.metric("Candidate Stressed (Red)", counts[ZONE_STRESSED])
        k4.metric("Blocked / No-Data (Grey)", counts[ZONE_BLOCKED])

        fig = plot_zone_and_route_grid(
            zone_matrix=zone_res["zone_matrix"],
            ndvi_grid=zone_res["ndvi_grid"],
            title="Segmented Agricultural Field Zones",
        )
        st.plotly_chart(fig, use_container_width=True)

        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**Candidate Healthy Destination Cells (row, col)**")
            st.write(zone_res["healthy_cells"] or "None detected under current threshold.")
        with d2:
            st.markdown("**Candidate Stressed Cells (row, col)**")
            st.write(zone_res["stressed_cells"] or "None detected under current threshold.")


render()
