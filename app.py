"""Main Streamlit application entrypoint and Home Dashboard."""

import pandas as pd
import streamlit as st

from config import PROJECT_TITLE, SHORT_TITLE
from database import get_all_analyses, get_dashboard_summary
from src.data_loader import ensure_sample_assets
from src.prediction import is_model_available
from src.ui_helpers import (
    apply_agri_theme,
    init_session_state,
    render_page_header,
    render_sidebar_status,
)
from src.visualization import plot_history_summary_charts

st.set_page_config(
    page_title=SHORT_TITLE,
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_home_dashboard() -> None:
    """Render Module 1: Home Dashboard."""
    render_page_header(
        title=f"🛰️ {PROJECT_TITLE}",
        subtitle=(
            "Reproducible Precision Agriculture & Geospatial Analytics Platform — "
            "CNN Land-Use Classification, Multispectral NDVI Stress Analysis, and "
            "Dijkstra Nearest Healthy-Zone Route Planning"
        ),
    )

    # Ensure sample assets exist on first run for beginner convenience
    ensure_sample_assets()

    summary = get_dashboard_summary()
    records = get_all_analyses(limit=50)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Uploaded Satellite Images", summary["total_uploaded"])
    col2.metric("Analyzed Images", summary["total_analyzed"])
    col3.metric("Candidate Healthy Zones", summary["total_healthy_zones"])
    col4.metric("Candidate Stressed Zones", summary["total_stressed_zones"])

    st.markdown("### System Readiness & Scientific Scope")
    info_col1, info_col2 = st.columns(2)
    with info_col1:
        if is_model_available():
            st.success(
                "Trained EuroSAT CNN model is loaded and ready for satellite "
                "land-use classification."
            )
        else:
            st.warning(
                "Trained EuroSAT CNN model not found yet. Train it on the "
                "**CNN Image Classification** or **Model Performance** page, or via "
                "PowerShell (`python -m src.train --dev --download`)."
            )

    with info_col2:
        st.info(
            "**Scientific Separation:** EuroSAT CNN classifies **land-use categories** "
            "(not crop diseases). Vegetation stress indicators are computed strictly from "
            "**multispectral Red + Near-Infrared (NIR)** bands using NDVI."
        )

    st.markdown("### Interactive Analytics Overview")
    if records:
        class_fig, zone_fig = plot_history_summary_charts(records)
        chart_c1, chart_c2 = st.columns(2)
        with chart_c1:
            st.plotly_chart(class_fig, use_container_width=True)
        with chart_c2:
            st.plotly_chart(zone_fig, use_container_width=True)
    else:
        st.info(
            "No analyses recorded in SQLite yet. Head to **Satellite Image Upload** "
            "to upload an image or load one of the built-in sample datasets."
        )

    st.markdown("### Recent Analysis History")
    if records:
        df = pd.DataFrame(records)[
            [
                "id",
                "filename",
                "upload_date",
                "image_type",
                "predicted_class",
                "confidence",
                "mean_ndvi",
                "healthy_zones_count",
                "stressed_zones_count",
                "route_cost",
                "status",
            ]
        ].head(10)
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.caption("Recent records will appear here once you save your first upload.")

    st.markdown("### Guided End-to-End Workflow")
    st.markdown(
        """
        1. **Satellite Image Upload**: Upload a JPG/PNG satellite tile or a multispectral GeoTIFF (or click a built-in sample).
        2. **Image Preprocessing**: Inspect resizing, RGB conversion, and pixel normalization.
        3. **CNN Image Classification**: Classify EuroSAT land-use categories and confidence scores.
        4. **Vegetation Health Analysis**: Compute genuine NDVI `(NIR - RED) / (NIR + RED)` on multispectral imagery.
        5. **Healthy-Zone Detection**: Segment the field into Green (Healthy), Yellow (Moderate), Red (Stressed), and Grey (Blocked) grid cells.
        6. **Dijkstra Route Finder**: Manually compute the shortest weighted path from an affected cell to the nearest reachable healthy zone.
        7. **Reports & History**: Export downloadable CSV and PDF reports and manage past SQLite records.
        """
    )


def main() -> None:
    apply_agri_theme()
    init_session_state()

    pages = [
        st.Page(render_home_dashboard, title="Home Dashboard", icon="🏠", default=True),
        st.Page("pages/1_Satellite_Image_Upload.py", title="Satellite Image Upload", icon="📤"),
        st.Page("pages/Image_Preprocessing.py", title="Image Preprocessing", icon="🧪"),
        st.Page("pages/2_CNN_Classification.py", title="CNN Image Classification", icon="🧠"),
        st.Page("pages/3_Vegetation_Health.py", title="Vegetation Health Analysis", icon="🌿"),
        st.Page("pages/4_Healthy_Zone_Detection.py", title="Healthy-Zone Detection", icon="🗺️"),
        st.Page("pages/5_Dijkstra_Route_Finder.py", title="Dijkstra Route Finder", icon="🧭"),
        st.Page("pages/6_Model_Performance.py", title="Model Performance", icon="📊"),
        st.Page("pages/7_Analysis_History.py", title="Analysis History", icon="🗄️"),
        st.Page("pages/8_Reports.py", title="Reports", icon="📄"),
        st.Page("pages/9_About_Project.py", title="About Project", icon="ℹ️"),
    ]

    with st.sidebar:
        st.markdown("## 🌾 AgriSat Monitor")
        st.caption("CNN + NDVI + Dijkstra Prototype")

    nav = st.navigation(pages)
    render_sidebar_status()
    nav.run()


if __name__ == "__main__":
    main()
