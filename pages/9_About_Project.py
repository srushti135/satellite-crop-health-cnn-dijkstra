"""Page 9: Project Architecture, Scientific Integrity & Documentation."""

import streamlit as st

from config import EUROSAT_CLASSES, PROJECT_TITLE
from src.ui_helpers import render_page_header


def render() -> None:
    render_page_header(
        title="ℹ️ About Project & Methodology",
        subtitle=PROJECT_TITLE,
    )

    st.markdown("### 1. Project Overview & Reproducible Reconstruction Note")
    st.write(
        "This system is an academically rigorous, reproducible implementation inspired by "
        "the internship project goal: *CNN-based satellite monitoring combined with "
        "Dijkstra's shortest-path algorithm for nearest healthy-zone detection*. "
        "Because proprietary internship datasets from Agnirva are not publicly distributed, "
        "this application is documented transparently as a **reproducible reconstruction** "
        "built on verified open geospatial and machine learning methods."
    )

    st.markdown("### 2. Scientific Separation of Tasks")
    st.markdown(
        f"""
        - **CNN Land-Use Classification (`giswqs/EuroSAT_RGB`):** EuroSAT contains 27,000 Sentinel-2 RGB
          tiles labeled across 10 land-use/land-cover categories (`{', '.join(EUROSAT_CLASSES)}`).
          It does **not** contain crop disease labels, so the CNN strictly predicts land-use classes.
        - **Multispectral Vegetation Health (NDVI):** Vegetation stress indicators require both Red and
          Near-Infrared (NIR) bands (`NDVI = (NIR - RED) / (NIR + RED)`). Ordinary RGB images lack NIR
          data, so this system never fabricates NDVI from RGB images.
        - **Field Zone Segmentation & Thresholds:** Healthy, Moderate, Stressed, and Blocked zones are
          derived from configurable NDVI thresholds and clearly reflect greenness/vigor signals rather
          than confirmed pathological crop disease diagnoses.
        - **Manual Dijkstra Shortest-Path Prototype:** Implemented directly in Python using `heapq`
          (min-heap priority queue) over a weighted grid graph. It demonstrates optimal multi-target
          nearest healthy-zone routing while clearly noting that real-world field navigation requires
          geo-referenced terrain and obstacle surveys.
        """
    )

    st.markdown("### 3. Technology Stack")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            - **Language:** Python 3.10 / 3.11
            - **Deep Learning:** TensorFlow & Keras (CPU-compatible)
            - **Evaluation:** Scikit-learn (Precision, Recall, F1, Confusion Matrix)
            - **Image & Raster GIS:** OpenCV, Pillow, Rasterio (GeoTIFF)
            """
        )
    with c2:
        st.markdown(
            """
            - **Routing Algorithm:** Manual Python Dijkstra with `heapq`
            - **Visualization:** Plotly & Matplotlib
            - **Frontend:** Streamlit Multipage Dashboard
            - **Persistence & Reports:** SQLite, CSV, PDF (`fpdf2`), Pytest
            """
        )


render()
