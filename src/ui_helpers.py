"""Shared Streamlit UI styling, session state initialization, and sidebar widgets."""

import streamlit as st

from database import init_db


def apply_agri_theme() -> None:
    """Inject clean green agricultural technology CSS styling."""
    st.markdown(
        """
        <style>
        /* Main header banner */
        .agri-banner {
            background: linear-gradient(135deg, #1b5e20 0%, #2e7d32 60%, #43a047 100%);
            color: #ffffff;
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 12px rgba(27, 94, 32, 0.18);
        }
        .agri-banner h1, .agri-banner h2, .agri-banner p {
            color: #ffffff !important;
            margin: 0;
        }
        .agri-banner p {
            opacity: 0.92;
            margin-top: 0.35rem;
            font-size: 0.95rem;
        }
        /* Metric cards polish */
        div[data-testid="stMetric"] {
            background-color: #f4faf5;
            border: 1px solid #c8e6c9;
            padding: 0.85rem 1rem;
            border-radius: 10px;
        }
        /* Subtle status badge in sidebar */
        .sidebar-card {
            background-color: #edf7ed;
            border-left: 4px solid #2e7d32;
            padding: 0.7rem 0.85rem;
            border-radius: 6px;
            font-size: 0.86rem;
            margin-top: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initialize all shared Streamlit session state keys safely."""
    init_db()
    defaults = {
        "active_analysis_id": None,
        "active_filename": None,
        "active_image_type": None,
        "active_rgb_image": None,
        "active_raster_bands": None,
        "active_metadata": None,
        "preprocessed_tensor": None,
        "preprocessed_preview": None,
        "cnn_prediction": None,
        "ndvi_result": None,
        "zone_grid_result": None,
        "dijkstra_result": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent green-themed header banner across pages."""
    st.markdown(
        f"""
        <div class="agri-banner">
            <h2>{title}</h2>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_status() -> None:
    """Render active workspace status inside the Streamlit sidebar."""
    with st.sidebar:
        st.markdown("---")
        st.markdown("### Active Session Status")
        filename = st.session_state.get("active_filename")
        aid = st.session_state.get("active_analysis_id")
        img_type = st.session_state.get("active_image_type")

        if filename:
            st.markdown(
                f"""
                <div class="sidebar-card">
                    <b>File:</b> {filename}<br/>
                    <b>Type:</b> {img_type or 'Unknown'}<br/>
                    <b>DB Record ID:</b> #{aid if aid is not None else 'Unsaved'}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("No satellite image loaded yet. Visit **Satellite Image Upload** to start.")

        cnn_pred = st.session_state.get("cnn_prediction")
        if cnn_pred:
            st.caption(
                f"CNN Land-Use: **{cnn_pred['predicted_class']}** "
                f"({cnn_pred['confidence'] * 100:.1f}%)"
            )

        ndvi_res = st.session_state.get("ndvi_result")
        if ndvi_res and ndvi_res["statistics"].get("mean_ndvi") is not None:
            st.caption(
                f"Mean NDVI: **{ndvi_res['statistics']['mean_ndvi']:.3f}**"
            )

        dijk = st.session_state.get("dijkstra_result")
        if dijk and dijk.get("found"):
            st.caption(
                f"Nearest Healthy Route Cost: **{dijk['total_cost']:.2f}**"
            )
