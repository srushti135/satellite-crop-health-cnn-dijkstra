"""Page 7: SQLite Analysis History Management."""

import pandas as pd
import streamlit as st

from database import delete_analysis_record, get_all_analyses, get_analysis_by_id
from src.ui_helpers import render_page_header


def render() -> None:
    render_page_header(
        title="🗄️ Analysis History (SQLite Database)",
        subtitle="Browse, inspect, select for reporting, or delete stored satellite analysis records.",
    )

    records = get_all_analyses()
    if not records:
        st.info("No analysis records stored in SQLite yet. Upload an image to create your first record.")
        return

    df = pd.DataFrame(records)

    # Filter bar
    f1, f2 = st.columns(2)
    with f1:
        search_text = st.text_input("Filter by filename or predicted class", value="").strip().lower()
    with f2:
        statuses = ["All"] + sorted(df["status"].dropna().unique().tolist())
        status_filter = st.selectbox("Filter by status", options=statuses)

    filtered = df.copy()
    if search_text:
        mask = (
            filtered["filename"].astype(str).str.lower().str.contains(search_text, na=False)
            | filtered["predicted_class"].astype(str).str.lower().str.contains(search_text, na=False)
        )
        filtered = filtered[mask]
    if status_filter != "All":
        filtered = filtered[filtered["status"] == status_filter]

    st.markdown(f"Showing **{len(filtered)}** of **{len(df)}** records")
    st.dataframe(filtered, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### Inspect or Delete a Record")
    record_ids = filtered["id"].tolist() if not filtered.empty else df["id"].tolist()
    selected_id = st.selectbox("Select Analysis ID", options=record_ids)

    selected_record = get_analysis_by_id(int(selected_id))
    if selected_record:
        st.json(selected_record)

        act1, act2 = st.columns(2)
        with act1:
            if st.button("Set as Active Report Record", use_container_width=True):
                st.session_state["active_analysis_id"] = selected_record["id"]
                st.success(f"Analysis ID #{selected_record['id']} selected for Reports.")
        with act2:
            if st.button("Delete Selected Record", type="secondary", use_container_width=True):
                if delete_analysis_record(int(selected_id)):
                    if st.session_state.get("active_analysis_id") == int(selected_id):
                        st.session_state["active_analysis_id"] = None
                    st.success(f"Deleted Analysis ID #{selected_id}.")
                    st.rerun()


render()
