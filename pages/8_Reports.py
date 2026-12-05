"""Page 8: Downloadable CSV & PDF Report Generation."""

import streamlit as st

from database import get_all_analyses, get_analysis_by_id, update_analysis_record
from src.report_generator import (
    METHODOLOGY_AND_LIMITATIONS,
    build_report_filename,
    generate_csv_report,
    generate_pdf_report,
)
from src.ui_helpers import render_page_header


def render() -> None:
    render_page_header(
        title="📄 Downloadable Analysis Reports (CSV & PDF)",
        subtitle=(
            "Export complete, scientifically accurate analysis reports from SQLite records "
            "without fabricating missing metrics."
        ),
    )

    records = get_all_analyses()
    if not records:
        st.info("No analysis records exist yet. Upload and analyze an image first.")
        return

    ids = [r["id"] for r in records]
    active_id = st.session_state.get("active_analysis_id")
    default_idx = ids.index(active_id) if active_id in ids else 0

    selected_id = st.selectbox(
        "Choose Analysis Record to Export",
        options=ids,
        index=default_idx,
        format_func=lambda rid: next(
            (f"#{r['id']} | {r['filename']} | {r['status']} ({r['upload_date']})" for r in records if r["id"] == rid),
            f"#{rid}",
        ),
    )

    record = get_analysis_by_id(int(selected_id))
    if not record:
        st.error("Selected record could not be loaded.")
        return

    st.markdown("### Report Preview")
    c1, c2 = st.columns(2)
    with c1:
        st.write(f"**Analysis ID:** #{record['id']}")
        st.write(f"**Filename:** `{record['filename']}`")
        st.write(f"**Image Type:** {record['image_type']}")
        st.write(f"**Upload Date:** {record['upload_date']}")
        st.write(f"**CNN Land-Use Prediction:** {record['predicted_class'] or 'Not available'}")
        conf_txt = (
            f"{record['confidence'] * 100:.2f}%"
            if record["confidence"] is not None
            else "Not available"
        )
        st.write(f"**CNN Confidence:** {conf_txt}")
    with c2:
        st.write(
            f"**Mean / Min / Max NDVI:** "
            f"{record['mean_ndvi']:.4f} / {record['min_ndvi']:.4f} / {record['max_ndvi']:.4f}"
            if record["mean_ndvi"] is not None
            else "**NDVI Statistics:** Not available"
        )
        st.write(
            f"**Field Zones (Healthy / Moderate / Stressed / Blocked):** "
            f"{record['healthy_zones_count']} / {record['moderate_zones_count']} / "
            f"{record['stressed_zones_count']} / {record['blocked_zones_count']}"
        )
        st.write(f"**Start Cell:** {record['start_cell'] or 'Not available'}")
        st.write(f"**Nearest Healthy Destination:** {record['end_cell'] or 'Not available'}")
        st.write(
            f"**Shortest Route Cost:** {record['route_cost']:.4f}"
            if record["route_cost"] is not None
            else "**Shortest Route Cost:** Not available"
        )
        st.write(f"**Cells Traversed:** {record['cells_traversed'] or 'Not available'}")

    with st.expander("Methodology & Scientific Limitations Included in Report"):
        st.text(METHODOLOGY_AND_LIMITATIONS)

    csv_path = build_report_filename(record, "csv")
    pdf_path = build_report_filename(record, "pdf")

    csv_bytes = generate_csv_report(record)
    pdf_bytes = generate_pdf_report(record)

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            label="Download CSV Report",
            data=csv_bytes,
            file_name=csv_path.name,
            mime="text/csv",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            label="Download PDF Report",
            data=pdf_bytes,
            file_name=pdf_path.name,
            mime="application/pdf",
            use_container_width=True,
        )
    with d3:
        if st.button("Archive Reports to Workspace & DB", use_container_width=True):
            generate_csv_report(record, save_path=csv_path)
            generate_pdf_report(record, save_path=pdf_path)
            update_analysis_record(
                int(record["id"]),
                {"report_path": str(pdf_path), "status": "Completed"},
            )
            st.success(f"Saved reports to `{pdf_path.parent}` and updated SQLite record.")


render()
