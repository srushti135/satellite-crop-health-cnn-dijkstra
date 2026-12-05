"""Downloadable CSV and PDF report generator for satellite crop health analyses."""

import csv
import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from fpdf import FPDF

from config import PROJECT_TITLE, REPORTS_DIR, configure_logging

logger = configure_logging()

METHODOLOGY_AND_LIMITATIONS = (
    "Methodology & Scientific Limitations:\n"
    "1. CNN Land-Use Classification: Trained on the EuroSAT RGB dataset (10 land-use "
    "classes). EuroSAT identifies broad land-cover categories (e.g., AnnualCrop, Forest, "
    "Pasture) and does NOT diagnose specific plant or crop diseases.\n"
    "2. Vegetation Health (NDVI): Computed exclusively from multispectral Red and "
    "Near-Infrared (NIR) bands using NDVI = (NIR - RED) / (NIR + RED). Ordinary RGB "
    "photographs lack NIR bands and are never used to fabricate NDVI.\n"
    "3. Vegetation Signal Thresholds: Low/Moderate/High vegetation classifications are "
    "configurable greenness indicators rather than confirmed disease boundaries.\n"
    "4. Route Planning Prototype: Dijkstra's shortest-path algorithm operates over a "
    "segmented grid using a heap-based priority queue. It is a computational prototype "
    "and does not replace GPS field navigation or physical obstacle surveys."
)


def _fmt_value(value: Any, precision: int = 4) -> str:
    """Format values safely without inventing missing metrics."""
    if value is None or value == "":
        return "Not available"
    if isinstance(value, float):
        return f"{value:.{precision}f}"
    return str(value)


def _sanitize_pdf_text(text: str) -> str:
    """Normalize text for built-in PDF Helvetica font (Latin-1 safe)."""
    return text.encode("latin-1", errors="replace").decode("latin-1")


def generate_csv_report(
    analysis_data: Dict[str, Any],
    save_path: Optional[Path] = None,
) -> bytes:
    """Generate a structured CSV report for an analysis record and return UTF-8 bytes."""
    output = io.StringIO()
    writer = csv.writer(output)

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    writer.writerow(["Field", "Value"])
    rows = [
        ("Project Title", PROJECT_TITLE),
        ("Report Generated At", generated_at),
        ("Analysis ID", _fmt_value(analysis_data.get("id"))),
        ("Uploaded Image Filename", _fmt_value(analysis_data.get("filename"))),
        ("Image Type", _fmt_value(analysis_data.get("image_type"))),
        ("Analysis / Upload Date", _fmt_value(analysis_data.get("upload_date"))),
        ("Dimensions (W x H x C)", f"{_fmt_value(analysis_data.get('width'))} x {_fmt_value(analysis_data.get('height'))} x {_fmt_value(analysis_data.get('channels'))}"),
        ("CNN Predicted Land-Use Class", _fmt_value(analysis_data.get("predicted_class"))),
        (
            "CNN Prediction Confidence (%)",
            f"{float(analysis_data['confidence']) * 100:.2f}%"
            if analysis_data.get("confidence") is not None
            else "Not available",
        ),
        ("Mean NDVI", _fmt_value(analysis_data.get("mean_ndvi"))),
        ("Min NDVI", _fmt_value(analysis_data.get("min_ndvi"))),
        ("Max NDVI", _fmt_value(analysis_data.get("max_ndvi"))),
        ("Candidate Healthy Zones", _fmt_value(analysis_data.get("healthy_zones_count"))),
        ("Moderate Vegetation Zones", _fmt_value(analysis_data.get("moderate_zones_count"))),
        ("Candidate Stressed Zones", _fmt_value(analysis_data.get("stressed_zones_count"))),
        ("Blocked / Unavailable Zones", _fmt_value(analysis_data.get("blocked_zones_count"))),
        ("Dijkstra Starting Cell", _fmt_value(analysis_data.get("start_cell"))),
        ("Dijkstra Nearest Healthy Destination", _fmt_value(analysis_data.get("end_cell"))),
        ("Shortest Route Cost", _fmt_value(analysis_data.get("route_cost"))),
        ("Cells Traversed", _fmt_value(analysis_data.get("cells_traversed"))),
        ("Analysis Status", _fmt_value(analysis_data.get("status"))),
        ("Notes", _fmt_value(analysis_data.get("notes"))),
        ("Methodology & Limitations", METHODOLOGY_AND_LIMITATIONS.replace("\n", " | ")),
    ]
    writer.writerows(rows)

    csv_bytes = output.getvalue().encode("utf-8")
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(csv_bytes)
        logger.info("Saved CSV report to %s", save_path)

    return csv_bytes


def generate_pdf_report(
    analysis_data: Dict[str, Any],
    save_path: Optional[Path] = None,
) -> bytes:
    """Generate a formatted PDF report using fpdf2 and return raw PDF bytes."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header banner
    pdf.set_fill_color(30, 86, 49)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 13)
    pdf.multi_cell(0, 8, _sanitize_pdf_text(PROJECT_TITLE), align="C", fill=True)
    pdf.ln(4)

    pdf.set_text_color(40, 40, 40)
    pdf.set_font("Helvetica", "", 9)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    pdf.cell(0, 6, f"Report Generated: {generated_at}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    def _add_section(title: str, items: list[tuple[str, str]]) -> None:
        pdf.set_fill_color(232, 245, 233)
        pdf.set_text_color(27, 94, 32)
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 8, _sanitize_pdf_text(title), fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(30, 30, 30)
        pdf.set_font("Helvetica", "", 10)
        for label, val in items:
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(68, 7, _sanitize_pdf_text(f"{label}:"))
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 7, _sanitize_pdf_text(val))
        pdf.ln(3)

    conf_str = (
        f"{float(analysis_data['confidence']) * 100:.2f}%"
        if analysis_data.get("confidence") is not None
        else "Not available"
    )

    _add_section(
        "1. Satellite Image Metadata",
        [
            ("Analysis ID", _fmt_value(analysis_data.get("id"))),
            ("Uploaded Filename", _fmt_value(analysis_data.get("filename"))),
            ("Image Type", _fmt_value(analysis_data.get("image_type"))),
            ("Analysis Date", _fmt_value(analysis_data.get("upload_date"))),
            (
                "Dimensions (W x H x C)",
                f"{_fmt_value(analysis_data.get('width'))} x {_fmt_value(analysis_data.get('height'))} x {_fmt_value(analysis_data.get('channels'))}",
            ),
            ("Status", _fmt_value(analysis_data.get("status"))),
        ],
    )

    _add_section(
        "2. CNN Satellite Land-Use Classification",
        [
            ("Predicted Land-Use", _fmt_value(analysis_data.get("predicted_class"))),
            ("Prediction Confidence", conf_str),
        ],
    )

    _add_section(
        "3. Multispectral Vegetation Analysis (NDVI)",
        [
            ("Mean NDVI", _fmt_value(analysis_data.get("mean_ndvi"))),
            ("Minimum NDVI", _fmt_value(analysis_data.get("min_ndvi"))),
            ("Maximum NDVI", _fmt_value(analysis_data.get("max_ndvi"))),
        ],
    )

    _add_section(
        "4. Field Zone Summary & Dijkstra Nearest Healthy Route",
        [
            ("Healthy Candidate Zones", _fmt_value(analysis_data.get("healthy_zones_count"))),
            ("Moderate Vegetation Zones", _fmt_value(analysis_data.get("moderate_zones_count"))),
            ("Stressed Candidate Zones", _fmt_value(analysis_data.get("stressed_zones_count"))),
            ("Blocked / Unavailable Cells", _fmt_value(analysis_data.get("blocked_zones_count"))),
            ("Start Location", _fmt_value(analysis_data.get("start_cell"))),
            ("Nearest Healthy Target", _fmt_value(analysis_data.get("end_cell"))),
            ("Shortest Route Cost", _fmt_value(analysis_data.get("route_cost"))),
            ("Cells Traversed", _fmt_value(analysis_data.get("cells_traversed"))),
        ],
    )

    pdf.set_fill_color(245, 245, 245)
    pdf.set_text_color(27, 94, 32)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "5. Methodology & Scientific Limitations", fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(50, 50, 50)
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(0, 5.5, _sanitize_pdf_text(METHODOLOGY_AND_LIMITATIONS))

    raw_out = pdf.output()
    pdf_bytes = bytes(raw_out) if isinstance(raw_out, (bytes, bytearray)) else raw_out.encode("latin-1")

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(pdf_bytes)
        logger.info("Saved PDF report to %s", save_path)

    return pdf_bytes


def build_report_filename(analysis_data: Dict[str, Any], ext: str) -> Path:
    """Return a clean default output path inside reports/."""
    aid = analysis_data.get("id", "session")
    stem = Path(str(analysis_data.get("filename", "analysis"))).stem
    safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem)
    return REPORTS_DIR / f"report_id_{aid}_{safe_stem}.{ext.lstrip('.')}"
