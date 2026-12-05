"""Page 6: CNN Model Evaluation & Training Performance."""

import pandas as pd
import streamlit as st

from src.evaluation import load_evaluation_artifacts
from src.prediction import is_model_available
from src.ui_helpers import render_page_header
from src.visualization import plot_confusion_matrix, plot_training_curves


def render() -> None:
    render_page_header(
        title="📊 CNN Model Performance & Independent Test Metrics",
        subtitle=(
            "Honest evaluation metrics measured on an independent test split of EuroSAT RGB. "
            "No accuracies or metrics are ever hardcoded."
        ),
    )

    artifacts = load_evaluation_artifacts()
    metrics = artifacts.get("metrics")
    history = artifacts.get("history")

    if not is_model_available() or metrics is None:
        st.warning(
            "No saved evaluation metrics were found yet. Train the EuroSAT CNN first "
            "so genuine training curves and independent test-set metrics are generated:\n\n"
            "- **CPU Development Mode:** `python -m src.train --dev --download`\n"
            "- **Full EuroSAT Mode:** `python -m src.train --download`"
        )
        return

    mode_label = (
        "CPU Development Subset"
        if history and history.get("dev_mode")
        else "Full EuroSAT Dataset"
    )
    st.info(
        f"**Evaluated Run Mode:** {mode_label} | "
        f"**Independent Test Samples:** {metrics['test_samples']}"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")
    m2.metric("Macro Precision", f"{metrics['macro_precision'] * 100:.2f}%")
    m3.metric("Macro Recall", f"{metrics['macro_recall'] * 100:.2f}%")
    m4.metric("Macro F1-Score", f"{metrics['macro_f1'] * 100:.2f}%")

    if history:
        st.markdown("### Training & Validation Curves")
        st.plotly_chart(plot_training_curves(history), use_container_width=True)

        if "split_sizes" in history:
            splits = history["split_sizes"]
            s1, s2, s3 = st.columns(3)
            s1.metric("Train Samples", splits.get("train", 0))
            s2.metric("Validation Samples", splits.get("val", 0))
            s3.metric("Independent Test Samples", splits.get("test", 0))

    st.markdown("### Confusion Matrix (Independent Test Set)")
    st.plotly_chart(
        plot_confusion_matrix(metrics["confusion_matrix"], metrics["class_names"]),
        use_container_width=True,
    )

    st.markdown("### Per-Class Classification Report")
    report_dict = metrics.get("classification_report_dict", {})
    rows = []
    for cls_name in metrics["class_names"]:
        cls_stats = report_dict.get(cls_name, {})
        rows.append(
            {
                "Class": cls_name,
                "Precision": round(float(cls_stats.get("precision", 0.0)), 4),
                "Recall": round(float(cls_stats.get("recall", 0.0)), 4),
                "F1-Score": round(float(cls_stats.get("f1-score", 0.0)), 4),
                "Support": int(cls_stats.get("support", 0)),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("Raw Scikit-Learn Classification Report"):
        st.code(metrics.get("classification_report_text", ""), language="text")


render()
