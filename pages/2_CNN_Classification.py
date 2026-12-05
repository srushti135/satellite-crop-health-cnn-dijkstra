"""Page 2: CNN-Based Satellite Land-Use Classification (EuroSAT RGB)."""

import streamlit as st

from config import DEV_EPOCHS, MODEL_PATH
from database import update_analysis_record
from src.data_loader import inspect_dataset
from src.prediction import (
    ModelNotTrainedError,
    is_model_available,
    predict_land_use,
)
from src.train import train_cnn_model
from src.ui_helpers import render_page_header
from src.visualization import plot_probability_distribution


def render() -> None:
    render_page_header(
        title="🧠 CNN Satellite Image Classification (EuroSAT RGB)",
        subtitle=(
            "Classify satellite tiles into 10 genuine EuroSAT land-use categories. "
            "Important: EuroSAT identifies land-cover types, NOT plant diseases."
        ),
    )

    st.info(
        "**Scientific Transparency:** This CNN is trained on `giswqs/EuroSAT_RGB` "
        "(AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, "
        "PermanentCrop, Residential, River, SeaLake). It classifies **land use** only "
        "and does not diagnose crop diseases."
    )

    if not is_model_available():
        st.warning(
            f"Trained CNN model was not found at `{MODEL_PATH}`.\n\n"
            "You can train the model from Windows PowerShell:\n"
            "- **Quick CPU Development Mode (100 images/class, 3 epochs):**\n"
            "  `python -m src.train --dev --download`\n"
            "- **Full EuroSAT Training Mode (27,000 images, 15 epochs):**\n"
            "  `python -m src.train --download`"
        )

        ds_info = inspect_dataset()
        with st.expander("Or Train Directly From Dashboard (CPU Development Mode)"):
            st.write(
                f"Local EuroSAT images found: **{ds_info['total_images']}** "
                f"across **{ds_info.get('num_classes', 0)}** classes."
            )
            epochs_input = st.number_input("Epochs (Dev Mode)", min_value=1, max_value=20, value=DEV_EPOCHS)
            auto_dl = st.checkbox(
                "Download EuroSAT_RGB subset from Hugging Face if missing",
                value=not ds_info["exists"],
            )
            if st.button("Start CPU Dev Training Now", type="primary"):
                with st.spinner("Training EuroSAT CNN on CPU... Please wait."):
                    try:
                        result = train_cnn_model(
                            epochs=int(epochs_input),
                            dev_mode=True,
                            auto_download=auto_dl,
                        )
                        st.success(
                            f"Training finished! Independent Test Accuracy: "
                            f"{result['metrics']['test_accuracy'] * 100:.2f}%"
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Training failed: {exc}")
        return

    rgb_img = st.session_state.get("active_rgb_image")
    filename = st.session_state.get("active_filename")

    if rgb_img is None:
        st.warning(
            "No active image selected. Please upload or select a sample image on "
            "the **Satellite Image Upload** page first."
        )
        return

    col_img, col_act = st.columns([1, 1.3])
    with col_img:
        st.image(rgb_img, caption=f"Input Image: {filename}", use_container_width=True)

    with col_act:
        st.markdown("#### Run Land-Use Inference")
        st.write(
            "The uploaded image will be resized to `64×64`, normalized to `[0, 1]`, "
            "and evaluated by the saved Keras CNN."
        )
        if st.button("Classify Satellite Image", type="primary", use_container_width=True):
            try:
                with st.spinner("Running CNN inference..."):
                    pred = predict_land_use(rgb_img)
                st.session_state["cnn_prediction"] = pred

                aid = st.session_state.get("active_analysis_id")
                if aid is not None:
                    update_analysis_record(
                        aid,
                        {
                            "predicted_class": pred["predicted_class"],
                            "confidence": pred["confidence"],
                            "status": "Classified",
                        },
                    )
                st.success("CNN classification completed and saved to SQLite history.")
            except ModelNotTrainedError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Classification error: {exc}")

    pred = st.session_state.get("cnn_prediction")
    if pred is not None:
        st.markdown("---")
        m1, m2 = st.columns(2)
        m1.metric("Predicted Land-Use Class", pred["predicted_class"])
        m2.metric("Prediction Confidence", f"{pred['confidence'] * 100:.2f}%")

        st.caption(f"**Land-Use Context:** {pred['context_note']}")
        st.warning(pred["scientific_disclaimer"])

        c_chart, c_prev = st.columns([1.6, 1])
        with c_chart:
            fig = plot_probability_distribution(pred["probability_distribution"])
            st.plotly_chart(fig, use_container_width=True)
        with c_prev:
            st.markdown("#### 64×64 Normalized CNN Input")
            st.image(pred["preprocessed_image"], clamp=True, use_container_width=True)


render()
