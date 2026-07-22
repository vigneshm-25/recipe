from __future__ import annotations

import streamlit as st

from utils.dashboard_helpers import (
    initialize_session_state,
    run_dashboard_inference,
)

st.set_page_config(
    page_title="AI Marine Surveillance",
    page_icon="🛳️",
    layout="wide",
)

initialize_session_state()

with st.sidebar:
    st.markdown("## 🛳️ AI Marine Surveillance")
    st.markdown("### Maritime Intelligence Dashboard")
    st.caption("YOLOv8-based vessel detection and analytics")
    st.divider()

    uploaded_file = st.file_uploader(
        "Upload satellite image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG, PNG",
    )
    confidence_threshold = st.slider(
        "Confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=st.session_state.get("confidence_threshold", 0.25),
        step=0.01,
    )
    selected_model = st.selectbox(
        "Model selection",
        options=["best.pt", "yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"],
        index=0,
    )

    run_button = st.button("Run detection", type="primary", use_container_width=True)
    if run_button:
        if uploaded_file is None:
            st.sidebar.error("Please upload an image to begin detection.")
        else:
            st.session_state["confidence_threshold"] = confidence_threshold
            st.session_state["selected_model"] = selected_model
            with st.spinner("Running inference pipeline..."):
                try:
                    run_dashboard_inference(uploaded_file, confidence_threshold, selected_model)
                    st.sidebar.success("Detection completed successfully.")
                except Exception as exc:  # pragma: no cover - UI error handling
                    st.session_state["detection_result"] = None
                    st.session_state["last_error"] = str(exc)
                    st.sidebar.error(f"Detection failed: {exc}")

    st.divider()
    st.markdown("### Navigation")
    st.page_link("pages/Home.py", label="Home", icon="🏠")
    st.page_link("pages/Detection.py", label="Detection", icon="🔍")
    st.page_link("pages/Analytics.py", label="Analytics", icon="📊")
    st.page_link("pages/About.py", label="About", icon="ℹ️")
