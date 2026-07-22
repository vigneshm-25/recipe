from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="About", page_icon="ℹ️", layout="wide")

st.markdown("# ℹ️ About the System")

with st.container():
    st.markdown("## Project overview")
    st.markdown(
        "The AI Marine Surveillance System combines computer vision, maritime analytics, and a polished deployment"
        " experience to support ship detection and situational awareness from satellite imagery."
    )

with st.expander("Dataset", expanded=True):
    st.markdown("- Maritime vessel imagery and annotated labels used for training")
    st.markdown("- Focus on coastal and harbor surveillance scenarios")

with st.expander("Model", expanded=True):
    st.markdown("- Trained YOLOv8-based detector")
    st.markdown("- Supports configurable confidence thresholds")
    st.markdown("- Designed for future extension to multiple model variants")

with st.expander("Technology stack", expanded=True):
    st.markdown("- Streamlit, PyTorch/Ultralytics, OpenCV, NumPy, Pandas, Pillow, Matplotlib")

with st.expander("Future enhancements", expanded=True):
    st.markdown("- Multi-model comparison views")
    st.markdown("- Real-time video streaming support")
    st.markdown("- Advanced maritime geospatial analytics")

st.markdown("---")
st.markdown("### Developer")
st.caption("Built as a modular, production-ready Streamlit frontend for an existing AI detection pipeline.")
