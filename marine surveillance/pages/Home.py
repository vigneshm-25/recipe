from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Home", page_icon="🏠", layout="wide")

st.markdown("# 🛳️ AI Maritime Intelligence System")
st.markdown("### YOLOv8-based ship detection and maritime analytics")

st.markdown(
    "This dashboard turns satellite imagery into actionable maritime insight using a trained YOLOv8 model,"
    " automated analytics, and a polished monitoring interface."
)

with st.container():
    st.markdown("## Key capabilities")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("- Vessel detection from satellite images")
        st.markdown("- Bounding box and confidence reporting")
    with col2:
        st.markdown("- Port occupancy and traffic analytics")
        st.markdown("- Density hotspot visualization")
    with col3:
        st.markdown("- Risk-based surveillance summaries")
        st.markdown("- Exportable analytical reports")

with st.container():
    st.markdown("## Workflow")
    st.markdown("1. Upload an image from the sidebar")
    st.markdown("2. Run inference with the selected YOLO model")
    st.markdown("3. Review detections, analytics, and recommendations")

with st.expander("Technology stack", expanded=True):
    st.markdown("- Streamlit for the interactive dashboard")
    st.markdown("- Ultralytics YOLOv8 for detection")
    st.markdown("- OpenCV and NumPy for image processing")
    st.markdown("- Pandas for reporting and tabular output")

st.markdown("---")
st.caption("Developed for maritime monitoring, port intelligence, and vessel surveillance workflows.")
