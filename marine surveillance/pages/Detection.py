from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image

from utils.dashboard_helpers import get_downloadable_files, get_latest_result

st.set_page_config(page_title="Detection", page_icon="🔍", layout="wide")

result = get_latest_result()

st.markdown("# 🔍 Detection Results")

if result is None:
    st.info("Upload an image and click Run detection from the sidebar to view analysis results.")
    st.stop()

if st.session_state.get("last_error"):
    st.error(st.session_state["last_error"])

stats = result.get("statistics", {})
image_shape = result.get("image_shape", "")
metrics = [
    ("Ships Detected", stats.get("ship_count", 0)),
    ("Inference Time", f"{result.get('inference_time', 0):.2f}s"),
    ("Average Confidence", f"{stats.get('avg_confidence', 0):.2f}%"),
    ("Model Name", result.get("model_name", "best.pt")),
    ("Image Size", image_shape),
]

cols = st.columns(5)
for column, (label, value) in zip(cols, metrics):
    column.metric(label=label, value=value)

left_col, right_col = st.columns(2)
with left_col:
    st.markdown("## Original Image")
    original_path = result.get("image_path")
    if original_path and Path(original_path).exists():
        st.image(Image.open(original_path), use_container_width=True)
    else:
        st.warning("Original image preview is unavailable.")

with right_col:
    st.markdown("## Annotated Detection")
    annotated_path = result.get("output_paths", {}).get("annotated_image")
    if annotated_path and Path(annotated_path).exists():
        st.image(Image.open(annotated_path), use_container_width=True)
    else:
        st.warning("Annotated image is unavailable.")

if result.get("dataframe") is not None:
    df = result["dataframe"].copy()
    if df.empty:
        st.warning("No ships were detected in the uploaded image.")
    else:
        display_df = df[["Ship_ID", "Confidence", "Bounding_Box", "Size"]].copy()
        display_df = display_df.rename(
            columns={
                "Ship_ID": "Ship ID",
                "Confidence": "Confidence",
                "Bounding_Box": "Bounding Box",
                "Size": "Size Category",
            }
        )
        st.markdown("## Detections")
        st.dataframe(display_df, use_container_width=True)
else:
    st.info("No detection dataframe was generated.")

st.markdown("---")

annotated_path, density_path, csv_path = get_downloadable_files(result)
col_a, col_b, col_c = st.columns(3)
with col_a:
    st.download_button(
        label="Download Annotated Image",
        data=annotated_path.read_bytes() if annotated_path and annotated_path.exists() else b"",
        file_name="annotated_image.jpg",
        mime="image/jpeg",
        disabled=not annotated_path or not annotated_path.exists(),
    )
with col_b:
    st.download_button(
        label="Download Density Map",
        data=density_path.read_bytes() if density_path and density_path.exists() else b"",
        file_name="density_map.jpg",
        mime="image/jpeg",
        disabled=not density_path or not density_path.exists(),
    )
with col_c:
    st.download_button(
        label="Download CSV Report",
        data=csv_path.read_bytes() if csv_path and csv_path.exists() else b"",
        file_name="detections.csv",
        mime="text/csv",
        disabled=not csv_path or not csv_path.exists(),
    )
