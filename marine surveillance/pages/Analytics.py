from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from utils.dashboard_helpers import get_latest_result

st.set_page_config(page_title="Analytics", page_icon="📊", layout="wide")

result = get_latest_result()

st.markdown("# 📊 Maritime Analytics")

if result is None:
    st.info("Run a detection first to populate analytics and charts.")
    st.stop()

report = result.get("report", {})
statistics = report.get("statistics", {})
score = report.get("score", {})
occupancy = report.get("occupancy", {})
traffic = report.get("traffic", "LOW")

metrics = [
    ("Ships Detected", statistics.get("ship_count", 0)),
    ("Small Ships", statistics.get("small", 0)),
    ("Medium Ships", statistics.get("medium", 0)),
    ("Large Ships", statistics.get("large", 0)),
    ("Traffic Level", traffic),
    ("Port Status", score.get("status", "UNKNOWN")),
    ("Port Occupancy", f"{occupancy.get('occupancy_percent', 0):.2f}%"),
    ("Port Utilization", f"{score.get('score', 0):.2f}"),
    ("Average Confidence", f"{statistics.get('avg_confidence', 0):.2f}%"),
    ("Hotspots Detected", len(report.get("hotspots", []))),
]

cols = st.columns(5)
for column, (label, value) in zip(cols, metrics[:5]):
    column.metric(label=label, value=value)

cols = st.columns(5)
for column, (label, value) in zip(cols, metrics[5:]):
    column.metric(label=label, value=value)

st.markdown("## Occupancy Overview")
left_col, right_col = st.columns(2)
with left_col:
    st.progress(min(1.0, score.get("score", 0) / 100), text="Port utilization")
    st.caption(f"Current utilization score: {score.get('score', 0):.2f}")
with right_col:
    st.markdown("**Occupancy statistics**")
    st.write(f"Occupied pixels: {occupancy.get('occupied_pixels', 0)}")
    st.write(f"Occupied percentage: {occupancy.get('occupancy_percent', 0):.2f}%")

if report.get("density") is not None:
    density_map_path = result.get("output_paths", {}).get("density_map")
    if density_map_path and Path(density_map_path).exists():
        st.markdown("## Density Map")
        st.image(Image.open(density_map_path), use_container_width=True)
    else:
        st.info("Density map output is not available yet.")

if result.get("dataframe") is not None:
    df = result["dataframe"].copy()
    if not df.empty:
        st.markdown("## Size Distribution")
        size_counts = df["Size"].value_counts().reindex(["Small", "Medium", "Large"], fill_value=0)
        st.bar_chart(size_counts)

        st.markdown("## Confidence Distribution")
        st.bar_chart(df["Confidence"].round(2))

st.markdown("---")
st.caption("Analytics generated from the latest detection run.")
