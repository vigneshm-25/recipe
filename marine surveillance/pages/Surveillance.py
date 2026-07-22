from __future__ import annotations

import streamlit as st

from utils.dashboard_helpers import get_latest_result

st.set_page_config(page_title="Surveillance", page_icon="🛰️", layout="wide")

result = get_latest_result()

st.markdown("# 🛰️ AI Surveillance Summary")

if result is None:
    st.info("Run detection first to display the surveillance assessment.")
    st.stop()

report = result.get("report", {})
summary = result.get("surveillance_summary", "")
risk = "LOW"
if summary:
    for line in summary.splitlines():
        if line.strip().startswith("Risk Level"):
            risk = line.split(":", 1)[1].strip().upper()
            break

st.markdown("## Current Assessment")
if risk == "HIGH":
    st.error("Immediate attention recommended.")
elif risk == "MEDIUM":
    st.warning("Monitoring should be increased in hotspot areas.")
else:
    st.success("Current maritime activity appears stable.")

with st.container():
    st.markdown("### Summary")
    st.text(summary)

st.markdown("---")
st.caption("Generated from analytics and hotspot detection results.")
