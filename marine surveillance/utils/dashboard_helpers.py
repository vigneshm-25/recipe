from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any

import streamlit as st

from prediction import run_prediction_pipeline

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"


def initialize_session_state() -> None:
    """Initialize reusable session state values for the dashboard."""
    defaults = {
        "confidence_threshold": 0.25,
        "selected_model": "best.pt",
        "detection_result": None,
        "last_error": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def get_model_options() -> list[str]:
    """Return a list of model candidates available for the UI."""
    return ["best.pt", "yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"]


def resolve_model_path(model_name: str) -> Path:
    """Resolve the requested model path, falling back to the trained checkpoint."""
    candidate = Path(model_name)
    if candidate.is_absolute() and candidate.exists():
        return candidate

    if candidate.exists():
        return candidate

    for name in [model_name, "best.pt"]:
        path = BASE_DIR / name
        if path.exists():
            return path

    return BASE_DIR / "best.pt"


def run_dashboard_inference(uploaded_file: Any, confidence: float, model_name: str) -> dict[str, Any]:
    """Run the detection pipeline for a user upload and store results in session state."""
    if uploaded_file is None:
        raise ValueError("Please upload an image before running detection.")

    suffix = Path(getattr(uploaded_file, "name", "image.jpg")).suffix or ".jpg"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
        temp_file.write(uploaded_file.getvalue())
        temp_path = Path(temp_file.name)

    try:
        result = run_prediction_pipeline(
            image_path=temp_path,
            confidence=float(confidence),
            model_path=resolve_model_path(model_name),
            output_dir=OUTPUT_DIR,
        )
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)

    st.session_state["detection_result"] = result
    st.session_state["last_error"] = None
    return result


def get_latest_result() -> dict[str, Any] | None:
    """Return the latest detection result from session state."""
    return st.session_state.get("detection_result")


def get_downloadable_files(result: dict[str, Any] | None) -> tuple[Path | None, Path | None, Path | None]:
    """Return the available output files from the latest run."""
    if not result:
        return None, None, None

    output_paths = result.get("output_paths", {})
    annotated_path = output_paths.get("annotated_image")
    density_path = output_paths.get("density_map")
    csv_path = output_paths.get("csv_report")

    return (
        Path(annotated_path) if annotated_path else None,
        Path(density_path) if density_path else None,
        Path(csv_path) if csv_path else None,
    )
