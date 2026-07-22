from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import cv2
import pandas as pd
from ultralytics import YOLO

from analytics import PortAnalytics
from surveillance_summary import SurveillanceSummary
from visualize import DensityMap

BASE_DIR = Path(__file__).resolve().parent


def _classify_size(area: float) -> str:
    """Assign a size category based on bounding box area."""
    if area < 280:
        return "Small"
    if area < 1650:
        return "Medium"
    return "Large"


def run_prediction_pipeline(
    image_path: str | Path,
    confidence: float = 0.25,
    model_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the existing detection, analytics, and visualization pipeline."""
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    resolved_model_path = Path(model_path) if model_path else BASE_DIR / "best.pt"
    if not resolved_model_path.exists():
        raise FileNotFoundError(f"Model file not found: {resolved_model_path}")

    output_dir_path = Path(output_dir) if output_dir else BASE_DIR
    output_dir_path.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(resolved_model_path))
    start_time = time.perf_counter()
    results = model.predict(source=str(image_path), conf=float(confidence), save=True)
    inference_time = time.perf_counter() - start_time
    result = results[0]

    ships: list[dict[str, Any]] = []
    for ship_id, box in enumerate(result.boxes, start=1):
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        width = x2 - x1
        height = y2 - y1
        area = width * height

        confidence_value = float(box.conf[0])
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        ships.append(
            {
                "Ship_ID": ship_id,
                "Class": class_name,
                "Confidence": round(confidence_value, 4),
                "X1": round(x1, 2),
                "Y1": round(y1, 2),
                "X2": round(x2, 2),
                "Y2": round(y2, 2),
                "Center_X": round((x1 + x2) / 2, 2),
                "Center_Y": round((y1 + y2) / 2, 2),
                "Width": round(width, 2),
                "Height": round(height, 2),
                "Area": round(area, 2),
                "Size": _classify_size(area),
                "Bounding_Box": f"({x1:.2f}, {y1:.2f}) - ({x2:.2f}, {y2:.2f})",
            }
        )

    df = pd.DataFrame(ships)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    analytics = PortAnalytics(df, image.shape)
    report = analytics.report()
    surveillance_summary = SurveillanceSummary(report)
    surveillance_output = surveillance_summary.generate()
    density_image = DensityMap(image, report["density"]).generate()

    annotated_image = image.copy()
    green = (0, 255, 0)
    yellow = (0, 255, 255)
    red = (0, 0, 255)
    white = (255, 255, 255)
    black = (0, 0, 0)
    panel = (40, 40, 40)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for _, row in df.iterrows():
        x1 = int(row["X1"])
        y1 = int(row["Y1"])
        x2 = int(row["X2"])
        y2 = int(row["Y2"])
        ship_id = row["Ship_ID"]
        size = row["Size"]
        conf = row["Confidence"] * 100

        color = green if size == "Small" else yellow if size == "Medium" else red
        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)
        label = f"ID {ship_id} | {size} | {conf:.1f}%"
        (w, h), _ = cv2.getTextSize(label, font, 0.55, 2)
        cv2.rectangle(annotated_image, (x1, y1 - h - 8), (x1 + w + 8, y1), color, -1)
        cv2.putText(annotated_image, label, (x1 + 4, y1 - 5), font, 0.55, black, 2)

    panel_width = 380
    panel_height = 330
    cv2.rectangle(annotated_image, (10, 10), (10 + panel_width, 10 + panel_height), panel, -1)

    summary_lines = [
        "AI MARITIME INTELLIGENCE",
        "",
        f"Ships        : {report['statistics']['ship_count']}",
        f"Traffic      : {report['traffic']}",
        f"Port Utilization : {report['score']['score']:.1f}%",
        f"Status       : {report['score']['status']}",
        f"Hotspots     : {len(report['hotspots'])}",
        f"Confidence   : {report['statistics']['avg_confidence']:.1f}%",
    ]
    y = 35
    line_spacing = 28
    for text in summary_lines:
        cv2.putText(annotated_image, text, (20, y), font, 0.60, white, 2)
        y += line_spacing

    csv_path = output_dir_path / "ship_detections_with_size.csv"
    annotated_output_path = output_dir_path / "annotated_output.jpg"
    density_map_path = output_dir_path / "density_map.jpg"

    df.to_csv(csv_path, index=False)
    cv2.imwrite(str(annotated_output_path), annotated_image)
    cv2.imwrite(str(density_map_path), density_image)

    return {
        "dataframe": df,
        "report": report,
        "statistics": report["statistics"],
        "surveillance_summary": surveillance_output,
        "inference_time": round(inference_time, 3),
        "model_name": resolved_model_path.name,
        "image_path": str(image_path),
        "image_shape": f"{image.shape[1]}x{image.shape[0]}",
        "output_paths": {
            "csv_report": str(csv_path),
            "annotated_image": str(annotated_output_path),
            "density_map": str(density_map_path),
        },
    }


if __name__ == "__main__":
    sample_image = BASE_DIR / "dataset" / "images" / "train" / "P0027_0_800_7200_8000.jpg"
    result = run_prediction_pipeline(sample_image)
    print(result["statistics"])
    print(result["surveillance_summary"])
