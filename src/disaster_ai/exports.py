"""Export generators: GeoJSON, CSV, WebVTT captions, and annotated MP4 video."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from disaster_ai.models import Detection, ObjectClass, PriorityZone, Recommendation

# Okabe-Ito inspired BGR colors for color-blind-safe annotations
_CLASS_BGR: dict[ObjectClass, tuple[int, int, int]] = {
    ObjectClass.PERSON: (0, 94, 213),  # Vermilion
    ObjectClass.VEHICLE: (66, 228, 240),  # Yellow
    ObjectClass.BUILDING: (178, 114, 0),  # Blue
    ObjectClass.FLOODED_AREA: (167, 121, 204),  # Reddish purple
}


def export_geojson(
    detections: list[Detection],
    priority_zones: list[PriorityZone],
    recommendations: list[Recommendation],
    output_path: Path,
) -> Path:
    """Write georeferenced detections, priority zones, and safe routes as GeoJSON."""
    features: list[dict[str, Any]] = []
    for det in detections:
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [det.lon_deg, det.lat_deg]},
                "properties": {
                    "feature_kind": "detection",
                    "detection_id": det.detection_id,
                    "object_class": det.object_class.value,
                    "confidence": det.confidence,
                    "uncertainty_m": det.uncertainty_m,
                    "damage_grade": det.damage_grade.value,
                    "frame_index": det.frame_index,
                    "timestamp_utc": det.timestamp_utc.isoformat(),
                    "bbox_px": [
                        det.bbox_px.x_min_px,
                        det.bbox_px.y_min_px,
                        det.bbox_px.x_max_px,
                        det.bbox_px.y_max_px,
                    ],
                },
            }
        )
    for zone in priority_zones:
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [zone.center_lon_deg, zone.center_lat_deg],
                },
                "properties": {
                    "feature_kind": "priority_zone",
                    "zone_id": zone.zone_id,
                    "zone_name": zone.zone_name,
                    "priority_rank": zone.priority_rank,
                    "priority_score": zone.priority_breakdown.total_score,
                    "damage_grade": zone.damage_grade.value,
                    "population_at_risk": zone.estimated_population_at_risk,
                },
            }
        )
    for rec in recommendations:
        if len(rec.route_nodes) >= 2:
            features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [[s.lon_deg, s.lat_deg] for s in rec.route_nodes],
                    },
                    "properties": {
                        "feature_kind": "safe_route",
                        "recommendation_id": rec.recommendation_id,
                        "resource_name": rec.resource_name,
                        "target_zone_id": rec.target_zone_id,
                        "route_distance_m": rec.route_distance_m,
                    },
                }
            )

    collection = {"type": "FeatureCollection", "features": features}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(collection, indent=2), encoding="utf-8")
    return output_path


def export_csv(detections: list[Detection], output_path: Path) -> Path:
    """Write detections CSV with object class, bounding box, location, and timestamp."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "detection_id",
        "object_class",
        "confidence",
        "x_min_px",
        "y_min_px",
        "x_max_px",
        "y_max_px",
        "lat_deg",
        "lon_deg",
        "uncertainty_m",
        "damage_grade",
        "frame_index",
        "timestamp_utc",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for det in detections:
            writer.writerow(
                {
                    "detection_id": det.detection_id,
                    "object_class": det.object_class.value,
                    "confidence": det.confidence,
                    "x_min_px": det.bbox_px.x_min_px,
                    "y_min_px": det.bbox_px.y_min_px,
                    "x_max_px": det.bbox_px.x_max_px,
                    "y_max_px": det.bbox_px.y_max_px,
                    "lat_deg": det.lat_deg,
                    "lon_deg": det.lon_deg,
                    "uncertainty_m": det.uncertainty_m,
                    "damage_grade": det.damage_grade.value,
                    "frame_index": det.frame_index,
                    "timestamp_utc": det.timestamp_utc.isoformat(),
                }
            )
    return output_path


def _format_vtt_ts(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = seconds % 60.0
    return f"{hrs:02d}:{mins:02d}:{secs:06.3f}"


def export_webvtt(
    annotated_frames: list[tuple[int, NDArray[np.uint8], list[Detection]]],
    output_path: Path,
    fps: float = 2.0,
) -> Path:
    """Write WebVTT captions track describing per-frame detections for video accessibility."""
    lines = ["WEBVTT", ""]
    step_s = 1.0 / max(fps, 0.5)
    for seq_idx, (frame_idx, _frame, frame_dets) in enumerate(annotated_frames):
        start_ts = _format_vtt_ts(seq_idx * step_s)
        end_ts = _format_vtt_ts((seq_idx + 1) * step_s)
        counts: dict[str, int] = {}
        for det in frame_dets:
            counts[det.object_class.value] = counts.get(det.object_class.value, 0) + 1
        summary = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())) or "no detections"
        lines.append(f"{start_ts} --> {end_ts}")
        lines.append(f"Frame {frame_idx}: {summary}.")
        lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def export_annotated_video(
    annotated_frames: list[tuple[int, NDArray[np.uint8], list[Detection]]],
    output_path: Path,
    fps: float = 2.0,
) -> Path:
    """Render annotated MP4 video with bounding boxes, class labels, and timestamps."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not annotated_frames:
        raise ValueError("Cannot export annotated video with zero frames")

    height, width = annotated_frames[0][1].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to initialize VideoWriter at {output_path}")

    try:
        for frame_idx, raw_frame, frame_dets in annotated_frames:
            canvas = raw_frame.copy()
            for det in frame_dets:
                color = _CLASS_BGR.get(det.object_class, (255, 255, 255))
                p1 = (int(det.bbox_px.x_min_px), int(det.bbox_px.y_min_px))
                p2 = (int(det.bbox_px.x_max_px), int(det.bbox_px.y_max_px))
                cv2.rectangle(canvas, p1, p2, color, 2)
                label = f"{det.object_class.value} {det.confidence:.2f}"
                cv2.putText(
                    canvas,
                    label,
                    (p1[0], max(18, p1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )
            cv2.rectangle(canvas, (0, 0), (width, 28), (15, 23, 42), -1)
            cv2.putText(
                canvas,
                f"UAV Frame {frame_idx} | Detections: {len(frame_dets)}",
                (10, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (248, 250, 252),
                1,
                cv2.LINE_AA,
            )
            writer.write(canvas)
    finally:
        writer.release()
    return output_path
