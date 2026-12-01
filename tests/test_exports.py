"""Unit tests for GeoJSON, CSV, WebVTT, and annotated video exporters."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

from disaster_ai.demo_data import build_synthetic_scene
from disaster_ai.exports import (
    export_annotated_video,
    export_csv,
    export_geojson,
    export_webvtt,
)
from disaster_ai.models import (
    BoundingBoxPx,
    DamageGrade,
    Detection,
    ObjectClass,
    PriorityBreakdown,
    PriorityZone,
    Recommendation,
    RouteStep,
)


def test_exporters_produce_valid_artifacts(tmp_path: Path) -> None:
    """GeoJSON, CSV, WebVTT, and MP4 exports all emit expected schemas and non-empty files."""
    scene = build_synthetic_scene(seed=1, num_frames=2)
    det = Detection(
        detection_id="F000-D000",
        object_class=ObjectClass.PERSON,
        confidence=0.91,
        bbox_px=BoundingBoxPx(x_min_px=100, y_min_px=90, x_max_px=120, y_max_px=110),
        lat_deg=13.0827,
        lon_deg=80.2707,
        uncertainty_m=2.1,
        frame_index=0,
        timestamp_utc=datetime(2026, 11, 20, 7, 0, tzinfo=UTC),
        damage_grade=DamageGrade.MAJOR,
    )
    zone = PriorityZone(
        zone_id="ZONE_B_FLOOD",
        zone_name="Sector B",
        center_lat_deg=13.0820,
        center_lon_deg=80.2718,
        nearest_node="ZONE_B_FLOOD",
        estimated_population_at_risk=950,
        accessibility_score=0.4,
        nearest_facility_name="Hospital",
        nearest_facility_distance_m=450.0,
        damage_grade=DamageGrade.MAJOR,
        priority_rank=1,
        priority_breakdown=PriorityBreakdown(
            damage_term=0.25,
            population_term=0.30,
            inaccessibility_term=0.12,
            facility_term=0.15,
            total_score=0.82,
        ),
        detected_people_count=2,
        detected_vehicles_count=1,
        detected_buildings_count=3,
    )
    rec = Recommendation(
        recommendation_id="REC-001",
        target_zone_id="ZONE_B_FLOOD",
        target_zone_name="Sector B",
        resource_id="RES-BOAT-1",
        resource_type="rescue_boat_team",
        resource_name="Boat Unit",
        supplies=["Boat"],
        route_reachable=True,
        route_distance_m=1020.0,
        route_nodes=[
            RouteStep(node_id="STAGING_WEST", lat_deg=13.0845, lon_deg=80.2678),
            RouteStep(node_id="ZONE_B_FLOOD", lat_deg=13.0820, lon_deg=80.2718),
        ],
        reason="Top priority",
    )

    gj_path = export_geojson([det], [zone], [rec], tmp_path / "detections.geojson")
    gj_data = json.loads(gj_path.read_text(encoding="utf-8"))
    assert gj_data["type"] == "FeatureCollection"
    assert len(gj_data["features"]) == 3

    csv_path = export_csv([det], tmp_path / "detections.csv")
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["object_class"] == "person"
    assert rows[0]["x_min_px"] == "100.0"

    frames = [(0, scene.uav_frames[0].frame_bgr, [det]), (1, scene.uav_frames[1].frame_bgr, [])]
    vtt_path = export_webvtt(frames, tmp_path / "captions.vtt")
    vtt_text = vtt_path.read_text(encoding="utf-8")
    assert vtt_text.startswith("WEBVTT")
    assert "person: 1" in vtt_text

    vid_path = export_annotated_video(frames, tmp_path / "annotated.mp4")
    assert vid_path.exists()
    assert vid_path.stat().st_size > 100
