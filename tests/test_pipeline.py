"""End-to-end integration test for the multi-agent disaster response pipeline."""

from __future__ import annotations

from pathlib import Path

from disaster_ai.agents.orchestrator import MissionOrchestrator
from disaster_ai.config import Settings


def test_full_demo_pipeline_end_to_end(test_settings: Settings) -> None:
    """Orchestrator executes all 5 agents and writes GeoJSON, CSV, WebVTT, and MP4."""
    orchestrator = MissionOrchestrator(test_settings)
    result = orchestrator.run_demo_mission(seed=2026, mission_id="test-demo-01")

    assert result.summary.mission_id == "test-demo-01"
    assert result.summary.total_detections > 0
    assert result.summary.people_count > 0
    assert result.summary.vehicles_count > 0
    assert result.summary.buildings_count > 0
    assert result.summary.flooded_areas_count > 0
    assert len(result.agent_messages) == 5
    assert [m.sender for m in result.agent_messages] == [
        "ImageInterpretationAgent",
        "DamageAnalysisAgent",
        "SpatialReasoningAgent",
        "PriorityAgent",
        "EmergencyResponsePlannerAgent",
    ]
    assert len(result.priority_zones) == 3
    assert len(result.recommendations) == 3
    assert all(r.reason for r in result.recommendations)

    for path_str in [result.geojson_path, result.csv_path, result.vtt_path, result.video_path]:
        assert path_str is not None
        path = Path(path_str)
        assert path.exists()
        assert path.stat().st_size > 0
