"""Agentic AI MissionOrchestrator coordinating the five specialized agents."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from disaster_ai.agents.damage_agent import DamageAnalysisAgent
from disaster_ai.agents.image_agent import ImageInterpretationAgent
from disaster_ai.agents.llm import LlmAdvisor
from disaster_ai.agents.planner_agent import EmergencyResponsePlannerAgent
from disaster_ai.agents.priority_agent import PriorityAgent
from disaster_ai.agents.spatial_agent import SpatialReasoningAgent
from disaster_ai.config import Settings
from disaster_ai.demo_data import SyntheticScene, build_synthetic_scene
from disaster_ai.detection import Detector, create_detector
from disaster_ai.exports import (
    export_annotated_video,
    export_csv,
    export_geojson,
    export_webvtt,
)
from disaster_ai.google_services import (
    ArtifactStorageAdapter,
    MissionStoreAdapter,
    build_mission_store,
    build_storage_adapter,
)
from disaster_ai.models import (
    AgentMessage,
    DamageAssessment,
    DamageGrade,
    Detection,
    MissionResult,
    MissionSummary,
    ObjectClass,
    PriorityZone,
    Recommendation,
)


class MissionOrchestrator:
    """Coordinates Image -> Damage -> Spatial -> Priority -> Planner agents end to end."""

    def __init__(
        self,
        settings: Settings,
        *,
        detector: Detector | None = None,
        advisor: LlmAdvisor | None = None,
        storage: ArtifactStorageAdapter | None = None,
        mission_store: MissionStoreAdapter | None = None,
    ) -> None:
        self._settings = settings
        self._detector = detector or create_detector(settings)
        self._advisor = advisor or LlmAdvisor(settings)
        self._storage = storage or build_storage_adapter(settings)
        self._mission_store = mission_store or build_mission_store(settings)

        self._image_agent = ImageInterpretationAgent(self._detector, self._advisor, settings)
        self._damage_agent = DamageAnalysisAgent(self._advisor, settings)
        self._spatial_agent = SpatialReasoningAgent(self._advisor)
        self._priority_agent = PriorityAgent(self._advisor, settings)
        self._planner_agent = EmergencyResponsePlannerAgent(self._advisor)

    def run_demo_mission(self, *, seed: int = 2026, mission_id: str | None = None) -> MissionResult:
        """Execute full multimodal pipeline on a seeded synthetic flood scene."""
        scene = build_synthetic_scene(seed=seed)
        return self.run_scene(scene, mode="demo", mission_id=mission_id)

    def run_scene(
        self,
        scene: SyntheticScene,
        *,
        mode: str = "demo",
        mission_id: str | None = None,
    ) -> MissionResult:
        """Run all five agents in sequence over a multimodal scene and export artifacts."""
        mid = mission_id or f"mission-{uuid.uuid4().hex[:10]}"
        context: dict[str, Any] = {
            "uav_frames": scene.uav_frames,
            "satellite": scene.satellite,
            "facilities": scene.facilities,
            "road_edges": scene.road_edges,
            "resources": scene.resources,
            "zone_populations": scene.zone_populations,
        }

        messages: list[AgentMessage] = []

        img_msg = self._image_agent.run(context)
        messages.append(img_msg)
        context["detections"] = img_msg.payload["detections"]

        dmg_msg = self._damage_agent.run(context)
        messages.append(dmg_msg)
        assessments: list[DamageAssessment] = dmg_msg.payload["assessments"]
        detections: list[Detection] = dmg_msg.payload["detections"]
        context["assessments"] = assessments
        context["detections"] = detections

        sp_msg = self._spatial_agent.run(context)
        messages.append(sp_msg)
        context["zone_spatial"] = sp_msg.payload["zone_spatial"]

        pri_msg = self._priority_agent.run(context)
        messages.append(pri_msg)
        priority_zones: list[PriorityZone] = pri_msg.payload["priority_zones"]
        context["priority_zones"] = priority_zones

        plan_msg = self._planner_agent.run(context)
        messages.append(plan_msg)
        recommendations: list[Recommendation] = plan_msg.payload["recommendations"]

        mission_dir = Path(self._settings.artifact_dir) / mid
        geojson_path = export_geojson(
            detections, priority_zones, recommendations, mission_dir / "detections.geojson"
        )
        csv_path = export_csv(detections, mission_dir / "detections.csv")
        vtt_path = export_webvtt(img_msg.payload["annotated_frames"], mission_dir / "captions.vtt")
        video_path = export_annotated_video(
            img_msg.payload["annotated_frames"], mission_dir / "annotated.mp4"
        )

        self._storage.save_file(geojson_path, f"{mid}/detections.geojson")
        self._storage.save_file(csv_path, f"{mid}/detections.csv")
        self._storage.save_file(vtt_path, f"{mid}/captions.vtt")
        self._storage.save_file(video_path, f"{mid}/annotated.mp4")

        mean_unc = sum(d.uncertainty_m for d in detections) / len(detections) if detections else 0.0
        grade_order = [
            DamageGrade.NONE,
            DamageGrade.MINOR,
            DamageGrade.MAJOR,
            DamageGrade.DESTROYED,
        ]
        overall_grade = max(
            (a.overall_grade for a in assessments),
            key=lambda g: grade_order.index(g),
            default=DamageGrade.NONE,
        )

        summary = MissionSummary(
            mission_id=mid,
            created_at_utc=datetime.now(UTC),
            mode=mode,
            total_detections=len(detections),
            people_count=sum(1 for d in detections if d.object_class == ObjectClass.PERSON),
            vehicles_count=sum(1 for d in detections if d.object_class == ObjectClass.VEHICLE),
            buildings_count=sum(1 for d in detections if d.object_class == ObjectClass.BUILDING),
            flooded_areas_count=sum(
                1 for d in detections if d.object_class == ObjectClass.FLOODED_AREA
            ),
            overall_damage_grade=overall_grade,
            mean_georef_uncertainty_m=round(mean_unc, 3),
            recommendations_count=len(recommendations),
            executive_summary=" ".join(m.explanation for m in messages),
        )

        result = MissionResult(
            summary=summary,
            detections=detections,
            damage_assessments=assessments,
            priority_zones=priority_zones,
            recommendations=recommendations,
            facilities=scene.facilities,
            road_edges=scene.road_edges,
            agent_messages=messages,
            geojson_path=str(geojson_path),
            csv_path=str(csv_path),
            vtt_path=str(vtt_path),
            video_path=str(video_path),
        )
        self._mission_store.save_mission(result)
        return result
