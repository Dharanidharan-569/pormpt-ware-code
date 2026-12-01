"""Damage Analysis Agent: multi-temporal satellite optical + SAR change assessment."""

from __future__ import annotations

from typing import Any

from disaster_ai.agents.base import BaseAgent
from disaster_ai.agents.llm import AgentAdviceSchema, LlmAdvisor
from disaster_ai.config import Settings
from disaster_ai.damage import assess_multitemporal_damage
from disaster_ai.ingest import SatelliteSceneBundle
from disaster_ai.models import AgentMessage, DamageGrade, Detection, RoadEdge


class DamageAnalysisAgent(BaseAgent):
    """Evaluates before/after satellite & SAR data to grade infrastructure damage."""

    def __init__(self, advisor: LlmAdvisor, settings: Settings) -> None:
        super().__init__("DamageAnalysisAgent")
        self._advisor = advisor
        self._settings = settings

    def run(self, context: dict[str, Any]) -> AgentMessage:
        """Compare pre- and post-event imagery and grade zone damage."""
        satellite: SatelliteSceneBundle = context["satellite"]
        detections: list[Detection] = context["detections"]
        road_edges: list[RoadEdge] = context["road_edges"]

        assessments, updated_detections = assess_multitemporal_damage(
            satellite, detections, road_edges, self._settings
        )
        grade_rank = {
            DamageGrade.NONE: 0,
            DamageGrade.MINOR: 1,
            DamageGrade.MAJOR: 2,
            DamageGrade.DESTROYED: 3,
        }
        worst = max(assessments, key=lambda a: grade_rank[a.overall_grade])

        advice = self._advisor.advise(
            task_name="damage_analysis",
            data_payload={
                "source_program": satellite.metadata.source_program,
                "sensor_type": satellite.metadata.sensor_type,
                "zones": [a.model_dump() for a in assessments],
            },
            schema=AgentAdviceSchema,
            fallback_fn=lambda: AgentAdviceSchema(
                summary=(
                    f"Multi-temporal {satellite.metadata.sensor_type} comparison "
                    f"({satellite.metadata.source_program}) indicates peak damage "
                    f"'{worst.overall_grade.value}' in {worst.zone_id} "
                    f"(flood extent {worst.flood_extent_ratio:.0%})."
                ),
                key_risks=[a.explanation for a in assessments],
                confidence=0.86,
            ),
        )
        return AgentMessage(
            sender=self.name,
            payload={"assessments": assessments, "detections": updated_detections},
            confidence=advice.confidence,
            evidence=[a.explanation for a in assessments],
            explanation=advice.summary,
        )
