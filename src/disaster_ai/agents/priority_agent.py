"""Prioritisation Agent: weighted multi-factor urgency scoring with transparent breakdown."""

from __future__ import annotations

from typing import Any

from disaster_ai.agents.base import BaseAgent
from disaster_ai.agents.llm import AgentAdviceSchema, LlmAdvisor
from disaster_ai.config import Settings
from disaster_ai.models import (
    AgentMessage,
    DamageAssessment,
    DamageGrade,
    Detection,
    ObjectClass,
    PriorityBreakdown,
    PriorityZone,
)
from disaster_ai.spatial import haversine_m

_GRADE_SCORE: dict[DamageGrade, float] = {
    DamageGrade.NONE: 0.0,
    DamageGrade.MINOR: 0.35,
    DamageGrade.MAJOR: 0.70,
    DamageGrade.DESTROYED: 1.0,
}


def compute_priority_breakdown(
    *,
    damage_grade: DamageGrade,
    population_at_risk: int,
    max_population: int,
    accessibility_score: float,
    facility_distance_m: float,
    max_facility_distance_m: float,
    settings: Settings,
) -> PriorityBreakdown:
    """Compute w1*damage + w2*population_at_risk + w3*(1-accessibility) + w4*facility_proximity."""
    damage_norm = _GRADE_SCORE[damage_grade]
    pop_norm = population_at_risk / max(max_population, 1)
    inaccess_norm = max(0.0, min(1.0, 1.0 - accessibility_score))
    fac_norm = min(1.0, facility_distance_m / max(max_facility_distance_m, 1.0))

    d_term = round(settings.priority_weight_damage * damage_norm, 4)
    p_term = round(settings.priority_weight_population * pop_norm, 4)
    i_term = round(settings.priority_weight_inaccessibility * inaccess_norm, 4)
    f_term = round(settings.priority_weight_facility * fac_norm, 4)
    total = round(min(1.0, d_term + p_term + i_term + f_term), 4)
    return PriorityBreakdown(
        damage_term=d_term,
        population_term=p_term,
        inaccessibility_term=i_term,
        facility_term=f_term,
        total_score=total,
    )


class PriorityAgent(BaseAgent):
    """Ranks affected sectors using weighted damage, population, access, and facility terms."""

    def __init__(self, advisor: LlmAdvisor, settings: Settings) -> None:
        super().__init__("PriorityAgent")
        self._advisor = advisor
        self._settings = settings

    def run(self, context: dict[str, Any]) -> AgentMessage:
        """Rank zones in descending urgency with full per-term score breakdown."""
        assessments: list[DamageAssessment] = context["assessments"]
        zone_spatial: dict[str, dict[str, Any]] = context["zone_spatial"]
        detections: list[Detection] = context["detections"]

        max_pop = max((z["population_at_risk"] for z in zone_spatial.values()), default=1)
        max_fac = max(
            (z["nearest_facility_distance_m"] for z in zone_spatial.values()), default=1.0
        )

        unsorted: list[PriorityZone] = []
        for assessment in assessments:
            sp = zone_spatial[assessment.zone_id]
            breakdown = compute_priority_breakdown(
                damage_grade=assessment.overall_grade,
                population_at_risk=sp["population_at_risk"],
                max_population=max_pop,
                accessibility_score=sp["accessibility_score"],
                facility_distance_m=sp["nearest_facility_distance_m"],
                max_facility_distance_m=max_fac,
                settings=self._settings,
            )
            zone_dets = [
                d
                for d in detections
                if haversine_m(d.lat_deg, d.lon_deg, sp["center_lat_deg"], sp["center_lon_deg"])
                <= 350.0
            ]
            unsorted.append(
                PriorityZone(
                    zone_id=assessment.zone_id,
                    zone_name=sp["zone_name"],
                    center_lat_deg=sp["center_lat_deg"],
                    center_lon_deg=sp["center_lon_deg"],
                    nearest_node=sp["nearest_node"],
                    estimated_population_at_risk=sp["population_at_risk"],
                    accessibility_score=sp["accessibility_score"],
                    nearest_facility_name=sp["nearest_facility_name"],
                    nearest_facility_distance_m=sp["nearest_facility_distance_m"],
                    damage_grade=assessment.overall_grade,
                    priority_rank=1,
                    priority_breakdown=breakdown,
                    detected_people_count=sum(
                        1 for d in zone_dets if d.object_class == ObjectClass.PERSON
                    ),
                    detected_vehicles_count=sum(
                        1 for d in zone_dets if d.object_class == ObjectClass.VEHICLE
                    ),
                    detected_buildings_count=sum(
                        1 for d in zone_dets if d.object_class == ObjectClass.BUILDING
                    ),
                )
            )

        ranked = sorted(
            unsorted,
            key=lambda z: z.priority_breakdown.total_score,
            reverse=True,
        )
        ranked = [z.model_copy(update={"priority_rank": i + 1}) for i, z in enumerate(ranked)]
        top_zone = ranked[0]

        advice = self._advisor.advise(
            task_name="prioritisation",
            data_payload={
                "ranked_zones": [
                    {
                        "zone_id": z.zone_id,
                        "rank": z.priority_rank,
                        "score": z.priority_breakdown.total_score,
                    }
                    for z in ranked
                ]
            },
            schema=AgentAdviceSchema,
            fallback_fn=lambda: AgentAdviceSchema(
                summary=(
                    f"Top priority sector is {top_zone.zone_name} "
                    f"(score={top_zone.priority_breakdown.total_score:.3f}, "
                    f"pop={top_zone.estimated_population_at_risk}, "
                    f"damage={top_zone.damage_grade.value})."
                ),
                key_risks=[f"Rank #{z.priority_rank}: {z.zone_id}" for z in ranked],
                confidence=0.92,
            ),
        )
        return AgentMessage(
            sender=self.name,
            payload={"priority_zones": ranked},
            confidence=advice.confidence,
            evidence=[f"{z.zone_id}: score={z.priority_breakdown.total_score:.3f}" for z in ranked],
            explanation=advice.summary,
        )
