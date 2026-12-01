"""Emergency Response Planning Agent: explainable resource dispatch and safe routing."""

from __future__ import annotations

from typing import Any

from disaster_ai.agents.base import BaseAgent
from disaster_ai.agents.llm import AgentAdviceSchema, LlmAdvisor
from disaster_ai.models import (
    AgentMessage,
    PriorityZone,
    Recommendation,
    ResponseResource,
    RoadEdge,
)
from disaster_ai.spatial import find_safe_route

_SUPPLIES_BY_RESOURCE: dict[str, list[str]] = {
    "rescue_boat_team": ["Inflatable rescue boat", "Life jackets (20)", "Throw bags", "VHF radio"],
    "ambulance_unit": ["Trauma stabilization kit", "Oxygen cylinders", "Thermal blankets"],
    "medical_relief_team": ["Water purification tablets", "First-aid kits (30)", "Dry rations"],
}


def _select_resource_for_zone(
    zone: PriorityZone,
    available: list[ResponseResource],
    road_edges: list[RoadEdge],
) -> tuple[ResponseResource, Any]:
    """Match the best available resource considering flood inaccessibility and safe route."""
    if zone.accessibility_score < 0.7:
        preferred_order = ["rescue_boat_team", "medical_relief_team", "ambulance_unit"]
    else:
        preferred_order = ["ambulance_unit", "medical_relief_team", "rescue_boat_team"]

    def sort_key(res: ResponseResource) -> tuple[int, float]:
        pref_idx = (
            preferred_order.index(res.resource_type) if res.resource_type in preferred_order else 99
        )
        route = find_safe_route(road_edges, res.staging_node, zone.nearest_node)
        dist = route.distance_m if route.reachable else 1e9
        return (pref_idx, dist)

    chosen = min(available, key=sort_key)
    route = find_safe_route(road_edges, chosen.staging_node, zone.nearest_node)
    return chosen, route


class EmergencyResponsePlannerAgent(BaseAgent):
    """Assigns teams, boats, ambulances, and supplies to ranked zones with explainable reasons."""

    def __init__(self, advisor: LlmAdvisor) -> None:
        super().__init__("EmergencyResponsePlannerAgent")
        self._advisor = advisor

    def run(self, context: dict[str, Any]) -> AgentMessage:
        """Generate explainable resource assignments with flood-avoiding routes."""
        ranked_zones: list[PriorityZone] = context["priority_zones"]
        resources: list[ResponseResource] = list(context["resources"])
        road_edges: list[RoadEdge] = context["road_edges"]

        recommendations: list[Recommendation] = []
        remaining = list(resources)
        for idx, zone in enumerate(ranked_zones):
            if not remaining:
                remaining = list(resources)
            chosen, route = _select_resource_for_zone(zone, remaining, road_edges)
            if chosen in remaining:
                remaining.remove(chosen)

            supplies = _SUPPLIES_BY_RESOURCE.get(
                chosen.resource_type, ["Emergency medical & relief kit"]
            )
            path_summary = (
                " -> ".join(step.node_id for step in route.steps)
                if route.reachable
                else "No dry road corridor; deploy amphibious/air support"
            )
            reason = (
                f"Rank #{zone.priority_rank} ({zone.zone_name}) scored "
                f"{zone.priority_breakdown.total_score:.3f} with "
                f"{zone.estimated_population_at_risk} residents at risk, "
                f"damage grade '{zone.damage_grade.value}', and accessibility "
                f"{zone.accessibility_score:.2f}. Dispatched {chosen.name} "
                f"via dry route ({path_summary}, {route.distance_m:.0f} m) "
                f"near {zone.nearest_facility_name}."
            )
            recommendations.append(
                Recommendation(
                    recommendation_id=f"REC-{idx + 1:03d}",
                    target_zone_id=zone.zone_id,
                    target_zone_name=zone.zone_name,
                    resource_id=chosen.resource_id,
                    resource_type=chosen.resource_type,
                    resource_name=chosen.name,
                    supplies=supplies,
                    route_reachable=route.reachable,
                    route_distance_m=route.distance_m,
                    route_nodes=route.steps,
                    reason=reason,
                )
            )

        advice = self._advisor.advise(
            task_name="emergency_response_planning",
            data_payload={
                "recommendations": [
                    {
                        "zone": r.target_zone_id,
                        "resource": r.resource_name,
                        "distance_m": r.route_distance_m,
                        "reachable": r.route_reachable,
                    }
                    for r in recommendations
                ]
            },
            schema=AgentAdviceSchema,
            fallback_fn=lambda: AgentAdviceSchema(
                summary=(
                    f"Generated {len(recommendations)} dispatch recommendations avoiding "
                    "flooded road segments, prioritizing highest-risk population sectors."
                ),
                key_risks=[r.reason for r in recommendations[:2]],
                confidence=0.90,
            ),
        )
        return AgentMessage(
            sender=self.name,
            payload={"recommendations": recommendations},
            confidence=advice.confidence,
            evidence=[f"{r.recommendation_id}->{r.target_zone_id}" for r in recommendations],
            explanation=advice.summary,
        )
