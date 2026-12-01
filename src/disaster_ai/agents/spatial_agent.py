"""Spatial Reasoning Agent: road accessibility, safe routing, facilities, population."""

from __future__ import annotations

from typing import Any

from disaster_ai.agents.base import BaseAgent
from disaster_ai.agents.llm import AgentAdviceSchema, LlmAdvisor
from disaster_ai.models import (
    AgentMessage,
    Facility,
    ResponseResource,
    RoadEdge,
)
from disaster_ai.spatial import (
    compute_zone_accessibility,
    nearest_graph_node,
    nearest_operational_facility,
)

_ZONE_CENTROIDS: dict[str, tuple[str, float, float]] = {
    "ZONE_A_NORTH": ("Sector A - North Ridge", 13.0835, 80.2725),
    "ZONE_B_FLOOD": ("Sector B - River Basin", 13.0820, 80.2718),
    "ZONE_C_EAST": ("Sector C - East Industrial", 13.0818, 80.2738),
}


class SpatialReasoningAgent(BaseAgent):
    """Evaluates road accessibility, nearest critical facilities, and population at risk."""

    def __init__(self, advisor: LlmAdvisor) -> None:
        super().__init__("SpatialReasoningAgent")
        self._advisor = advisor

    def run(self, context: dict[str, Any]) -> AgentMessage:
        """Compute spatial metrics per assessment zone."""
        road_edges: list[RoadEdge] = context["road_edges"]
        facilities: list[Facility] = context["facilities"]
        resources: list[ResponseResource] = context["resources"]
        zone_populations: dict[str, int] = context["zone_populations"]
        staging_nodes = sorted({r.staging_node for r in resources})

        zone_spatial: dict[str, dict[str, Any]] = {}
        for zone_id, (zone_name, lat_deg, lon_deg) in _ZONE_CENTROIDS.items():
            node_id = nearest_graph_node(lat_deg, lon_deg, road_edges)
            accessibility = compute_zone_accessibility(road_edges, staging_nodes, node_id)
            nearest_fac, fac_dist_m = nearest_operational_facility(lat_deg, lon_deg, facilities)
            zone_spatial[zone_id] = {
                "zone_name": zone_name,
                "center_lat_deg": lat_deg,
                "center_lon_deg": lon_deg,
                "nearest_node": node_id,
                "accessibility_score": accessibility,
                "nearest_facility_name": nearest_fac.name if nearest_fac else "None",
                "nearest_facility_distance_m": fac_dist_m,
                "population_at_risk": int(zone_populations.get(zone_id, 0)),
            }

        flooded_edges = [e.edge_id for e in road_edges if e.flooded]
        advice = self._advisor.advise(
            task_name="spatial_reasoning",
            data_payload={"flooded_edges": flooded_edges, "zones": zone_spatial},
            schema=AgentAdviceSchema,
            fallback_fn=lambda: AgentAdviceSchema(
                summary=(
                    f"Road network analysis identified {len(flooded_edges)} flooded segments "
                    f"({', '.join(flooded_edges) or 'none'}); detours computed to all sectors."
                ),
                key_risks=[
                    f"{zid}: accessibility={info['accessibility_score']:.2f}"
                    for zid, info in zone_spatial.items()
                ],
                confidence=0.91,
            ),
        )
        return AgentMessage(
            sender=self.name,
            payload={"zone_spatial": zone_spatial, "flooded_edges": flooded_edges},
            confidence=advice.confidence,
            evidence=[f"flooded_edges={len(flooded_edges)}", f"facilities={len(facilities)}"],
            explanation=advice.summary,
        )
