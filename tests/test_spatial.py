"""Unit tests for NetworkX spatial reasoning, flood-avoiding routing, and facilities."""

from __future__ import annotations

from disaster_ai.demo_data import build_synthetic_scene
from disaster_ai.models import Facility
from disaster_ai.spatial import (
    compute_zone_accessibility,
    find_safe_route,
    nearest_operational_facility,
)


def test_safe_route_avoids_flooded_edges() -> None:
    """Shortest safe route to ZONE_B_FLOOD detours around flooded edges E4 and E7."""
    scene = build_synthetic_scene(seed=2026, num_frames=1)
    route = find_safe_route(scene.road_edges, "STAGING_WEST", "ZONE_B_FLOOD")
    assert route.reachable is True
    node_ids = [s.node_id for s in route.steps]
    assert node_ids == [
        "STAGING_WEST",
        "JUNCTION_NORTH",
        "ZONE_A_NORTH",
        "ZONE_C_EAST",
        "ZONE_B_FLOOD",
    ]
    assert route.distance_m == 1020.0


def test_unreachable_when_all_routes_flooded() -> None:
    """When all incoming edges are flooded, find_safe_route returns reachable=False."""
    scene = build_synthetic_scene(seed=2026, num_frames=1)
    all_flooded = [e.model_copy(update={"flooded": True}) for e in scene.road_edges]
    route = find_safe_route(all_flooded, "STAGING_WEST", "ZONE_B_FLOOD")
    assert route.reachable is False
    assert route.steps == []


def test_accessibility_and_nearest_operational_facility() -> None:
    """Accessibility drops for flooded sectors and non-operational facilities are skipped."""
    scene = build_synthetic_scene(seed=2026, num_frames=1)
    acc_north = compute_zone_accessibility(scene.road_edges, ["STAGING_WEST"], "ZONE_A_NORTH")
    acc_flood = compute_zone_accessibility(scene.road_edges, ["STAGING_WEST"], "ZONE_B_FLOOD")
    assert acc_north > acc_flood

    facilities = [
        Facility(
            facility_id="F1",
            name="Closed Clinic",
            facility_type="hospital",
            lat_deg=13.0820,
            lon_deg=80.2718,
            operational=False,
        ),
        scene.facilities[0],
    ]
    nearest, dist_m = nearest_operational_facility(13.0820, 80.2718, facilities)
    assert nearest is not None
    assert nearest.facility_id == scene.facilities[0].facility_id
    assert dist_m > 0.0
