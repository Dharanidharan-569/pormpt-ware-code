"""Spatial reasoning: cached NetworkX road graph, safe routing, facilities, population."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import networkx as nx

from disaster_ai.models import Facility, RoadEdge, RouteStep


@dataclass(frozen=True, slots=True)
class SafeRouteResult:
    """Shortest drivable route avoiding flooded road edges."""

    reachable: bool
    distance_m: float
    steps: list[RouteStep]


def haversine_m(lat1_deg: float, lon1_deg: float, lat2_deg: float, lon2_deg: float) -> float:
    """Compute WGS84 great-circle distance in metres."""
    radius_m = 6_371_000.0
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1_deg, lon1_deg, lat2_deg, lon2_deg))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    return 2.0 * radius_m * math.asin(min(1.0, math.sqrt(a)))


@lru_cache(maxsize=32)
def _build_cached_graph(
    edge_key: tuple[tuple[str, str, float, float, float, float, float, bool], ...],
    *,
    avoid_flooded: bool,
) -> nx.Graph:
    """Build and cache an undirected NetworkX road graph from immutable edge tuples."""
    graph = nx.Graph()
    for u, v, u_lat, u_lon, v_lat, v_lon, length_m, flooded in edge_key:
        graph.add_node(u, lat_deg=u_lat, lon_deg=u_lon)
        graph.add_node(v, lat_deg=v_lat, lon_deg=v_lon)
        if avoid_flooded and flooded:
            continue
        graph.add_edge(u, v, weight=length_m, flooded=flooded)
    return graph


def _freeze_edges(
    road_edges: list[RoadEdge],
) -> tuple[tuple[str, str, float, float, float, float, float, bool], ...]:
    return tuple(
        (
            e.from_node,
            e.to_node,
            e.from_lat_deg,
            e.from_lon_deg,
            e.to_lat_deg,
            e.to_lon_deg,
            e.length_m,
            e.flooded,
        )
        for e in road_edges
    )


def find_safe_route(
    road_edges: list[RoadEdge],
    start_node: str,
    target_node: str,
) -> SafeRouteResult:
    """Compute shortest safe route avoiding flooded road segments."""
    graph = _build_cached_graph(_freeze_edges(road_edges), avoid_flooded=True)
    if start_node not in graph or target_node not in graph:
        return SafeRouteResult(reachable=False, distance_m=0.0, steps=[])
    try:
        path = nx.shortest_path(graph, source=start_node, target=target_node, weight="weight")
        dist = float(
            nx.shortest_path_length(graph, source=start_node, target=target_node, weight="weight")
        )
    except nx.NetworkXNoPath:
        return SafeRouteResult(reachable=False, distance_m=0.0, steps=[])

    steps = [
        RouteStep(
            node_id=node_id,
            lat_deg=float(graph.nodes[node_id]["lat_deg"]),
            lon_deg=float(graph.nodes[node_id]["lon_deg"]),
        )
        for node_id in path
    ]
    return SafeRouteResult(reachable=True, distance_m=round(dist, 2), steps=steps)


def compute_zone_accessibility(
    road_edges: list[RoadEdge],
    staging_nodes: list[str],
    target_node: str,
) -> float:
    """Compute road accessibility score in [0, 1] considering flooded road closures."""
    safe_graph = _build_cached_graph(_freeze_edges(road_edges), avoid_flooded=True)
    full_graph = _build_cached_graph(_freeze_edges(road_edges), avoid_flooded=False)
    if target_node not in full_graph:
        return 0.0

    incident_full = list(full_graph.edges(target_node))
    incident_safe = list(safe_graph.edges(target_node)) if target_node in safe_graph else []
    incident_ratio = len(incident_safe) / max(len(incident_full), 1)

    best_detour_factor = 0.0
    for start in staging_nodes:
        safe = find_safe_route(road_edges, start, target_node)
        if not safe.reachable:
            continue
        try:
            nominal_dist = float(
                nx.shortest_path_length(
                    full_graph, source=start, target=target_node, weight="weight"
                )
            )
        except nx.NetworkXNoPath:
            continue
        ratio = min(1.0, nominal_dist / max(safe.distance_m, 1.0))
        best_detour_factor = max(best_detour_factor, ratio)

    if best_detour_factor == 0.0:
        return 0.0
    return round(0.5 * incident_ratio + 0.5 * best_detour_factor, 3)


def nearest_operational_facility(
    lat_deg: float,
    lon_deg: float,
    facilities: list[Facility],
) -> tuple[Facility | None, float]:
    """Return nearest operational facility and distance in metres."""
    operational = [f for f in facilities if f.operational]
    if not operational:
        return None, 0.0
    nearest = min(
        operational,
        key=lambda f: haversine_m(lat_deg, lon_deg, f.lat_deg, f.lon_deg),
    )
    dist_m = haversine_m(lat_deg, lon_deg, nearest.lat_deg, nearest.lon_deg)
    return nearest, round(dist_m, 2)


def nearest_graph_node(
    lat_deg: float,
    lon_deg: float,
    road_edges: list[RoadEdge],
) -> str:
    """Find closest road network node to a WGS84 coordinate."""
    graph = _build_cached_graph(_freeze_edges(road_edges), avoid_flooded=False)
    if graph.number_of_nodes() == 0:
        return "UNKNOWN"
    return min(
        graph.nodes,
        key=lambda n: haversine_m(
            lat_deg, lon_deg, float(graph.nodes[n]["lat_deg"]), float(graph.nodes[n]["lon_deg"])
        ),
    )
