"""Pydantic v2 domain models with strict finite-number and range validation."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator


def _require_finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Value must be finite (not NaN or infinity)")
    return value


FiniteFloat = Annotated[float, AfterValidator(_require_finite)]


class StrictModel(BaseModel):
    """Base model forbidding NaN/Inf and unexpected fields."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ObjectClass(StrEnum):
    """Target classes detected in UAV and satellite disaster imagery."""

    PERSON = "person"
    VEHICLE = "vehicle"
    BUILDING = "building"
    FLOODED_AREA = "flooded_area"


class DamageGrade(StrEnum):
    """Multi-temporal structural and infrastructure damage severity."""

    NONE = "none"
    MINOR = "minor"
    MAJOR = "major"
    DESTROYED = "destroyed"


class BoundingBoxPx(StrictModel):
    """Pixel-space bounding box in image coordinates."""

    x_min_px: FiniteFloat = Field(ge=0.0)
    y_min_px: FiniteFloat = Field(ge=0.0)
    x_max_px: FiniteFloat = Field(gt=0.0)
    y_max_px: FiniteFloat = Field(gt=0.0)

    @model_validator(mode="after")
    def _validate_order(self) -> BoundingBoxPx:
        if self.x_max_px <= self.x_min_px or self.y_max_px <= self.y_min_px:
            raise ValueError("Bounding box max coordinates must exceed min coordinates")
        return self

    @property
    def center_px(self) -> tuple[float, float]:
        """Return (u, v) center pixel coordinates."""
        return (
            0.5 * (self.x_min_px + self.x_max_px),
            0.5 * (self.y_min_px + self.y_max_px),
        )


class CameraIntrinsics(StrictModel):
    """Pinhole camera intrinsic parameters and Brown-Conrady distortion coefficients."""

    fx_px: FiniteFloat = Field(gt=0.0, le=50000.0)
    fy_px: FiniteFloat = Field(gt=0.0, le=50000.0)
    cx_px: FiniteFloat = Field(ge=0.0, le=20000.0)
    cy_px: FiniteFloat = Field(ge=0.0, le=20000.0)
    width_px: int = Field(ge=64, le=8192)
    height_px: int = Field(ge=64, le=8192)
    k1: FiniteFloat = Field(default=0.0, ge=-2.0, le=2.0)
    k2: FiniteFloat = Field(default=0.0, ge=-2.0, le=2.0)
    p1: FiniteFloat = Field(default=0.0, ge=-1.0, le=1.0)
    p2: FiniteFloat = Field(default=0.0, ge=-1.0, le=1.0)


class UavPose(StrictModel):
    """UAV GNSS position, platform attitude, gimbal orientation, and 1-sigma errors."""

    lat_deg: FiniteFloat = Field(ge=-90.0, le=90.0)
    lon_deg: FiniteFloat = Field(ge=-180.0, le=180.0)
    altitude_agl_m: FiniteFloat = Field(gt=1.0, le=10000.0)
    yaw_deg: FiniteFloat = Field(default=0.0, ge=-360.0, le=360.0)
    pitch_deg: FiniteFloat = Field(default=0.0, ge=-89.0, le=89.0)
    roll_deg: FiniteFloat = Field(default=0.0, ge=-89.0, le=89.0)
    gimbal_pitch_deg: FiniteFloat = Field(default=-90.0, ge=-90.0, le=45.0)
    gimbal_yaw_deg: FiniteFloat = Field(default=0.0, ge=-360.0, le=360.0)
    gimbal_roll_deg: FiniteFloat = Field(default=0.0, ge=-90.0, le=90.0)
    gnss_sigma_m: FiniteFloat = Field(default=2.0, ge=0.0, le=100.0)
    attitude_sigma_deg: FiniteFloat = Field(default=0.5, ge=0.0, le=20.0)
    altitude_sigma_m: FiniteFloat = Field(default=1.0, ge=0.0, le=100.0)
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Detection(StrictModel):
    """Georeferenced detection derived from UAV or satellite imagery."""

    detection_id: str = Field(min_length=1, max_length=64)
    object_class: ObjectClass
    confidence: FiniteFloat = Field(ge=0.0, le=1.0)
    bbox_px: BoundingBoxPx
    lat_deg: FiniteFloat = Field(ge=-90.0, le=90.0)
    lon_deg: FiniteFloat = Field(ge=-180.0, le=180.0)
    uncertainty_m: FiniteFloat = Field(ge=0.0, le=5000.0)
    frame_index: int = Field(ge=0)
    timestamp_utc: datetime
    damage_grade: DamageGrade = DamageGrade.NONE


class SatelliteTileMetadata(StrictModel):
    """Metadata for optical, SAR, or hyperspectral satellite tiles (e.g., ISRO DMSP)."""

    tile_id: str = Field(min_length=1, max_length=64)
    sensor_type: str = Field(min_length=2, max_length=32)
    source_program: str = Field(default="ISRO Disaster Management Support Programme (DMSP)")
    captured_at_utc: datetime
    min_lat_deg: FiniteFloat = Field(ge=-90.0, le=90.0)
    max_lat_deg: FiniteFloat = Field(ge=-90.0, le=90.0)
    min_lon_deg: FiniteFloat = Field(ge=-180.0, le=180.0)
    max_lon_deg: FiniteFloat = Field(ge=-180.0, le=180.0)
    gsd_m: FiniteFloat = Field(gt=0.05, le=1000.0)


class Facility(StrictModel):
    """Critical facility such as hospital, emergency shelter, or helipad."""

    facility_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=128)
    facility_type: str = Field(min_length=1, max_length=64)
    lat_deg: FiniteFloat = Field(ge=-90.0, le=90.0)
    lon_deg: FiniteFloat = Field(ge=-180.0, le=180.0)
    operational: bool = True


class RoadEdge(StrictModel):
    """Directed or undirected road segment with flood-inundation state."""

    edge_id: str = Field(min_length=1, max_length=64)
    from_node: str = Field(min_length=1, max_length=64)
    to_node: str = Field(min_length=1, max_length=64)
    from_lat_deg: FiniteFloat = Field(ge=-90.0, le=90.0)
    from_lon_deg: FiniteFloat = Field(ge=-180.0, le=180.0)
    to_lat_deg: FiniteFloat = Field(ge=-90.0, le=90.0)
    to_lon_deg: FiniteFloat = Field(ge=-180.0, le=180.0)
    length_m: FiniteFloat = Field(gt=0.0, le=500000.0)
    flooded: bool = False
    flood_depth_m: FiniteFloat = Field(default=0.0, ge=0.0, le=50.0)
    damage_grade: DamageGrade = DamageGrade.NONE


class ResponseResource(StrictModel):
    """Available emergency response unit stationed at a staging node."""

    resource_id: str = Field(min_length=1, max_length=64)
    resource_type: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=128)
    capacity: int = Field(ge=1, le=10000)
    staging_node: str = Field(min_length=1, max_length=64)
    lat_deg: FiniteFloat = Field(ge=-90.0, le=90.0)
    lon_deg: FiniteFloat = Field(ge=-180.0, le=180.0)


class DamageAssessment(StrictModel):
    """Before/after multi-temporal damage summary for assets and infrastructure."""

    zone_id: str = Field(min_length=1, max_length=64)
    building_damage_index: FiniteFloat = Field(ge=0.0, le=1.0)
    road_damage_index: FiniteFloat = Field(ge=0.0, le=1.0)
    flood_extent_ratio: FiniteFloat = Field(ge=0.0, le=1.0)
    sar_change_index: FiniteFloat = Field(default=0.0, ge=0.0, le=1.0)
    overall_grade: DamageGrade
    affected_buildings_count: int = Field(ge=0)
    damaged_roads_count: int = Field(ge=0)
    explanation: str = Field(min_length=1, max_length=1000)


class PriorityBreakdown(StrictModel):
    """Transparent per-term contribution to a zone's priority score."""

    damage_term: FiniteFloat = Field(ge=0.0, le=1.0)
    population_term: FiniteFloat = Field(ge=0.0, le=1.0)
    inaccessibility_term: FiniteFloat = Field(ge=0.0, le=1.0)
    facility_term: FiniteFloat = Field(ge=0.0, le=1.0)
    total_score: FiniteFloat = Field(ge=0.0, le=1.0)


class PriorityZone(StrictModel):
    """Ranked operational sector with spatial, damage, and population context."""

    zone_id: str = Field(min_length=1, max_length=64)
    zone_name: str = Field(min_length=1, max_length=128)
    center_lat_deg: FiniteFloat = Field(ge=-90.0, le=90.0)
    center_lon_deg: FiniteFloat = Field(ge=-180.0, le=180.0)
    nearest_node: str = Field(min_length=1, max_length=64)
    estimated_population_at_risk: int = Field(ge=0)
    accessibility_score: FiniteFloat = Field(ge=0.0, le=1.0)
    nearest_facility_name: str = Field(min_length=1, max_length=128)
    nearest_facility_distance_m: FiniteFloat = Field(ge=0.0)
    damage_grade: DamageGrade
    priority_rank: int = Field(ge=1)
    priority_breakdown: PriorityBreakdown
    detected_people_count: int = Field(ge=0)
    detected_vehicles_count: int = Field(ge=0)
    detected_buildings_count: int = Field(ge=0)


class RouteStep(StrictModel):
    """Waypoint along a safe response route avoiding flooded roads."""

    node_id: str = Field(min_length=1, max_length=64)
    lat_deg: FiniteFloat = Field(ge=-90.0, le=90.0)
    lon_deg: FiniteFloat = Field(ge=-180.0, le=180.0)


class Recommendation(StrictModel):
    """Explainable emergency response dispatch recommendation."""

    recommendation_id: str = Field(min_length=1, max_length=64)
    target_zone_id: str = Field(min_length=1, max_length=64)
    target_zone_name: str = Field(min_length=1, max_length=128)
    resource_id: str = Field(min_length=1, max_length=64)
    resource_type: str = Field(min_length=1, max_length=64)
    resource_name: str = Field(min_length=1, max_length=128)
    supplies: list[str] = Field(default_factory=list)
    route_reachable: bool
    route_distance_m: FiniteFloat = Field(ge=0.0)
    route_nodes: list[RouteStep] = Field(default_factory=list)
    reason: str = Field(min_length=1, max_length=1500)


class AgentMessage(StrictModel):
    """Typed message exchanged between specialized agents and the orchestrator."""

    sender: str = Field(min_length=1, max_length=64)
    payload: dict[str, Any] = Field(default_factory=dict)
    confidence: FiniteFloat = Field(ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)
    explanation: str = Field(min_length=1, max_length=2000)


class MissionSummary(StrictModel):
    """High-level summary metrics for a completed disaster assessment mission."""

    mission_id: str = Field(min_length=1, max_length=64)
    created_at_utc: datetime
    mode: str = Field(min_length=1, max_length=32)
    total_detections: int = Field(ge=0)
    people_count: int = Field(ge=0)
    vehicles_count: int = Field(ge=0)
    buildings_count: int = Field(ge=0)
    flooded_areas_count: int = Field(ge=0)
    overall_damage_grade: DamageGrade
    mean_georef_uncertainty_m: FiniteFloat = Field(ge=0.0)
    recommendations_count: int = Field(ge=0)
    executive_summary: str = Field(min_length=1, max_length=3000)


class MissionResult(StrictModel):
    """Complete output artifact bundle and structured analysis for a mission."""

    summary: MissionSummary
    detections: list[Detection] = Field(default_factory=list)
    damage_assessments: list[DamageAssessment] = Field(default_factory=list)
    priority_zones: list[PriorityZone] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    facilities: list[Facility] = Field(default_factory=list)
    road_edges: list[RoadEdge] = Field(default_factory=list)
    agent_messages: list[AgentMessage] = Field(default_factory=list)
    geojson_path: str | None = None
    csv_path: str | None = None
    vtt_path: str | None = None
    video_path: str | None = None
