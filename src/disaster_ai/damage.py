"""Multi-temporal before/after change detection and damage grading."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from disaster_ai.config import Settings
from disaster_ai.ingest import SatelliteSceneBundle
from disaster_ai.models import DamageAssessment, DamageGrade, Detection, ObjectClass, RoadEdge


def grade_damage_index(damage_index: float, settings: Settings) -> DamageGrade:
    """Map normalized damage index [0, 1] to discrete DamageGrade using config thresholds."""
    if damage_index >= settings.damage_destroyed_threshold:
        return DamageGrade.DESTROYED
    if damage_index >= settings.damage_major_threshold:
        return DamageGrade.MAJOR
    if damage_index >= settings.damage_minor_threshold:
        return DamageGrade.MINOR
    return DamageGrade.NONE


def compute_change_map(
    before_rgb: NDArray[np.uint8],
    after_rgb: NDArray[np.uint8],
    sar_change_map: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]:
    """Compute normalized [0, 1] multi-temporal change map fusing optical and SAR inputs."""
    if before_rgb.shape != after_rgb.shape:
        after_rgb = cv2.resize(
            after_rgb, (before_rgb.shape[1], before_rgb.shape[0]), interpolation=cv2.INTER_AREA
        )
    diff_optical = np.abs(after_rgb.astype(np.float32) - before_rgb.astype(np.float32)) / 255.0
    optical_mag = np.mean(diff_optical, axis=2)

    if sar_change_map is not None:
        if sar_change_map.shape != optical_mag.shape:
            sar_resized = cv2.resize(
                sar_change_map,
                (optical_mag.shape[1], optical_mag.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            sar_resized = sar_change_map
        fused = 0.55 * optical_mag + 0.45 * np.clip(sar_resized, 0.0, 1.0)
    else:
        fused = optical_mag
    return np.clip(fused, 0.0, 1.0).astype(np.float32)


def _zone_quadrant_slices(height: int, width: int) -> dict[str, tuple[slice, slice]]:
    """Divide satellite tile into operational assessment sectors."""
    mid_h, mid_w = height // 2, width // 2
    return {
        "ZONE_A_NORTH": (slice(0, mid_h), slice(0, mid_w)),
        "ZONE_B_FLOOD": (slice(mid_h, height), slice(0, width)),
        "ZONE_C_EAST": (slice(0, mid_h), slice(mid_w, width)),
    }


def assess_multitemporal_damage(
    satellite: SatelliteSceneBundle,
    detections: list[Detection],
    road_edges: list[RoadEdge],
    settings: Settings,
) -> tuple[list[DamageAssessment], list[Detection]]:
    """Assess building, road, and flood damage across zones using before/after comparison."""
    change_map = compute_change_map(
        satellite.before_rgb, satellite.after_rgb, satellite.sar_change_map
    )
    height, width = change_map.shape
    quadrants = _zone_quadrant_slices(height, width)

    flood_detections = sum(1 for d in detections if d.object_class == ObjectClass.FLOODED_AREA)
    building_detections = sum(1 for d in detections if d.object_class == ObjectClass.BUILDING)
    flooded_road_ratio = sum(1 for e in road_edges if e.flooded) / max(len(road_edges), 1)

    assessments: list[DamageAssessment] = []
    for zone_id, (row_sl, col_sl) in quadrants.items():
        patch = change_map[row_sl, col_sl]
        sar_patch = (
            satellite.sar_change_map[row_sl, col_sl]
            if satellite.sar_change_map is not None
            else patch
        )
        building_idx = float(np.clip(np.percentile(patch, 85), 0.0, 1.0))
        flood_ratio = float(np.mean(patch > settings.damage_minor_threshold))
        road_idx = float(np.clip(0.5 * flooded_road_ratio + 0.5 * flood_ratio, 0.0, 1.0))
        sar_idx = float(np.clip(np.mean(sar_patch), 0.0, 1.0))

        combined = float(
            np.clip(0.45 * building_idx + 0.30 * road_idx + 0.25 * flood_ratio, 0.0, 1.0)
        )
        grade = grade_damage_index(combined, settings)

        affected_bldgs = max(
            1 if grade != DamageGrade.NONE else 0, round(building_detections * flood_ratio)
        )
        damaged_roads = sum(1 for e in road_edges if e.flooded) if zone_id == "ZONE_B_FLOOD" else 0
        explanation = (
            f"{zone_id}: optical+SAR change index={building_idx:.2f}, "
            f"flood extent={flood_ratio:.2%}, road impact={road_idx:.2f} -> grade {grade.value}."
        )
        assessments.append(
            DamageAssessment(
                zone_id=zone_id,
                building_damage_index=round(building_idx, 3),
                road_damage_index=round(road_idx, 3),
                flood_extent_ratio=round(flood_ratio, 3),
                sar_change_index=round(sar_idx, 3),
                overall_grade=grade,
                affected_buildings_count=affected_bldgs,
                damaged_roads_count=damaged_roads,
                explanation=explanation,
            )
        )

    # Propagate highest observed building/flood damage grade onto detections
    dominant_grade = max(
        (a.overall_grade for a in assessments),
        key=lambda g: [
            DamageGrade.NONE,
            DamageGrade.MINOR,
            DamageGrade.MAJOR,
            DamageGrade.DESTROYED,
        ].index(g),
        default=DamageGrade.NONE,
    )
    updated_detections = [
        d.model_copy(
            update={
                "damage_grade": dominant_grade
                if d.object_class in {ObjectClass.BUILDING, ObjectClass.FLOODED_AREA}
                else DamageGrade.MINOR
            }
        )
        for d in detections
    ]
    if flood_detections == 0 and len(updated_detections) > 0:
        # Preserve detections even if flood polygons were absent
        return assessments, updated_detections
    return assessments, updated_detections
