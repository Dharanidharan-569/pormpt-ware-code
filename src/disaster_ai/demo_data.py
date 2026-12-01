"""Deterministic seeded synthetic flood disaster scene generator for DEMO_MODE=1."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import cv2
import numpy as np
from numpy.typing import NDArray

from disaster_ai.ingest import SatelliteSceneBundle, SatelliteSource
from disaster_ai.models import (
    CameraIntrinsics,
    Facility,
    ResponseResource,
    RoadEdge,
    SatelliteTileMetadata,
    UavPose,
)


@dataclass(frozen=True, slots=True)
class UavFramePacket:
    """Single UAV video frame paired with synchronized GNSS and pose metadata."""

    frame_index: int
    frame_bgr: NDArray[np.uint8]
    pose: UavPose
    intrinsics: CameraIntrinsics


@dataclass(frozen=True, slots=True)
class SyntheticScene:
    """Complete multimodal synthetic flood disaster dataset."""

    satellite: SatelliteSceneBundle
    uav_frames: list[UavFramePacket]
    facilities: list[Facility]
    road_edges: list[RoadEdge]
    resources: list[ResponseResource]
    zone_populations: dict[str, int]


class SyntheticSatelliteSource(SatelliteSource):
    """ISRO DMSP-compatible synthetic optical + SAR satellite source for offline demos."""

    def __init__(self, seed: int = 2026) -> None:
        self._seed = seed

    def load_scene(self) -> SatelliteSceneBundle:
        """Generate paired before/after optical tiles and synthetic SAR change index."""
        rng = np.random.default_rng(self._seed)
        size = 256
        before = np.full((size, size, 3), (70, 115, 75), dtype=np.uint8)
        # Draw urban blocks and road corridors in before image
        for row in range(24, 220, 48):
            for col in range(24, 220, 48):
                color = (160, 160, 170) if (row + col) % 2 == 0 else (180, 150, 130)
                cv2.rectangle(before, (col, row), (col + 26, row + 26), color, -1)
        cv2.line(before, (16, 128), (240, 128), (110, 110, 110), 6)
        cv2.line(before, (128, 16), (128, 240), (110, 110, 110), 6)

        after = before.copy()
        # Simulate floodwater inundation in southern & eastern quadrants (BGR muddy blue)
        cv2.rectangle(after, (110, 115), (245, 245), (165, 115, 55), -1)
        # Simulate severe structural debris in north-east sector
        cv2.rectangle(after, (150, 35), (210, 85), (75, 75, 95), -1)
        noise = rng.integers(-6, 7, size=after.shape, dtype=np.int16)
        after = np.clip(after.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Synthetic SAR backscatter drop map (0..1 change magnitude)
        sar_change = np.zeros((size, size), dtype=np.float32)
        sar_change[115:245, 110:245] = 0.78
        sar_change[35:85, 150:210] = 0.55

        metadata = SatelliteTileMetadata(
            tile_id="DMSP-FLOOD-TILE-01",
            sensor_type="SAR+Optical",
            source_program="ISRO Disaster Management Support Programme (DMSP)",
            captured_at_utc=datetime(2026, 11, 20, 6, 30, tzinfo=UTC),
            min_lat_deg=13.0790,
            max_lat_deg=13.0865,
            min_lon_deg=80.2670,
            max_lon_deg=80.2750,
            gsd_m=2.5,
        )
        return SatelliteSceneBundle(
            before_rgb=before,
            after_rgb=after,
            sar_change_map=sar_change,
            metadata=metadata,
        )


def _draw_synthetic_uav_frame(
    frame_idx: int, width: int = 640, height: int = 480
) -> NDArray[np.uint8]:
    """Render synthetic nadir UAV frame with flooded water, buildings, vehicles, people."""
    frame = np.full((height, width, 3), (65, 108, 72), dtype=np.uint8)
    # Road strip
    cv2.rectangle(frame, (0, 210), (width, 265), (95, 95, 100), -1)

    # Flooded area (distinct blue-cyan hue for classical OpenCV detector)
    shift = frame_idx * 12
    cv2.ellipse(frame, (440 - shift // 2, 310), (145, 95), 0, 0, 360, (195, 130, 35), -1)

    # Buildings (bright gray/concrete rooftops)
    cv2.rectangle(frame, (70, 55), (165, 145), (205, 205, 210), -1)
    cv2.rectangle(frame, (250, 60), (345, 155), (195, 200, 205), -1)
    cv2.rectangle(frame, (85, 315), (185, 405), (200, 200, 205), -1)

    # Stranded vehicles (vivid yellow-amber)
    cv2.rectangle(frame, (215 + shift, 220), (260 + shift, 248), (30, 210, 235), -1)
    cv2.rectangle(frame, (430 - shift // 2, 224), (475 - shift // 2, 252), (25, 200, 230), -1)

    # People on rooftops / high ground (high-visibility orange-red vests)
    cv2.circle(frame, (115, 100), 10, (35, 65, 235), -1)
    cv2.circle(frame, (295, 108), 10, (35, 65, 235), -1)
    cv2.circle(frame, (375, 295), 10, (35, 65, 235), -1)
    return frame


def build_synthetic_scene(seed: int = 2026, num_frames: int = 6) -> SyntheticScene:
    """Create a complete seeded synthetic flood scenario for offline end-to-end runs."""
    satellite = SyntheticSatelliteSource(seed=seed).load_scene()
    intrinsics = CameraIntrinsics(
        fx_px=620.0,
        fy_px=620.0,
        cx_px=320.0,
        cy_px=240.0,
        width_px=640,
        height_px=480,
    )
    base_time = datetime(2026, 11, 20, 7, 0, tzinfo=UTC)
    uav_frames: list[UavFramePacket] = []
    for idx in range(num_frames):
        pose = UavPose(
            lat_deg=13.0825 + idx * 0.00025,
            lon_deg=80.2705 + idx * 0.00020,
            altitude_agl_m=110.0,
            yaw_deg=10.0,
            pitch_deg=0.0,
            roll_deg=0.0,
            gimbal_pitch_deg=-90.0,
            gnss_sigma_m=2.0,
            attitude_sigma_deg=0.5,
            altitude_sigma_m=1.0,
            timestamp_utc=base_time + timedelta(seconds=idx * 2),
        )
        uav_frames.append(
            UavFramePacket(
                frame_index=idx,
                frame_bgr=_draw_synthetic_uav_frame(idx),
                pose=pose,
                intrinsics=intrinsics,
            )
        )

    facilities = [
        Facility(
            facility_id="FAC-HOSP-1",
            name="Central District Relief Hospital",
            facility_type="hospital",
            lat_deg=13.0848,
            lon_deg=80.2685,
            operational=True,
        ),
        Facility(
            facility_id="FAC-SHELTER-1",
            name="Highland School Emergency Shelter",
            facility_type="shelter",
            lat_deg=13.0812,
            lon_deg=80.2738,
            operational=True,
        ),
    ]

    road_edges = [
        RoadEdge(
            edge_id="E1",
            from_node="STAGING_WEST",
            to_node="JUNCTION_NORTH",
            from_lat_deg=13.0845,
            from_lon_deg=80.2678,
            to_lat_deg=13.0842,
            to_lon_deg=80.2705,
            length_m=310.0,
            flooded=False,
        ),
        RoadEdge(
            edge_id="E2",
            from_node="JUNCTION_NORTH",
            to_node="ZONE_A_NORTH",
            from_lat_deg=13.0842,
            from_lon_deg=80.2705,
            to_lat_deg=13.0835,
            to_lon_deg=80.2725,
            length_m=240.0,
            flooded=False,
        ),
        RoadEdge(
            edge_id="E3",
            from_node="STAGING_WEST",
            to_node="JUNCTION_SOUTH",
            from_lat_deg=13.0845,
            from_lon_deg=80.2678,
            to_lat_deg=13.0815,
            to_lon_deg=80.2690,
            length_m=360.0,
            flooded=False,
        ),
        RoadEdge(
            edge_id="E4",
            from_node="JUNCTION_SOUTH",
            to_node="ZONE_B_FLOOD",
            from_lat_deg=13.0815,
            from_lon_deg=80.2690,
            to_lat_deg=13.0820,
            to_lon_deg=80.2718,
            length_m=310.0,
            flooded=True,
            flood_depth_m=1.4,
        ),
        RoadEdge(
            edge_id="E5",
            from_node="ZONE_A_NORTH",
            to_node="ZONE_C_EAST",
            from_lat_deg=13.0835,
            from_lon_deg=80.2725,
            to_lat_deg=13.0818,
            to_lon_deg=80.2738,
            length_m=250.0,
            flooded=False,
        ),
        RoadEdge(
            edge_id="E6",
            from_node="ZONE_C_EAST",
            to_node="ZONE_B_FLOOD",
            from_lat_deg=13.0818,
            from_lon_deg=80.2738,
            to_lat_deg=13.0820,
            to_lon_deg=80.2718,
            length_m=220.0,
            flooded=False,
        ),
        RoadEdge(
            edge_id="E7",
            from_node="JUNCTION_SOUTH",
            to_node="ZONE_C_EAST",
            from_lat_deg=13.0815,
            from_lon_deg=80.2690,
            to_lat_deg=13.0818,
            to_lon_deg=80.2738,
            length_m=520.0,
            flooded=True,
            flood_depth_m=0.9,
        ),
    ]

    resources = [
        ResponseResource(
            resource_id="RES-BOAT-1",
            resource_type="rescue_boat_team",
            name="Swift-Water Boat Unit Alpha",
            capacity=12,
            staging_node="STAGING_WEST",
            lat_deg=13.0845,
            lon_deg=80.2678,
        ),
        ResponseResource(
            resource_id="RES-AMB-1",
            resource_type="ambulance_unit",
            name="Mobile Trauma Ambulance 02",
            capacity=4,
            staging_node="STAGING_WEST",
            lat_deg=13.0845,
            lon_deg=80.2678,
        ),
        ResponseResource(
            resource_id="RES-MED-1",
            resource_type="medical_relief_team",
            name="Rapid Medical & Supply Convoy",
            capacity=30,
            staging_node="JUNCTION_NORTH",
            lat_deg=13.0842,
            lon_deg=80.2705,
        ),
    ]

    zone_populations = {
        "ZONE_A_NORTH": 420,
        "ZONE_B_FLOOD": 950,
        "ZONE_C_EAST": 310,
    }

    return SyntheticScene(
        satellite=satellite,
        uav_frames=uav_frames,
        facilities=facilities,
        road_edges=road_edges,
        resources=resources,
        zone_populations=zone_populations,
    )
