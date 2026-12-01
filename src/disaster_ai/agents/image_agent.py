"""Image Interpretation Agent: detection + vectorized UAV georeferencing."""

from __future__ import annotations

from collections import Counter
from typing import Any

from disaster_ai.agents.base import BaseAgent
from disaster_ai.agents.llm import AgentAdviceSchema, LlmAdvisor
from disaster_ai.config import Settings
from disaster_ai.demo_data import UavFramePacket
from disaster_ai.detection import Detector
from disaster_ai.georef import georeference_pixels
from disaster_ai.models import AgentMessage, Detection, ObjectClass


class ImageInterpretationAgent(BaseAgent):
    """Runs CPU/edge detection across UAV frames and georeferences all targets."""

    def __init__(self, detector: Detector, advisor: LlmAdvisor, settings: Settings) -> None:
        super().__init__("ImageInterpretationAgent")
        self._detector = detector
        self._advisor = advisor
        self._settings = settings

    def run(self, context: dict[str, Any]) -> AgentMessage:
        """Detect people, vehicles, buildings, flooded areas and project to WGS84."""
        frames: list[UavFramePacket] = context["uav_frames"]
        detections: list[Detection] = []
        annotated_frames: list[tuple[int, Any, list[Detection]]] = []

        for packet in frames:
            if packet.frame_index % self._settings.frame_stride != 0:
                continue
            raw_list = self._detector.detect(packet.frame_bgr)
            if not raw_list:
                annotated_frames.append((packet.frame_index, packet.frame_bgr, []))
                continue
            centers = [raw.bbox_px.center_px for raw in raw_list]
            georef_res = georeference_pixels(
                centers,
                packet.pose,
                packet.intrinsics,
                terrain_elevation_m=self._settings.default_terrain_elevation_m,
            )
            frame_dets: list[Detection] = []
            for idx, raw in enumerate(raw_list):
                det = Detection(
                    detection_id=f"F{packet.frame_index:03d}-D{idx:03d}",
                    object_class=raw.object_class,
                    confidence=raw.confidence,
                    bbox_px=raw.bbox_px,
                    lat_deg=round(float(georef_res.lat_deg[idx]), 7),
                    lon_deg=round(float(georef_res.lon_deg[idx]), 7),
                    uncertainty_m=round(float(georef_res.uncertainty_m[idx]), 3),
                    frame_index=packet.frame_index,
                    timestamp_utc=packet.pose.timestamp_utc,
                )
                frame_dets.append(det)
                detections.append(det)
            annotated_frames.append((packet.frame_index, packet.frame_bgr, frame_dets))

        counts = Counter(d.object_class.value for d in detections)
        advice = self._advisor.advise(
            task_name="image_interpretation",
            data_payload={"frames_processed": len(annotated_frames), "counts": dict(counts)},
            schema=AgentAdviceSchema,
            fallback_fn=lambda: AgentAdviceSchema(
                summary=(
                    f"Processed {len(annotated_frames)} UAV frames: "
                    f"{counts.get(ObjectClass.PERSON.value, 0)} people, "
                    f"{counts.get(ObjectClass.VEHICLE.value, 0)} vehicles, "
                    f"{counts.get(ObjectClass.BUILDING.value, 0)} buildings, "
                    f"{counts.get(ObjectClass.FLOODED_AREA.value, 0)} flooded zones."
                ),
                key_risks=["Stranded persons detected near flooded road corridors"],
                confidence=0.88,
            ),
        )
        return AgentMessage(
            sender=self.name,
            payload={
                "detections": detections,
                "annotated_frames": annotated_frames,
                "counts": dict(counts),
            },
            confidence=advice.confidence,
            evidence=[
                f"frame_count={len(annotated_frames)}",
                f"total_detections={len(detections)}",
            ],
            explanation=advice.summary,
        )
