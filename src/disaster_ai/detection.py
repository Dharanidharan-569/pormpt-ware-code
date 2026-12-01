"""Edge-friendly object and flood detection pipeline with OpenCV fallback and lazy ONNX."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

import cv2
import numpy as np
from numpy.typing import NDArray

from disaster_ai.config import Settings
from disaster_ai.errors import DetectionError
from disaster_ai.models import BoundingBoxPx, ObjectClass

logger = logging.getLogger("disaster_ai.detection")


@dataclass(frozen=True, slots=True)
class RawDetection:
    """Pixel-space detection prior to georeferencing."""

    object_class: ObjectClass
    confidence: float
    bbox_px: BoundingBoxPx


@runtime_checkable
class Detector(Protocol):
    """Protocol for CPU/edge object and flood detectors."""

    def detect(self, frame_bgr: NDArray[np.uint8]) -> list[RawDetection]:
        """Run detection on a single BGR frame."""
        ...


def stream_video_frames(
    video_path: Path,
    *,
    frame_stride: int = 1,
    max_frames: int = 240,
    target_size_px: tuple[int, int] | None = None,
) -> Iterator[tuple[int, NDArray[np.uint8]]]:
    """Yield (frame_index, frame_bgr) lazily with bounded memory usage."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise DetectionError(f"Cannot open video source: {video_path}")
    try:
        idx = 0
        yielded = 0
        while yielded < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % frame_stride == 0:
                if target_size_px is not None:
                    frame = cv2.resize(frame, target_size_px, interpolation=cv2.INTER_AREA)
                yield idx, np.asarray(frame, dtype=np.uint8)
                yielded += 1
            idx += 1
    finally:
        cap.release()


def _extract_contours(
    mask: NDArray[np.uint8],
    object_class: ObjectClass,
    min_area_px: int,
    base_confidence: float,
) -> list[RawDetection]:
    """Extract bounding boxes from binary masks with morphological cleanup."""
    kernel = np.ones((3, 3), dtype=np.uint8)
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    results: list[RawDetection] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area_px:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        conf = min(0.98, base_confidence + min(0.15, area / 40000.0))
        results.append(
            RawDetection(
                object_class=object_class,
                confidence=round(conf, 3),
                bbox_px=BoundingBoxPx(
                    x_min_px=float(x),
                    y_min_px=float(y),
                    x_max_px=float(x + w),
                    y_max_px=float(y + h),
                ),
            )
        )
    return results


class OpenCVFallbackDetector:
    """Classical CPU-friendly HSV/colour and contour detector for offline/edge execution."""

    def __init__(
        self,
        *,
        min_confidence: float = 0.45,
        min_contour_area_px: int = 180,
    ) -> None:
        self._min_confidence = min_confidence
        self._min_area_px = min_contour_area_px

    def detect(self, frame_bgr: NDArray[np.uint8]) -> list[RawDetection]:
        """Detect people, vehicles, buildings, and flooded areas via HSV segmentation."""
        if frame_bgr.size == 0 or frame_bgr.ndim != 3:
            raise DetectionError("Input frame must be a non-empty 3-channel BGR image")

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        detections: list[RawDetection] = []

        # Flooded areas: blue-cyan muddy water signature
        flood_mask = cv2.inRange(hsv, np.array([90, 70, 50]), np.array([128, 255, 235]))
        detections.extend(
            _extract_contours(
                flood_mask, ObjectClass.FLOODED_AREA, max(self._min_area_px * 3, 600), 0.80
            )
        )

        # Buildings: bright low-saturation concrete/rooftop regions
        building_mask = cv2.inRange(hsv, np.array([0, 0, 175]), np.array([180, 45, 245]))
        detections.extend(
            _extract_contours(
                building_mask, ObjectClass.BUILDING, max(self._min_area_px * 2, 500), 0.78
            )
        )

        # Vehicles: yellow-amber high-saturation bodies
        vehicle_mask = cv2.inRange(hsv, np.array([18, 120, 120]), np.array([38, 255, 255]))
        detections.extend(
            _extract_contours(vehicle_mask, ObjectClass.VEHICLE, self._min_area_px, 0.82)
        )

        # People: high-visibility orange/red signatures (smaller area threshold)
        person_low = cv2.inRange(hsv, np.array([0, 140, 120]), np.array([12, 255, 255]))
        person_high = cv2.inRange(hsv, np.array([168, 140, 120]), np.array([180, 255, 255]))
        person_mask = cv2.bitwise_or(person_low, person_high)
        detections.extend(
            _extract_contours(
                person_mask, ObjectClass.PERSON, max(90, self._min_area_px // 2), 0.84
            )
        )

        return [d for d in detections if d.confidence >= self._min_confidence]


@lru_cache(maxsize=2)
def _load_onnx_session(model_path: str) -> Any:
    """Lazily import onnxruntime and cache InferenceSession on CPU."""
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError as exc:
        raise DetectionError("onnxruntime is required when ONNX_MODEL_PATH is configured") from exc
    return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])


class OnnxDetector:
    """Edge ONNX Runtime detector using cached CPU session with lazy import."""

    _CLASS_MAP: ClassVar[dict[int, ObjectClass]] = {
        0: ObjectClass.PERSON,
        1: ObjectClass.VEHICLE,
        2: ObjectClass.BUILDING,
        3: ObjectClass.FLOODED_AREA,
    }

    def __init__(
        self,
        model_path: str,
        *,
        input_size_px: tuple[int, int] = (640, 480),
        min_confidence: float = 0.45,
    ) -> None:
        self._model_path = str(Path(model_path))
        self._input_size_px = input_size_px
        self._min_confidence = min_confidence
        self._session = _load_onnx_session(self._model_path)
        self._input_name = self._session.get_inputs()[0].name

    def detect(self, frame_bgr: NDArray[np.uint8]) -> list[RawDetection]:
        """Run ONNX inference on resized RGB tensor and parse [N, 6] detections."""
        h_orig, w_orig = frame_bgr.shape[:2]
        w_in, h_in = self._input_size_px
        resized = cv2.resize(frame_bgr, (w_in, h_in), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]

        outputs = self._session.run(None, {self._input_name: tensor})
        rows = np.asarray(outputs[0], dtype=np.float32).reshape(-1, 6)
        sx, sy = w_orig / float(w_in), h_orig / float(h_in)

        parsed: list[RawDetection] = []
        for x1, y1, x2, y2, conf, cls_idx in rows:
            if float(conf) < self._min_confidence:
                continue
            obj_cls = self._CLASS_MAP.get(int(cls_idx))
            if obj_cls is None or x2 <= x1 or y2 <= y1:
                continue
            parsed.append(
                RawDetection(
                    object_class=obj_cls,
                    confidence=round(float(conf), 3),
                    bbox_px=BoundingBoxPx(
                        x_min_px=max(0.0, float(x1) * sx),
                        y_min_px=max(0.0, float(y1) * sy),
                        x_max_px=max(1.0, float(x2) * sx),
                        y_max_px=max(1.0, float(y2) * sy),
                    ),
                )
            )
        return parsed


def create_detector(settings: Settings) -> Detector:
    """Instantiate configured ONNX detector or classical OpenCV fallback."""
    if settings.onnx_model_path:
        model_file = Path(settings.onnx_model_path)
        if model_file.exists():
            logger.info("Using OnnxDetector from %s", model_file.name)
            return OnnxDetector(
                str(model_file),
                input_size_px=(settings.input_width_px, settings.input_height_px),
                min_confidence=settings.min_detection_confidence,
            )
        logger.warning("Configured ONNX_MODEL_PATH not found; falling back to OpenCV detector")
    return OpenCVFallbackDetector(
        min_confidence=settings.min_detection_confidence,
        min_contour_area_px=settings.min_contour_area_px,
    )
