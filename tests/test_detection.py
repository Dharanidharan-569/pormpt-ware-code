"""Unit tests for OpenCV fallback detector, video frame streaming, and ONNX factory."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from disaster_ai.config import Settings
from disaster_ai.demo_data import build_synthetic_scene
from disaster_ai.detection import (
    OpenCVFallbackDetector,
    create_detector,
    stream_video_frames,
)
from disaster_ai.errors import DetectionError
from disaster_ai.models import ObjectClass


def test_opencv_detector_finds_all_target_classes() -> None:
    """Classical OpenCV detector identifies person, vehicle, building, and flooded area."""
    scene = build_synthetic_scene(seed=2026, num_frames=1)
    detector = OpenCVFallbackDetector(min_confidence=0.45, min_contour_area_px=150)
    dets = detector.detect(scene.uav_frames[0].frame_bgr)
    classes = {d.object_class for d in dets}
    assert ObjectClass.PERSON in classes
    assert ObjectClass.VEHICLE in classes
    assert ObjectClass.BUILDING in classes
    assert ObjectClass.FLOODED_AREA in classes


def test_detector_rejects_empty_frame() -> None:
    """Empty frame input raises DetectionError."""
    detector = OpenCVFallbackDetector()
    with pytest.raises(DetectionError):
        detector.detect(np.empty((0, 0, 3), dtype=np.uint8))


def test_stream_video_frames_with_stride(tmp_path: Path) -> None:
    """Generator streams video frames respecting frame_stride and target_size_px."""
    video_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (320, 240))
    for i in range(6):
        writer.write(np.full((240, 320, 3), i * 30, dtype=np.uint8))
    writer.release()

    streamed = list(
        stream_video_frames(video_path, frame_stride=2, max_frames=5, target_size_px=(160, 120))
    )
    assert [idx for idx, _ in streamed] == [0, 2, 4]
    assert streamed[0][1].shape == (120, 160, 3)


def test_create_detector_falls_back_when_onnx_missing(test_settings: Settings) -> None:
    """Missing ONNX file falls back cleanly to OpenCVFallbackDetector."""
    cfg = test_settings.model_copy(update={"onnx_model_path": "nonexistent.onnx"})
    detector = create_detector(cfg)
    assert isinstance(detector, OpenCVFallbackDetector)
