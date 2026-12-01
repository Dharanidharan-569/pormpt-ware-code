"""Input validation, secure upload handling, and ISRO DMSP SatelliteSource interface."""

from __future__ import annotations

import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np
from numpy.typing import NDArray

from disaster_ai.config import Settings
from disaster_ai.errors import IngestError
from disaster_ai.models import SatelliteTileMetadata

ALLOWED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg"})
ALLOWED_VIDEO_EXTENSIONS = frozenset({".mp4", ".avi"})
ALLOWED_EXTENSIONS = ALLOWED_IMAGE_EXTENSIONS | ALLOWED_VIDEO_EXTENSIONS

ALLOWED_MIME_TYPES = frozenset(
    {
        "image/png",
        "image/jpeg",
        "video/mp4",
        "video/x-msvideo",
        "application/octet-stream",
    }
)


@dataclass(frozen=True, slots=True)
class SatelliteSceneBundle:
    """Multi-temporal before/after satellite and optional SAR/hyperspectral arrays."""

    before_rgb: NDArray[np.uint8]
    after_rgb: NDArray[np.uint8]
    sar_change_map: NDArray[np.float32] | None
    metadata: SatelliteTileMetadata


@runtime_checkable
class SatelliteSource(Protocol):
    """Plugin interface for satellite imagery providers.

    Designed for integration with ISRO's Disaster Management Support Programme (DMSP),
    allowing EOS/RISAT SAR backscatter and Cartosat/Resourcesat optical or hyperspectral
    products to plug directly into the multi-temporal damage assessment pipeline.
    """

    def load_scene(self) -> SatelliteSceneBundle:
        """Load before/after optical tiles and optional SAR change map."""
        ...


def _matches_magic_bytes(header: bytes, extension: str) -> bool:
    """Verify file signature matches declared extension."""
    if extension == ".png":
        return header.startswith(b"\x89PNG\r\n\x1a\n")
    if extension in {".jpg", ".jpeg"}:
        return header.startswith(b"\xff\xd8\xff")
    if extension == ".mp4":
        return len(header) >= 8 and header[4:8] == b"ftyp"
    if extension == ".avi":
        return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"AVI "
    return False


def validate_safe_path(base_dir: Path, candidate: Path) -> Path:
    """Resolve path and verify strict containment within base_dir."""
    resolved_base = base_dir.resolve()
    resolved_target = (resolved_base / candidate).resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise IngestError("Path traversal attempt rejected") from exc
    return resolved_target


def validate_upload_bytes(
    filename: str | None,
    content_type: str | None,
    payload: bytes,
    settings: Settings,
) -> str:
    """Validate uploaded file size, extension, MIME type, and magic bytes."""
    if not filename:
        raise IngestError("Filename is required")
    if "/" in filename or "\\" in filename or ".." in filename:
        raise IngestError("Invalid filename characters")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise IngestError(f"Unsupported file extension: {ext}")

    if not payload:
        raise IngestError("Uploaded file is empty")
    if len(payload) > settings.max_upload_bytes:
        raise IngestError("Uploaded file exceeds size limit")

    if content_type and content_type.lower() not in ALLOWED_MIME_TYPES:
        raise IngestError(f"Unsupported MIME type: {content_type}")

    if not _matches_magic_bytes(payload[:16], ext):
        raise IngestError("File magic bytes do not match declared file type")

    return ext


def save_validated_upload(
    filename: str | None,
    content_type: str | None,
    payload: bytes,
    upload_dir: Path,
    settings: Settings,
) -> Path:
    """Validate and write uploaded payload under a UUID filename inside upload_dir."""
    ext = validate_upload_bytes(filename, content_type, payload, settings)
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex}{ext}"
    target_path = validate_safe_path(upload_dir, Path(safe_name))
    target_path.write_bytes(payload)
    _validate_decoded_media(target_path, ext, settings)
    return target_path


def _validate_decoded_media(file_path: Path, ext: str, settings: Settings) -> None:
    """Ensure uploaded image or video decodes cleanly within resolution/frame limits."""
    if ext in ALLOWED_IMAGE_EXTENSIONS:
        img = cv2.imread(str(file_path))
        if img is None:
            raise IngestError("Image file could not be decoded")
        height, width = img.shape[:2]
        if width > settings.max_image_width_px or height > settings.max_image_height_px:
            raise IngestError("Image dimensions exceed configured limits")
        return

    cap = cv2.VideoCapture(str(file_path))
    try:
        if not cap.isOpened():
            raise IngestError("Video file could not be opened")
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if frame_count > settings.max_video_frames:
            raise IngestError("Video frame count exceeds configured limit")
        if width > settings.max_image_width_px or height > settings.max_image_height_px:
            raise IngestError("Video dimensions exceed configured limits")
    finally:
        cap.release()


def cleanup_temp_dir(path: Path) -> None:
    """Best-effort cleanup of temporary upload directory."""
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
