"""FastAPI application with security headers, rate limiting, and mission endpoints."""

from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Annotated, Any

import cv2
from fastapi import Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

from disaster_ai.agents.orchestrator import MissionOrchestrator
from disaster_ai.config import Settings, get_settings
from disaster_ai.demo_data import UavFramePacket, build_synthetic_scene
from disaster_ai.detection import stream_video_frames
from disaster_ai.errors import DisasterAIError, IngestError, NotFoundError, RateLimitError
from disaster_ai.google_services import build_maps_client_config, build_mission_store
from disaster_ai.ingest import (
    ALLOWED_IMAGE_EXTENSIONS,
    cleanup_temp_dir,
    save_validated_upload,
    validate_safe_path,
)
from disaster_ai.logging_setup import configure_logging
from disaster_ai.models import CameraIntrinsics, MissionResult, StrictModel, UavPose

logger = logging.getLogger("disaster_ai.api")

_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self' https://maps.googleapis.com; "
    "style-src 'self'; "
    "img-src 'self' data: https://*.googleapis.com https://*.gstatic.com; "
    "media-src 'self'; "
    "connect-src 'self' https://maps.googleapis.com; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)


class DemoMissionRequest(StrictModel):
    """Request payload to execute a seeded synthetic disaster assessment."""

    seed: int = Field(default=2026, ge=0, le=1_000_000)


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    demo_mode: bool
    detector: str


class SlidingWindowRateLimiter:
    """In-memory per-client sliding-window rate limiter."""

    def __init__(self, max_requests_per_min: int) -> None:
        self._limit = max_requests_per_min
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client_key: str) -> None:
        """Raise RateLimitError if client exceeds requests per minute."""
        now = time.monotonic()
        window = self._hits[client_key]
        cutoff = now - 60.0
        while window and window[0] < cutoff:
            window.popleft()
        if len(window) >= self._limit:
            raise RateLimitError("Too many requests from client")
        window.append(now)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach strict HTTP security headers on every response."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = _CSP_HEADER
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _rate_limit_guard(request: Request) -> None:
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
    limiter.check(_client_ip(request))


def _load_uploaded_uav_packets(
    media_path: Path,
    pose: UavPose,
    settings: Settings,
) -> list[UavFramePacket]:
    """Read validated image or video upload into bounded UavFramePacket objects."""
    ext = media_path.suffix.lower()
    if ext in ALLOWED_IMAGE_EXTENSIONS:
        img = cv2.imread(str(media_path))
        if img is None:
            raise IngestError("Uploaded image could not be decoded")
        resized = cv2.resize(
            img, (settings.input_width_px, settings.input_height_px), interpolation=cv2.INTER_AREA
        )
        intrinsics = CameraIntrinsics(
            fx_px=620.0,
            fy_px=620.0,
            cx_px=settings.input_width_px / 2.0,
            cy_px=settings.input_height_px / 2.0,
            width_px=settings.input_width_px,
            height_px=settings.input_height_px,
        )
        return [UavFramePacket(frame_index=0, frame_bgr=resized, pose=pose, intrinsics=intrinsics)]

    intrinsics = CameraIntrinsics(
        fx_px=620.0,
        fy_px=620.0,
        cx_px=settings.input_width_px / 2.0,
        cy_px=settings.input_height_px / 2.0,
        width_px=settings.input_width_px,
        height_px=settings.input_height_px,
    )
    packets: list[UavFramePacket] = []
    for frame_idx, frame_bgr in stream_video_frames(
        media_path,
        frame_stride=settings.frame_stride,
        max_frames=settings.max_video_frames,
        target_size_px=(settings.input_width_px, settings.input_height_px),
    ):
        packets.append(
            UavFramePacket(
                frame_index=frame_idx,
                frame_bgr=frame_bgr,
                pose=pose,
                intrinsics=intrinsics,
            )
        )
    if not packets:
        raise IngestError("Uploaded video contained no readable frames")
    return packets


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construct and configure FastAPI application with injected Settings."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    app = FastAPI(
        title="Agentic AI Disaster Assessment & Emergency Response",
        version="0.1.0",
    )
    app.state.settings = cfg
    app.state.rate_limiter = SlidingWindowRateLimiter(cfg.rate_limit_requests_per_min)
    app.state.orchestrator = MissionOrchestrator(cfg)
    app.state.mission_store = build_mission_store(cfg)

    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(DisasterAIError)
    async def _domain_error_handler(_req: Request, exc: DisasterAIError) -> JSONResponse:
        logger.warning("Domain error (%s): %s", exc.status_code, exc.detail)
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.public_message})

    @app.exception_handler(Exception)
    async def _unhandled_error_handler(_req: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error: %s", exc)
        return JSONResponse(
            status_code=500, content={"detail": "An unexpected internal error occurred."}
        )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        detector_name = type(app.state.orchestrator._detector).__name__
        return HealthResponse(status="ok", demo_mode=cfg.demo_mode, detector=detector_name)

    @app.get("/api/v1/config")
    def public_config(_: None = Depends(_rate_limit_guard)) -> dict[str, Any]:
        return {
            "demo_mode": cfg.demo_mode,
            "georef_target_mean_error_m": cfg.georef_target_mean_error_m,
            "maps": build_maps_client_config(cfg),
        }

    @app.post("/api/v1/missions/demo", response_model=MissionResult)
    def run_demo_mission(
        body: DemoMissionRequest | None = None,
        _: None = Depends(_rate_limit_guard),
    ) -> MissionResult:
        req = body or DemoMissionRequest()
        orchestrator: MissionOrchestrator = app.state.orchestrator
        return orchestrator.run_demo_mission(seed=req.seed)

    @app.post("/api/v1/missions/analyze", response_model=MissionResult)
    async def analyze_uploaded_media(
        file: Annotated[UploadFile, File(...)],
        lat_deg: Annotated[float, Form()] = 13.0827,
        lon_deg: Annotated[float, Form()] = 80.2707,
        altitude_agl_m: Annotated[float, Form()] = 110.0,
        yaw_deg: Annotated[float, Form()] = 0.0,
        pitch_deg: Annotated[float, Form()] = 0.0,
        roll_deg: Annotated[float, Form()] = 0.0,
        _: None = Depends(_rate_limit_guard),
    ) -> MissionResult:
        try:
            pose = UavPose(
                lat_deg=lat_deg,
                lon_deg=lon_deg,
                altitude_agl_m=altitude_agl_m,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                roll_deg=roll_deg,
                gimbal_pitch_deg=-90.0,
            )
        except Exception as exc:
            raise IngestError("Invalid UAV pose coordinates or attitude parameters") from exc

        payload = await file.read()
        temp_dir = Path(cfg.artifact_dir) / "tmp_uploads" / uuid.uuid4().hex
        try:
            saved_path = save_validated_upload(
                file.filename, file.content_type, payload, temp_dir, cfg
            )
            packets = _load_uploaded_uav_packets(saved_path, pose, cfg)
            base_scene = build_synthetic_scene(seed=2026, num_frames=1)
            merged_scene = type(base_scene)(
                satellite=base_scene.satellite,
                uav_frames=packets,
                facilities=base_scene.facilities,
                road_edges=base_scene.road_edges,
                resources=base_scene.resources,
                zone_populations=base_scene.zone_populations,
            )
            return app.state.orchestrator.run_scene(merged_scene, mode="upload")
        finally:
            cleanup_temp_dir(temp_dir)

    @app.get("/api/v1/missions/{mission_id}", response_model=MissionResult)
    def get_mission(mission_id: str, _: None = Depends(_rate_limit_guard)) -> MissionResult:
        result = app.state.mission_store.load_mission(mission_id)
        if result is None:
            raise NotFoundError(f"Mission {mission_id} not found")
        return result

    @app.get("/api/v1/missions/{mission_id}/export/{fmt}")
    def download_export(
        mission_id: str,
        fmt: str,
        _: None = Depends(_rate_limit_guard),
    ) -> FileResponse:
        if not mission_id.replace("-", "").replace("_", "").isalnum():
            raise IngestError("Invalid mission identifier")
        format_map = {
            "geojson": ("detections.geojson", "application/geo+json"),
            "csv": ("detections.csv", "text/csv"),
            "vtt": ("captions.vtt", "text/vtt"),
            "video": ("annotated.mp4", "video/mp4"),
        }
        if fmt not in format_map:
            raise NotFoundError(f"Unknown export format: {fmt}")
        filename, media_type = format_map[fmt]
        mission_dir = validate_safe_path(Path(cfg.artifact_dir), Path(mission_id))
        target = validate_safe_path(mission_dir, Path(filename))
        if not target.exists():
            raise NotFoundError(f"Export file missing for mission {mission_id}")
        return FileResponse(path=target, media_type=media_type, filename=filename)

    web_root = Path(cfg.web_dir)
    if web_root.exists():
        app.mount("/static", StaticFiles(directory=str(web_root)), name="static")

        @app.get("/")
        def index_page() -> FileResponse:
            return FileResponse(web_root / "index.html", media_type="text/html")

    return app


app = create_app()
