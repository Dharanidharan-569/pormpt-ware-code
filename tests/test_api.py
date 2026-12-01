"""API integration and security tests for Disaster AI FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from disaster_ai.api import create_app
from disaster_ai.config import Settings


def _encode_valid_png_bytes() -> bytes:
    img = np.full((120, 160, 3), (195, 130, 35), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return bytes(buf)


def test_health_config_and_security_headers(api_client: TestClient) -> None:
    """Health, config, and static index respond with strict security headers."""
    resp = api_client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert "Content-Security-Policy" in resp.headers
    assert "'unsafe-inline'" not in resp.headers["Content-Security-Policy"]
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"
    assert resp.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"

    cfg_resp = api_client.get("/api/v1/config")
    assert cfg_resp.status_code == 200
    assert cfg_resp.json()["maps"]["provider"] == "tactical_canvas"

    idx_resp = api_client.get("/")
    assert idx_resp.status_code == 200
    assert "Flood Disaster Assessment" in idx_resp.text


def test_demo_mission_and_exports_happy_path(api_client: TestClient) -> None:
    """Running demo mission produces retrievable mission JSON and all 4 export formats."""
    resp = api_client.post("/api/v1/missions/demo", json={"seed": 2026})
    assert resp.status_code == 200
    data = resp.json()
    mid = data["summary"]["mission_id"]

    get_resp = api_client.get(f"/api/v1/missions/{mid}")
    assert get_resp.status_code == 200
    assert get_resp.json()["summary"]["mission_id"] == mid

    for fmt in ("geojson", "csv", "vtt", "video"):
        exp_resp = api_client.get(f"/api/v1/missions/{mid}/export/{fmt}")
        assert exp_resp.status_code == 200
        assert len(exp_resp.content) > 10


def test_upload_analyze_happy_path(api_client: TestClient) -> None:
    """Valid PNG upload with valid GNSS coordinates runs full analysis."""
    png_bytes = _encode_valid_png_bytes()
    resp = api_client.post(
        "/api/v1/missions/analyze",
        files={"file": ("uav_frame.png", png_bytes, "image/png")},
        data={"lat_deg": "13.0827", "lon_deg": "80.2707", "altitude_agl_m": "110"},
    )
    assert resp.status_code == 200
    assert resp.json()["summary"]["mode"] == "upload"


def test_upload_rejects_oversized_wrong_mime_spoofed_and_traversal(tmp_path: Path) -> None:
    """Security controls reject oversized, wrong-MIME, spoofed-magic, traversal, bad coords."""
    cfg = Settings(
        DEMO_MODE=True,
        ARTIFACT_DIR=tmp_path / "artifacts",
        WEB_DIR=Path("web"),
        max_upload_bytes=2048,
    )
    client = TestClient(create_app(cfg))

    # Oversized file
    big_bytes = b"\x89PNG\r\n\x1a\n" + (b"0" * 3000)
    r_big = client.post(
        "/api/v1/missions/analyze",
        files={"file": ("big.png", big_bytes, "image/png")},
    )
    assert r_big.status_code == 400

    # Wrong MIME
    valid_png = _encode_valid_png_bytes()
    r_mime = client.post(
        "/api/v1/missions/analyze",
        files={"file": ("frame.png", valid_png, "text/plain")},
    )
    assert r_mime.status_code == 400

    # Spoofed extension (.png with plain text payload)
    r_spoof = client.post(
        "/api/v1/missions/analyze",
        files={"file": ("evil.png", b"not really a png file", "image/png")},
    )
    assert r_spoof.status_code == 400

    # Path traversal in filename and export endpoint
    r_trav = client.post(
        "/api/v1/missions/analyze",
        files={"file": ("../../etc/passwd.png", valid_png, "image/png")},
    )
    assert r_trav.status_code == 400
    r_exp_trav = client.get("/api/v1/missions/..secret/export/csv")
    assert r_exp_trav.status_code == 400

    # Invalid coordinates
    r_bad_coord = client.post(
        "/api/v1/missions/analyze",
        files={"file": ("frame.png", valid_png, "image/png")},
        data={"lat_deg": "120.0", "lon_deg": "80.2", "altitude_agl_m": "110"},
    )
    assert r_bad_coord.status_code == 400


def test_rate_limit_enforced(tmp_path: Path) -> None:
    """Exceeding RATE_LIMIT_REQUESTS_PER_MIN returns HTTP 429."""
    cfg = Settings(
        DEMO_MODE=True,
        ARTIFACT_DIR=tmp_path / "artifacts",
        WEB_DIR=Path("web"),
        RATE_LIMIT_REQUESTS_PER_MIN=2,
    )
    client = TestClient(create_app(cfg))
    assert client.get("/api/v1/config").status_code == 200
    assert client.get("/api/v1/config").status_code == 200
    assert client.get("/api/v1/config").status_code == 429
