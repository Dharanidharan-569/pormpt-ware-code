"""Shared pytest fixtures for offline deterministic Disaster AI tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from disaster_ai.api import create_app
from disaster_ai.config import Settings


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Provide isolated Settings pointing artifact_dir to tmp_path."""
    return Settings(
        DEMO_MODE=True,
        ARTIFACT_DIR=tmp_path / "artifacts",
        WEB_DIR=Path("web"),
        RATE_LIMIT_REQUESTS_PER_MIN=60,
        GEMINI_API_KEY=None,
        MAPS_API_KEY=None,
    )


@pytest.fixture
def api_client(test_settings: Settings) -> TestClient:
    """Create FastAPI TestClient using isolated test settings."""
    app = create_app(test_settings)
    return TestClient(app)
