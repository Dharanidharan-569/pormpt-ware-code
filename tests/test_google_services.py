"""Unit tests for Google Services adapters and local fallbacks."""

from __future__ import annotations

from pathlib import Path

from disaster_ai.config import Settings
from disaster_ai.google_services import (
    FirestoreMissionStore,
    GcsArtifactStorage,
    LocalArtifactStorage,
    LocalMissionStore,
    build_maps_client_config,
)


def test_maps_client_config_with_and_without_key(test_settings: Settings) -> None:
    """Maps config returns tactical fallback offline and google_maps when key is provided."""
    offline = build_maps_client_config(test_settings)
    assert offline["provider"] == "tactical_canvas"
    assert offline["api_key"] is None

    with_key = test_settings.model_copy(update={"maps_api_key": "AIzaFakeBrowserRestrictedKey123"})
    online = build_maps_client_config(with_key)
    assert online["provider"] == "google_maps"
    assert online["api_key"] == "AIzaFakeBrowserRestrictedKey123"


def test_storage_and_firestore_fallback_to_local(tmp_path: Path) -> None:
    """GCS and Firestore adapters fall back gracefully to local persistence when unavailable."""
    local_store = LocalArtifactStorage(tmp_path)
    sample = tmp_path / "sample.txt"
    sample.write_text("ok", encoding="utf-8")
    gcs = GcsArtifactStorage("nonexistent-bucket", local_store)
    assert gcs.save_file(sample, "sample.txt") == str(sample)

    local_db = LocalMissionStore(tmp_path)
    fs = FirestoreMissionStore("missions", local_db)
    assert fs.load_mission("missing-id") is None
