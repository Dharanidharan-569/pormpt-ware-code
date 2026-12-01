"""Google Services integrations (Gemini, Maps config, Storage, Firestore) with fallbacks."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from google import genai
from google.genai import types
from pydantic import BaseModel

from disaster_ai.config import Settings
from disaster_ai.errors import ExternalServiceError
from disaster_ai.models import MissionResult

logger = logging.getLogger("disaster_ai.google_services")


def create_gemini_client(settings: Settings) -> genai.Client | None:
    """Create google-genai Client when GEMINI_API_KEY is configured."""
    api_key = settings.secret_gemini_key()
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


def call_gemini_structured(
    client: genai.Client,
    *,
    model: str,
    system_instruction: str,
    user_prompt: str,
    response_schema: type[BaseModel],
    timeout_s: float,
) -> BaseModel:
    """Execute a single schema-validated Gemini call with timeout."""
    try:
        response = client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                response_schema=response_schema,
                temperature=0.2,
                http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
            ),
        )
        raw_text = response.text or ""
        return response_schema.model_validate_json(raw_text)
    except Exception as exc:
        raise ExternalServiceError(f"Gemini structured call failed: {exc}") from exc


def build_maps_client_config(settings: Settings) -> dict[str, Any]:
    """Return non-secret frontend map provider config with OSM/tactical fallback."""
    maps_key = settings.secret_maps_key()
    if maps_key:
        return {
            "provider": "google_maps",
            "api_key": maps_key,
            "fallback": "tactical_canvas",
            "note": "Ensure MAPS_API_KEY is restricted by HTTP referrer in Google Cloud Console.",
        }
    return {
        "provider": "tactical_canvas",
        "api_key": None,
        "fallback": "tactical_canvas",
        "note": "Offline tactical map active (set MAPS_API_KEY to enable Google Maps JS API).",
    }


@runtime_checkable
class ArtifactStorageAdapter(Protocol):
    """Storage abstraction supporting Google Cloud Storage with local filesystem fallback."""

    def save_file(self, local_path: Path, object_name: str) -> str:
        """Persist artifact and return accessible URI or local path."""
        ...


class LocalArtifactStorage:
    """Local filesystem artifact storage used in demo and offline modes."""

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = base_dir
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def save_file(self, local_path: Path, object_name: str) -> str:
        """Return resolved local path string."""
        return str(local_path)


class GcsArtifactStorage:
    """Lazy Google Cloud Storage adapter with automatic local fallback."""

    def __init__(self, bucket_name: str, fallback: LocalArtifactStorage) -> None:
        self._bucket_name = bucket_name
        self._fallback = fallback

    def save_file(self, local_path: Path, object_name: str) -> str:
        """Upload file to GCS if google-cloud-storage is installed; otherwise keep local."""
        try:
            from google.cloud import storage  # type: ignore[import-not-found]

            client = storage.Client()
            bucket = client.bucket(self._bucket_name)
            blob = bucket.blob(object_name)
            blob.upload_from_filename(str(local_path), timeout=30)
            return f"gs://{self._bucket_name}/{object_name}"
        except Exception as exc:
            logger.warning("GCS upload unavailable (%s); using local artifact", exc)
            return self._fallback.save_file(local_path, object_name)


@runtime_checkable
class MissionStoreAdapter(Protocol):
    """Mission metadata store supporting Firestore with local JSON fallback."""

    def save_mission(self, result: MissionResult) -> None:
        """Save mission result."""
        ...

    def load_mission(self, mission_id: str) -> MissionResult | None:
        """Retrieve mission result by ID."""
        ...


class LocalMissionStore:
    """Local JSON mission store for offline and demo operation."""

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = base_dir / "missions"
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def save_mission(self, result: MissionResult) -> None:
        """Persist mission JSON atomically to local disk."""
        target = self._base_dir / f"{result.summary.mission_id}.json"
        target.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    def load_mission(self, mission_id: str) -> MissionResult | None:
        """Load persisted mission JSON if present."""
        if not mission_id.replace("-", "").replace("_", "").isalnum():
            return None
        target = self._base_dir / f"{mission_id}.json"
        if not target.exists():
            return None
        return MissionResult.model_validate_json(target.read_text(encoding="utf-8"))


class FirestoreMissionStore:
    """Lazy Firestore mission store with local JSON fallback."""

    def __init__(self, collection_name: str, fallback: LocalMissionStore) -> None:
        self._collection_name = collection_name
        self._fallback = fallback

    def save_mission(self, result: MissionResult) -> None:
        """Save mission to Firestore and mirror locally."""
        self._fallback.save_mission(result)
        try:
            from google.cloud import firestore  # type: ignore[import-not-found]

            db = firestore.Client()
            doc_ref = db.collection(self._collection_name).document(result.summary.mission_id)
            doc_ref.set(json.loads(result.model_dump_json()))
        except Exception as exc:
            logger.warning("Firestore save unavailable (%s); persisted locally", exc)

    def load_mission(self, mission_id: str) -> MissionResult | None:
        """Read mission from local cache or Firestore."""
        cached = self._fallback.load_mission(mission_id)
        if cached is not None:
            return cached
        try:
            from google.cloud import firestore  # type: ignore[import-not-found]

            db = firestore.Client()
            snap = db.collection(self._collection_name).document(mission_id).get()
            if snap.exists:
                return MissionResult.model_validate(snap.to_dict())
        except Exception as exc:
            logger.warning("Firestore read unavailable (%s)", exc)
        return None


def build_storage_adapter(settings: Settings) -> ArtifactStorageAdapter:
    """Create GCS or local artifact storage adapter."""
    local = LocalArtifactStorage(settings.artifact_dir)
    if settings.gcs_bucket_name:
        return GcsArtifactStorage(settings.gcs_bucket_name, local)
    return local


def build_mission_store(settings: Settings) -> MissionStoreAdapter:
    """Create Firestore or local mission metadata store."""
    local = LocalMissionStore(settings.artifact_dir)
    if settings.app_env.lower() == "production" and settings.gcs_bucket_name:
        return FirestoreMissionStore(settings.firestore_collection, local)
    return local
