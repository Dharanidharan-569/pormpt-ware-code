"""Application configuration via pydantic-settings with explicit physical units."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    demo_mode: bool = Field(default=True, alias="DEMO_MODE")
    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    gemini_api_key: SecretStr | None = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")
    gemini_timeout_s: float = Field(default=15.0, ge=1.0, le=120.0)
    gemini_max_retries: int = Field(default=2, ge=0, le=5)

    maps_api_key: SecretStr | None = Field(default=None, alias="MAPS_API_KEY")

    onnx_model_path: str | None = Field(default=None, alias="ONNX_MODEL_PATH")
    gcs_bucket_name: str | None = Field(default=None, alias="GCS_BUCKET_NAME")
    firestore_collection: str = Field(default="disaster_missions", alias="FIRESTORE_COLLECTION")

    artifact_dir: Path = Field(default=Path("artifacts"), alias="ARTIFACT_DIR")
    web_dir: Path = Field(default=Path("web"), alias="WEB_DIR")

    # Security and upload limits
    cors_allowed_origins: list[str] = Field(
        default=["http://localhost:8000", "http://127.0.0.1:8000"],
        alias="CORS_ALLOWED_ORIGINS",
    )
    rate_limit_requests_per_min: int = Field(
        default=60, ge=1, le=5000, alias="RATE_LIMIT_REQUESTS_PER_MIN"
    )
    max_upload_bytes: int = Field(default=25 * 1024 * 1024, ge=1024, le=200 * 1024 * 1024)
    max_video_frames: int = Field(default=240, ge=1, le=5000)
    max_image_width_px: int = Field(default=4096, ge=64, le=8192)
    max_image_height_px: int = Field(default=4096, ge=64, le=8192)

    # Edge-friendly inference settings
    frame_stride: int = Field(default=1, ge=1, le=30)
    input_width_px: int = Field(default=640, ge=128, le=1920)
    input_height_px: int = Field(default=480, ge=128, le=1080)
    min_detection_confidence: float = Field(default=0.45, ge=0.05, le=0.99)
    min_contour_area_px: int = Field(default=180, ge=16, le=50000)

    # Georeferencing thresholds and defaults
    default_terrain_elevation_m: float = Field(default=0.0, ge=-500.0, le=9000.0)
    georef_target_mean_error_m: float = Field(default=10.0, gt=0.0, le=100.0)
    default_gnss_sigma_m: float = Field(default=2.0, ge=0.0, le=50.0)
    default_attitude_sigma_deg: float = Field(default=0.5, ge=0.0, le=15.0)
    default_altitude_sigma_m: float = Field(default=1.0, ge=0.0, le=50.0)

    # Multi-temporal damage assessment thresholds
    damage_minor_threshold: float = Field(default=0.18, ge=0.01, le=0.9)
    damage_major_threshold: float = Field(default=0.38, ge=0.05, le=0.95)
    damage_destroyed_threshold: float = Field(default=0.62, ge=0.1, le=0.99)

    # Priority scoring weights (sum to 1.0)
    priority_weight_damage: float = Field(default=0.35, ge=0.0, le=1.0)
    priority_weight_population: float = Field(default=0.30, ge=0.0, le=1.0)
    priority_weight_inaccessibility: float = Field(default=0.20, ge=0.0, le=1.0)
    priority_weight_facility: float = Field(default=0.15, ge=0.0, le=1.0)

    @field_validator("cors_allowed_origins")
    @classmethod
    def _reject_wildcard_cors(cls, origins: list[str]) -> list[str]:
        if any(origin.strip() == "*" for origin in origins):
            raise ValueError("Wildcard '*' is not permitted in CORS_ALLOWED_ORIGINS")
        return origins

    def secret_gemini_key(self) -> str | None:
        """Return raw Gemini API key only when configured and non-placeholder."""
        if self.gemini_api_key is None:
            return None
        value = self.gemini_api_key.get_secret_value().strip()
        if not value or value.startswith("your-"):
            return None
        return value

    def secret_maps_key(self) -> str | None:
        """Return browser Maps key only when configured and non-placeholder."""
        if self.maps_api_key is None:
            return None
        value = self.maps_api_key.get_secret_value().strip()
        if not value or value.startswith("your-"):
            return None
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
