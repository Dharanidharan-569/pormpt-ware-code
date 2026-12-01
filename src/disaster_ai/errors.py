"""Custom domain exceptions for Disaster AI."""

from __future__ import annotations


class DisasterAIError(Exception):
    """Base exception for all Disaster AI errors."""

    status_code: int = 500
    public_message: str = "An internal processing error occurred."

    def __init__(
        self,
        detail: str,
        *,
        public_message: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(detail)
        self.detail = detail
        if public_message is not None:
            self.public_message = public_message
        if status_code is not None:
            self.status_code = status_code


class ValidationError(DisasterAIError):
    """Raised when caller input fails schema or boundary validation."""

    status_code = 422
    public_message = "Input validation failed."


class IngestError(DisasterAIError):
    """Raised when uploaded media or satellite data fails security or format checks."""

    status_code = 400
    public_message = "Uploaded input could not be validated."


class GeorefError(DisasterAIError):
    """Raised when pixel ray projection cannot intersect the ground plane."""

    status_code = 422
    public_message = "Georeferencing projection failed."


class DetectionError(DisasterAIError):
    """Raised when object or flood detection fails."""

    status_code = 500
    public_message = "Detection pipeline failed."


class ExternalServiceError(DisasterAIError):
    """Raised when an external service call fails."""

    status_code = 502
    public_message = "External service unavailable."


class NotFoundError(DisasterAIError):
    """Raised when a requested mission or export does not exist."""

    status_code = 404
    public_message = "Requested resource was not found."


class RateLimitError(DisasterAIError):
    """Raised when a client exceeds the API rate limit."""

    status_code = 429
    public_message = "Rate limit exceeded. Please retry shortly."
