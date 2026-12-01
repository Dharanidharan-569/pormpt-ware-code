"""Structured logging setup with automatic secret redaction."""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime

_SECRET_PATTERN = re.compile(
    r"(AIza[0-9A-Za-z\-_]{10,}|ya29\.[0-9A-Za-z\-_]+|Bearer\s+[0-9A-Za-z\.\-_]+)",
    re.IGNORECASE,
)


class SecretRedactingFilter(logging.Filter):
    """Redact API keys or bearer tokens from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Sanitize message and args before formatting."""
        message = str(record.getMessage())
        sanitized = _SECRET_PATTERN.sub("[REDACTED]", message)
        record.msg = sanitized
        record.args = ()
        return True


class StructuredFormatter(logging.Formatter):
    """Emit compact single-line JSON log entries."""

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        payload = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=True)


def configure_logging(level_name: str = "INFO") -> None:
    """Configure root logger with structured formatting and secret filtering."""
    level = getattr(logging, level_name.upper(), logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(StructuredFormatter())
    handler.addFilter(SecretRedactingFilter())

    root_logger = logging.getLogger("disaster_ai")
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(level)
    root_logger.propagate = False
