"""Structured JSON logging with request-ID propagation and automatic secret redaction."""

from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
import os
import re
from typing import Any

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")

# Patterns to redact secrets / API keys / JWTs / passwords if accidentally included in error messages
_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"(GEMINI_API_KEY\s*=\s*)([^\s,;\"']+)", re.IGNORECASE),
    re.compile(r"(api[_-]?key[\"']?\s*[:=]\s*[\"']?)([^\"'\s,;]+)", re.IGNORECASE),
    re.compile(r"(Bearer\s+)([A-Za-z0-9\-._~+/]+=*)", re.IGNORECASE),
    re.compile(r"eyJ[A-Za-z0-9\-_]+\.eyJ[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+"),
    re.compile(r"((?:password|passwd|secret|access_token)[\"']?\s*[:=]\s*[\"']?)([^\"'\s,;]+)", re.IGNORECASE),
)

_STRUCTURED_FIELDS = (
    "event",
    "request_id",
    "session_id",
    "request_type",
    "method",
    "path",
    "status_code",
    "duration_ms",
    "retrieval_duration_ms",
    "llm_duration_ms",
    "agent_duration_ms",
    "retrieved_chunks",
    "verification_attempts",
    "revision_count",
    "error_type",
    "failure_reason",
    "model_name",
    "attempt",
)


def redact_sensitive_text(text: str) -> str:
    """Scrub API keys, JWTs, passwords, and bearer tokens from text before logging or returning errors."""
    if not text:
        return text
    sanitized = text
    sanitized = _SECRET_PATTERNS[0].sub("[REDACTED_API_KEY]", sanitized)
    sanitized = _SECRET_PATTERNS[1].sub(r"\1[REDACTED]", sanitized)
    sanitized = _SECRET_PATTERNS[2].sub(r"\1[REDACTED]", sanitized)
    sanitized = _SECRET_PATTERNS[3].sub(r"\1[REDACTED]", sanitized)
    sanitized = _SECRET_PATTERNS[4].sub("[REDACTED_JWT]", sanitized)
    sanitized = _SECRET_PATTERNS[5].sub(r"\1[REDACTED]", sanitized)
    return sanitized


class SecretRedactionFilter(logging.Filter):
    """Logging filter that redacts credentials and attaches current request_id."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(record, "request_id", None):
            record.request_id = request_id_ctx.get()

        if isinstance(record.msg, str):
            record.msg = redact_sensitive_text(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_sensitive_text(a) if isinstance(a, str) else a
                    for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_sensitive_text(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }

        for field_name in ("failure_reason", "error_type"):
            val = getattr(record, field_name, None)
            if isinstance(val, str):
                setattr(record, field_name, redact_sensitive_text(val))
        return True


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line structured JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", request_id_ctx.get()),
            "message": redact_sensitive_text(record.getMessage()),
        }

        for key in _STRUCTURED_FIELDS:
            if key == "request_id":
                continue
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = redact_sensitive_text(val) if isinstance(val, str) else val

        if record.exc_info and record.exc_info[1] is not None:
            payload["exception"] = redact_sensitive_text(
                f"{type(record.exc_info[1]).__name__}: {record.exc_info[1]}"
            )

        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_structured_logging(level: str | None = None) -> None:
    """Configure root logging with JSON output and automatic secret redaction."""
    log_level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    log_level = getattr(logging, log_level_name, logging.INFO)

    root = logging.getLogger()
    root.setLevel(log_level)

    # Avoid duplicating handlers across reloads
    if not any(isinstance(getattr(h, "formatter", None), StructuredJsonFormatter) for h in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(StructuredJsonFormatter())
        handler.addFilter(SecretRedactionFilter())
        root.handlers = [handler]
    else:
        for handler in root.handlers:
            if not any(isinstance(f, SecretRedactionFilter) for f in handler.filters):
                handler.addFilter(SecretRedactionFilter())


def log_structured_event(
    logger: logging.Logger,
    event: str,
    message: str,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """Emit a structured log entry with standard observability fields."""
    extra: dict[str, Any] = {
        "event": event,
        "request_id": fields.pop("request_id", request_id_ctx.get()),
    }
    for key, val in fields.items():
        if val is not None:
            extra[key] = redact_sensitive_text(val) if isinstance(val, str) else val
    logger.log(level, message, extra=extra)
