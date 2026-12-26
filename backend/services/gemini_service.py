"""Reusable Gemini API client service with bounded exponential-backoff retries and structured logging."""

from collections.abc import Callable
from dataclasses import dataclass
import logging
import os
import threading
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from backend.core.logging_config import log_structured_event, redact_sensitive_text

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_TIMEOUT_SECONDS = 45.0
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_RETRIES = 2
MAX_ALLOWED_RETRIES = 4
DEFAULT_RETRY_BASE_DELAY = 0.5
MAX_RETRY_DELAY_SECONDS = 8.0
PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "your-api-key-here"}


class GeminiServiceError(Exception):
    """Base exception for Gemini API failures."""

    error_code: str = "gemini_error"
    http_status: int = 502
    retryable: bool = False


class GeminiConfigurationError(GeminiServiceError):
    """Raised when GEMINI_API_KEY is missing or unconfigured."""

    error_code = "gemini_not_configured"
    http_status = 503
    retryable = False


class GeminiRateLimitError(GeminiServiceError):
    """Raised when Gemini API rejects a request due to quota or rate limits."""

    error_code = "gemini_rate_limited"
    http_status = 429
    retryable = True


class GeminiTimeoutError(GeminiServiceError):
    """Raised when a Gemini API request exceeds the configured timeout."""

    error_code = "gemini_timeout"
    http_status = 504
    retryable = True


class GeminiTransientError(GeminiServiceError):
    """Raised on temporary network/5xx upstream failures eligible for backoff retry."""

    error_code = "gemini_transient_error"
    http_status = 503
    retryable = True


@dataclass(frozen=True)
class GeminiGenerationResult:
    """Structured output returned by GeminiService.generate_answer."""

    text: str
    model_name: str
    latency_ms: float
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    attempts: int = 1


def _classify_exception(exc: Exception, timeout_seconds: float) -> GeminiServiceError:
    """Map SDK and network exceptions into structured GeminiServiceError subclasses."""
    if isinstance(exc, GeminiServiceError):
        return exc

    if isinstance(exc, TimeoutError):
        return GeminiTimeoutError(
            f"Gemini API request timed out after {timeout_seconds:.0f}s."
        )

    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        msg = redact_sensitive_text(str(exc))
        upper_msg = msg.upper()
        if code in (401, 403) or "API_KEY_INVALID" in upper_msg or "API KEY NOT VALID" in upper_msg:
            return GeminiConfigurationError(
                "Invalid GEMINI_API_KEY. Please verify the API key in your .env file and restart the FastAPI backend."
            )
        if code == 429 or "RESOURCE_EXHAUSTED" in upper_msg or "RATE" in upper_msg:
            return GeminiRateLimitError(
                "Gemini API rate limit or quota exceeded. Please wait a moment and try again."
            )
        if code in (408, 504) or "TIMEOUT" in upper_msg or "DEADLINE" in upper_msg:
            return GeminiTimeoutError(f"Gemini API request timed out: {msg}")
        if code in (500, 502, 503) or "UNAVAILABLE" in upper_msg:
            return GeminiTransientError(
                f"Gemini API is temporarily unavailable (status {code}): {msg}"
            )
        return GeminiServiceError(f"Gemini API returned an error (status {code}): {msg}")

    msg = redact_sensitive_text(str(exc))
    low = msg.lower()
    if "timeout" in low or "timed out" in low:
        return GeminiTimeoutError(f"Gemini API request timed out after {timeout_seconds:.0f}s.")
    if any(tok in low for tok in ("connection", "network", "reset by peer", "temporarily unavailable")):
        return GeminiTransientError(f"Network interruption contacting Gemini API: {msg}")
    return GeminiServiceError(f"Gemini API call failed: {msg}")


class GeminiService:
    """Thread-safe wrapper around the google-genai SDK with bounded exponential backoff."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_retries: int | None = None,
        retry_base_delay: float | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        client: Any | None = None,
        metrics_collector: Any | None = None,
    ) -> None:
        raw_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        self._api_key = raw_key.strip()
        self.model_name = (
            model_name
            if model_name is not None
            else os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        ).strip() or DEFAULT_GEMINI_MODEL
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else float(os.getenv("GEMINI_TIMEOUT_SECONDS", str(DEFAULT_GEMINI_TIMEOUT_SECONDS)))
        )
        raw_retries = (
            max_retries
            if max_retries is not None
            else int(os.getenv("GEMINI_MAX_RETRIES", str(DEFAULT_MAX_RETRIES)))
        )
        self.max_retries = max(0, min(MAX_ALLOWED_RETRIES, raw_retries))
        self.retry_base_delay = (
            retry_base_delay
            if retry_base_delay is not None
            else float(os.getenv("GEMINI_RETRY_BASE_DELAY", str(DEFAULT_RETRY_BASE_DELAY)))
        )
        self._sleep = sleep_fn
        self.temperature = temperature
        self._client: Any | None = client
        self._lock = threading.Lock()
        self._last_error: str | None = None
        self.metrics_collector = metrics_collector

    @property
    def is_configured(self) -> bool:
        """Return True if a usable Gemini API key or injected client is present."""
        if self._client is not None:
            return True
        return self._api_key.lower() not in PLACEHOLDER_KEYS

    def _get_client(self) -> Any:
        """Lazily construct and cache the google-genai Client."""
        if self._client is not None:
            return self._client

        if not self.is_configured:
            raise GeminiConfigurationError(
                "GEMINI_API_KEY is not configured. Add a valid GEMINI_API_KEY to your .env "
                "file on the backend server and restart FastAPI."
            )

        with self._lock:
            if self._client is not None:
                return self._client

            timeout_ms = max(1000, int(self.timeout_seconds * 1000))
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=genai_types.HttpOptions(timeout=timeout_ms),
            )
            return self._client

    def generate_answer(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        response_mime_type: str | None = None,
    ) -> GeminiGenerationResult:
        """Call Gemini API with separated prompts and controlled exponential backoff on transient failures."""
        client = self._get_client()
        started_at = time.perf_counter()

        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": self.temperature if temperature is None else temperature,
        }
        if max_output_tokens is not None:
            config_kwargs["max_output_tokens"] = max_output_tokens
        if response_mime_type is not None:
            config_kwargs["response_mime_type"] = response_mime_type

        config = genai_types.GenerateContentConfig(**config_kwargs)

        last_classified: GeminiServiceError | None = None
        total_attempts = self.max_retries + 1

        for attempt in range(1, total_attempts + 1):
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=config,
                )
            except Exception as exc:
                classified = _classify_exception(exc, self.timeout_seconds)
                last_classified = classified
                self._last_error = str(classified)

                if classified.retryable and attempt < total_attempts:
                    delay = min(
                        MAX_RETRY_DELAY_SECONDS,
                        self.retry_base_delay * (2 ** (attempt - 1)),
                    )
                    log_structured_event(
                        logger,
                        event="gemini_retry",
                        message="Transient Gemini error; retrying with exponential backoff",
                        level=logging.WARNING,
                        model_name=self.model_name,
                        attempt=attempt,
                        error_type=classified.error_code,
                        failure_reason=str(classified),
                    )
                    if delay > 0:
                        self._sleep(delay)
                    continue

                log_structured_event(
                    logger,
                    event="gemini_error",
                    message="Gemini API request failed",
                    level=logging.ERROR,
                    model_name=self.model_name,
                    attempt=attempt,
                    error_type=classified.error_code,
                    failure_reason=str(classified),
                )
                if self.metrics_collector is not None:
                    self.metrics_collector.record_gemini_call(
                        success=False,
                        latency_ms=round((time.perf_counter() - started_at) * 1000.0, 2),
                    )
                raise classified from exc

            elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            text = (getattr(response, "text", None) or "").strip()
            if not text:
                empty_err = GeminiServiceError(
                    "Gemini API returned an empty response. Please try rephrasing your question."
                )
                self._last_error = str(empty_err)
                if self.metrics_collector is not None:
                    self.metrics_collector.record_gemini_call(
                        success=False,
                        latency_ms=elapsed_ms,
                    )
                raise empty_err

            self._last_error = None
            if self.metrics_collector is not None:
                self.metrics_collector.record_gemini_call(
                    success=True,
                    latency_ms=elapsed_ms,
                )
            usage = getattr(response, "usage_metadata", None)
            prompt_tokens = getattr(usage, "prompt_token_count", None) if usage else None
            output_tokens = getattr(usage, "candidates_token_count", None) if usage else None

            log_structured_event(
                logger,
                event="gemini_generate_complete",
                message="Gemini generation succeeded",
                model_name=self.model_name,
                llm_duration_ms=elapsed_ms,
                attempt=attempt,
            )

            return GeminiGenerationResult(
                text=text,
                model_name=self.model_name,
                latency_ms=elapsed_ms,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                attempts=attempt,
            )

        assert last_classified is not None
        raise last_classified

    def get_status(self) -> dict[str, Any]:
        """Return safe configuration diagnostics without ever exposing API keys or internal logs."""
        return {
            "configured": self.is_configured,
            "model_name": self.model_name,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "status": "ready" if self.is_configured else "missing_api_key",
        }
