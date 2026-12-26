"""Thread-safe application observability and latency metrics collector."""

from collections import defaultdict, deque
import threading
from typing import Any

MAX_LATENCY_SAMPLES = 500


def _avg(samples: deque[float]) -> float:
    if not samples:
        return 0.0
    return round(sum(samples) / len(samples), 2)


def _p95(samples: deque[float]) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, int(len(ordered) * 0.95)))
    return round(ordered[idx], 2)


class MetricsCollector:
    """Tracks real live operational metrics across API, ingestion, retrieval, Gemini, and agents."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total_requests = 0
        self._failed_requests = 0
        self._requests_by_path: dict[str, int] = defaultdict(int)
        self._api_latencies: deque[float] = deque(maxlen=MAX_LATENCY_SAMPLES)

        self._doc_success = 0
        self._doc_failures = 0
        self._pdf_latencies: deque[float] = deque(maxlen=MAX_LATENCY_SAMPLES)
        self._embedding_latencies: deque[float] = deque(maxlen=MAX_LATENCY_SAMPLES)

        self._gemini_requests = 0
        self._gemini_failures = 0
        self._gemini_latencies: deque[float] = deque(maxlen=MAX_LATENCY_SAMPLES)

        self._retrieval_requests = 0
        self._retrieval_errors = 0
        self._query_cache_hits = 0
        self._retrieval_latencies: deque[float] = deque(maxlen=MAX_LATENCY_SAMPLES)

        self._agent_executions = 0
        self._agent_failures = 0
        self._agent_latencies: deque[float] = deque(maxlen=MAX_LATENCY_SAMPLES)

    def record_http_request(self, path: str, status_code: int, duration_ms: float) -> None:
        with self._lock:
            self._total_requests += 1
            if status_code >= 400:
                self._failed_requests += 1
            self._requests_by_path[path] += 1
            self._api_latencies.append(duration_ms)

    def record_document_processing(
        self,
        *,
        success: bool,
        total_ms: float,
        embedding_ms: float | None = None,
    ) -> None:
        with self._lock:
            if success:
                self._doc_success += 1
                self._pdf_latencies.append(total_ms)
                if embedding_ms is not None:
                    self._embedding_latencies.append(embedding_ms)
            else:
                self._doc_failures += 1

    def record_gemini_call(self, *, success: bool, latency_ms: float) -> None:
        with self._lock:
            self._gemini_requests += 1
            if success:
                self._gemini_latencies.append(latency_ms)
            else:
                self._gemini_failures += 1

    def record_retrieval(
        self,
        *,
        duration_ms: float,
        error: bool = False,
        cache_hit: bool = False,
    ) -> None:
        with self._lock:
            self._retrieval_requests += 1
            if error:
                self._retrieval_errors += 1
            else:
                self._retrieval_latencies.append(duration_ms)
                if cache_hit:
                    self._query_cache_hits += 1

    def record_agent_execution(self, *, duration_ms: float, failed: bool) -> None:
        with self._lock:
            self._agent_executions += 1
            if failed:
                self._agent_failures += 1
            self._agent_latencies.append(duration_ms)

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of all operational counters and latency statistics."""
        with self._lock:
            top_paths = dict(
                sorted(
                    self._requests_by_path.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )[:15]
            )
            return {
                "api": {
                    "total_requests": self._total_requests,
                    "failed_requests": self._failed_requests,
                    "avg_response_time_ms": _avg(self._api_latencies),
                    "p95_response_time_ms": _p95(self._api_latencies),
                    "requests_by_path": top_paths,
                },
                "documents": {
                    "processed_success": self._doc_success,
                    "processing_failures": self._doc_failures,
                    "avg_processing_time_ms": _avg(self._pdf_latencies),
                    "avg_embedding_time_ms": _avg(self._embedding_latencies),
                },
                "retrieval": {
                    "total_queries": self._retrieval_requests,
                    "errors": self._retrieval_errors,
                    "query_cache_hits": self._query_cache_hits,
                    "avg_latency_ms": _avg(self._retrieval_latencies),
                },
                "gemini": {
                    "total_calls": self._gemini_requests,
                    "failures": self._gemini_failures,
                    "avg_latency_ms": _avg(self._gemini_latencies),
                },
                "agents": {
                    "total_executions": self._agent_executions,
                    "failures": self._agent_failures,
                    "avg_execution_time_ms": _avg(self._agent_latencies),
                },
            }
