"""Semantic search and retrieval service with user isolation and LRU query-embedding caching."""

from collections import OrderedDict
from dataclasses import dataclass
import logging
import threading
import time
from typing import Any

from backend.core.logging_config import log_structured_event
from backend.services.document_manager import DocumentManager, DocumentNotFoundError
from backend.services.embedding_service import EmbeddingService
from backend.services.vector_store import VectorSearchHit, VectorStore

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 5
MAX_TOP_K = 20
DEFAULT_SIMILARITY_THRESHOLD = 0.25
MAX_QUESTION_LENGTH = 2000
MAX_QUERY_EMBED_CACHE = 128

METRIC_NAME = "cosine_similarity"
METRIC_INTERPRETATION = (
    "similarity_score is derived from ChromaDB cosine distance as (1 - distance), "
    "ranging from -1.0 to 1.0 where higher values indicate closer semantic match. "
    "Raw cosine distance is also returned (lower is closer)."
)


class QueryValidationError(ValueError):
    """Raised when a user query is empty, too long, or uses invalid retrieval parameters."""


@dataclass(frozen=True)
class RetrievalResult:
    """Structured result of semantic search and relevance-threshold filtering."""

    question: str
    chunks: list[VectorSearchHit]
    total_candidates: int
    filtered_out_count: int
    top_k: int
    similarity_threshold: float
    document_id_filter: str | None
    metric_name: str
    metric_interpretation: str
    retrieval_time_ms: float
    cache_hit: bool = False


class RetrievalService:
    """Embeds user questions (with LRU caching) and retrieves user-scoped PDF chunks from ChromaDB."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        document_manager: DocumentManager | None = None,
        default_top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        max_question_length: int = MAX_QUESTION_LENGTH,
        metrics_collector: Any | None = None,
    ) -> None:
        if default_top_k <= 0 or default_top_k > MAX_TOP_K:
            raise ValueError(f"default_top_k must be between 1 and {MAX_TOP_K}.")
        if not -1.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between -1.0 and 1.0.")

        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.document_manager = document_manager
        self.default_top_k = default_top_k
        self.similarity_threshold = similarity_threshold
        self.max_question_length = max_question_length
        self.metrics_collector = metrics_collector

        self._cache_lock = threading.Lock()
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()

    def validate_question(self, question: str) -> str:
        """Validate and sanitize a user query string."""
        cleaned = (question or "").strip()
        if not cleaned:
            raise QueryValidationError("Question cannot be empty.")
        if len(cleaned) > self.max_question_length:
            raise QueryValidationError(
                f"Question exceeds maximum length of {self.max_question_length} characters "
                f"(received {len(cleaned)})."
            )
        return cleaned

    def embed_query(self, question: str) -> list[float]:
        """Convert a validated question into an embedding using the shared model with LRU cache."""
        vector, _ = self._embed_query_with_cache(question)
        return vector

    def _embed_query_with_cache(self, question: str) -> tuple[list[float], bool]:
        cleaned = self.validate_question(question)
        cache_key = f"{self.embedding_service.model_name}:{cleaned.lower()}"

        with self._cache_lock:
            cached = self._query_cache.get(cache_key)
            if cached is not None:
                self._query_cache.move_to_end(cache_key)
                return list(cached), True

        vectors = self.embedding_service.embed_texts([cleaned])
        vector = vectors[0]

        with self._cache_lock:
            self._query_cache[cache_key] = list(vector)
            if len(self._query_cache) > MAX_QUERY_EMBED_CACHE:
                self._query_cache.popitem(last=False)

        return vector, False

    def clear_query_cache(self) -> None:
        with self._cache_lock:
            self._query_cache.clear()

    def retrieve(
        self,
        question: str,
        document_id: str | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        *,
        user_id: str | None = None,
    ) -> RetrievalResult:
        """Retrieve relevant document chunks from ChromaDB scoped strictly to user_id."""
        cleaned_question = self.validate_question(question)

        effective_top_k = self.default_top_k if top_k is None else top_k
        if effective_top_k <= 0 or effective_top_k > MAX_TOP_K:
            raise QueryValidationError(f"top_k must be between 1 and {MAX_TOP_K}.")

        effective_threshold = (
            self.similarity_threshold
            if similarity_threshold is None
            else similarity_threshold
        )
        if not -1.0 <= effective_threshold <= 1.0:
            raise QueryValidationError("similarity_threshold must be between -1.0 and 1.0.")

        if document_id is not None and self.document_manager is not None:
            if not self.document_manager.has_document(document_id, user_id=user_id):
                raise DocumentNotFoundError(f"Document '{document_id}' was not found.")

        started_at = time.perf_counter()

        try:
            # Short-circuit cleanly when no chunks exist for this user/scope
            available_chunks = self.vector_store.count_filtered(
                document_id=document_id,
                user_id=user_id,
            )
            if available_chunks == 0:
                elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
                if self.metrics_collector is not None:
                    self.metrics_collector.record_retrieval(
                        duration_ms=elapsed_ms,
                        error=False,
                        cache_hit=False,
                    )
                return RetrievalResult(
                    question=cleaned_question,
                    chunks=[],
                    total_candidates=0,
                    filtered_out_count=0,
                    top_k=effective_top_k,
                    similarity_threshold=effective_threshold,
                    document_id_filter=document_id,
                    metric_name=METRIC_NAME,
                    metric_interpretation=METRIC_INTERPRETATION,
                    retrieval_time_ms=elapsed_ms,
                    cache_hit=False,
                )

            query_embedding, cache_hit = self._embed_query_with_cache(cleaned_question)
            candidates = self.vector_store.query(
                query_embedding=query_embedding,
                top_k=effective_top_k,
                document_id=document_id,
                user_id=user_id,
            )

            relevant_chunks = [
                hit for hit in candidates if hit.similarity_score >= effective_threshold
            ]
            filtered_out = len(candidates) - len(relevant_chunks)
            elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)

            if self.metrics_collector is not None:
                self.metrics_collector.record_retrieval(
                    duration_ms=elapsed_ms,
                    error=False,
                    cache_hit=cache_hit,
                )

            log_structured_event(
                logger,
                event="retrieval_complete",
                message="Semantic retrieval finished",
                request_type="retrieval",
                retrieval_duration_ms=elapsed_ms,
                retrieved_chunks=len(relevant_chunks),
            )

            return RetrievalResult(
                question=cleaned_question,
                chunks=relevant_chunks,
                total_candidates=len(candidates),
                filtered_out_count=filtered_out,
                top_k=effective_top_k,
                similarity_threshold=effective_threshold,
                document_id_filter=document_id,
                metric_name=METRIC_NAME,
                metric_interpretation=METRIC_INTERPRETATION,
                retrieval_time_ms=elapsed_ms,
                cache_hit=cache_hit,
            )
        except Exception:
            if self.metrics_collector is not None:
                self.metrics_collector.record_retrieval(
                    duration_ms=round((time.perf_counter() - started_at) * 1000.0, 2),
                    error=True,
                    cache_hit=False,
                )
            raise
