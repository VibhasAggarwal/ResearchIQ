"""Reusable Sentence Transformers embedding service with batch processing and validation."""

from collections.abc import Sequence
import math
import threading
from typing import Any

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIMENSION = 384
DEFAULT_BATCH_SIZE = 32


class EmbeddingError(Exception):
    """Base exception for embedding generation failures."""

    error_code: str = "embedding_error"
    http_status: int = 500


class EmbeddingModelLoadError(EmbeddingError):
    """Raised when the Sentence Transformers model cannot be loaded."""

    error_code = "embedding_model_load_error"
    http_status = 503


class EmbeddingMemoryError(EmbeddingError):
    """Raised when embedding model loading or inference exhausts available memory."""

    error_code = "embedding_memory_error"
    http_status = 503


class EmbeddingDimensionError(EmbeddingError):
    """Raised when generated embeddings do not match the expected vector dimension."""

    error_code = "embedding_dimension_error"
    http_status = 500


def _is_oom_error(exc: BaseException) -> bool:
    """Detect Python or PyTorch out-of-memory errors across CPU and GPU backends."""
    if isinstance(exc, MemoryError):
        return True
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    return "outofmemory" in name or "out of memory" in message or "cannot allocate memory" in message


class EmbeddingService:
    """Thread-safe, lazily loaded Sentence Transformers service for batch chunk embeddings."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        expected_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
        batch_size: int = DEFAULT_BATCH_SIZE,
        model: Any | None = None,
    ) -> None:
        if expected_dimension <= 0:
            raise ValueError("expected_dimension must be a positive integer.")
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        self.model_name = model_name
        self.expected_dimension = expected_dimension
        self.batch_size = batch_size
        self._model: Any | None = model
        self._lock = threading.Lock()
        self._last_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        """Return True if the underlying embedding model is already loaded in memory."""
        return self._model is not None

    def get_status(self) -> dict[str, Any]:
        """Return safe operational status of the reusable embedding service."""
        return {
            "status": "error" if (self._last_error and not self.is_loaded) else "ready",
            "model_name": self.model_name,
            "expected_dimension": self.expected_dimension,
            "loaded": self.is_loaded,
            "batch_size": self.batch_size,
        }

    def get_model(self) -> Any:
        """Return the cached SentenceTransformer model, loading it once on first use."""
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            try:
                from sentence_transformers import SentenceTransformer

                loaded_model = SentenceTransformer(self.model_name)
            except BaseException as exc:
                self._last_error = str(exc)
                if _is_oom_error(exc):
                    raise EmbeddingMemoryError(
                        f"Insufficient memory to load embedding model '{self.model_name}'. "
                        "Close memory-intensive processes or use a smaller batch size."
                    ) from exc
                raise EmbeddingModelLoadError(
                    f"Failed to load embedding model '{self.model_name}': {exc}. "
                    "Ensure network access to Hugging Face Hub or pre-cache the model locally."
                ) from exc

            self._last_error = None

            get_dim = getattr(loaded_model, "get_sentence_embedding_dimension", None)
            if callable(get_dim):
                reported_dim = get_dim()
                if reported_dim is not None and int(reported_dim) != self.expected_dimension:
                    raise EmbeddingDimensionError(
                        f"Loaded model '{self.model_name}' reported dimension {reported_dim}, "
                        f"expected {self.expected_dimension}."
                    )

            self._model = loaded_model
            return self._model

    def embed_texts(
        self,
        texts: Sequence[str],
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Generate normalized batch embeddings and validate vector dimensions.

        All chunks are encoded in a single batched `model.encode(...)` call rather than
        one-by-one.
        """
        if not texts:
            return []

        text_list = [str(item) for item in texts]
        effective_batch_size = self.batch_size if batch_size is None else batch_size
        if effective_batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        model = self.get_model()

        try:
            raw_vectors = model.encode(
                text_list,
                batch_size=effective_batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        except BaseException as exc:
            if _is_oom_error(exc):
                raise EmbeddingMemoryError(
                    f"Insufficient memory while generating embeddings for {len(text_list)} chunk(s)."
                ) from exc
            raise EmbeddingError(
                f"Failed to generate embeddings with '{self.model_name}': {exc}"
            ) from exc

        return self._validate_and_convert(raw_vectors, expected_count=len(text_list))

    def _validate_and_convert(
        self,
        raw_vectors: Any,
        expected_count: int,
    ) -> list[list[float]]:
        """Convert model output to pure Python floats and validate shape and values."""
        if hasattr(raw_vectors, "tolist"):
            vectors_list = raw_vectors.tolist()
        else:
            vectors_list = list(raw_vectors)

        if len(vectors_list) != expected_count:
            raise EmbeddingDimensionError(
                f"Expected {expected_count} embedding vector(s), received {len(vectors_list)}."
            )

        validated: list[list[float]] = []
        for idx, vector in enumerate(vectors_list):
            if not isinstance(vector, (list, tuple)):
                raise EmbeddingDimensionError(
                    f"Embedding at index {idx} is not a 1D vector."
                )
            if len(vector) != self.expected_dimension:
                raise EmbeddingDimensionError(
                    f"Embedding at index {idx} has dimension {len(vector)}, "
                    f"expected {self.expected_dimension}."
                )
            float_vector = [float(value) for value in vector]
            if not all(math.isfinite(value) for value in float_vector):
                raise EmbeddingDimensionError(
                    f"Embedding at index {idx} contains non-finite values (NaN or Inf)."
                )
            validated.append(float_vector)

        return validated
