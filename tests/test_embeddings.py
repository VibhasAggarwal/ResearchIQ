"""Unit tests for the reusable Sentence Transformers embedding service."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from backend.services.embedding_service import (
    DEFAULT_EMBEDDING_DIMENSION,
    EmbeddingDimensionError,
    EmbeddingMemoryError,
    EmbeddingModelLoadError,
    EmbeddingService,
)


class FakeEmbeddingModel:
    """Lightweight deterministic embedding model for fast offline unit tests."""

    def __init__(self, dimension: int = DEFAULT_EMBEDDING_DIMENSION) -> None:
        self.dimension = dimension
        self.encode_calls: list[dict] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def encode(
        self,
        sentences: list[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        self.encode_calls.append(
            {
                "count": len(sentences),
                "batch_size": batch_size,
                "sentences": list(sentences),
            }
        )
        vectors = np.full((len(sentences), self.dimension), 0.1, dtype=np.float32)
        return vectors


def test_batch_embedding_and_dimension_validation() -> None:
    fake_model = FakeEmbeddingModel(dimension=384)
    service = EmbeddingService(model=fake_model, batch_size=16)

    texts = ["Chunk one text", "Chunk two text", "Chunk three text"]
    vectors = service.embed_texts(texts)

    # Batched in a single encode call rather than per-chunk
    assert len(fake_model.encode_calls) == 1
    assert fake_model.encode_calls[0]["count"] == 3
    assert fake_model.encode_calls[0]["batch_size"] == 16

    assert len(vectors) == 3
    assert all(len(vec) == 384 for vec in vectors)
    assert all(isinstance(v, float) for v in vectors[0])


def test_wrong_embedding_dimension_raises_error() -> None:
    bad_model = FakeEmbeddingModel(dimension=128)
    service = EmbeddingService(expected_dimension=384, model=bad_model)

    with pytest.raises(EmbeddingDimensionError, match="expected 384"):
        service.embed_texts(["Chunk text"])


def test_non_finite_embedding_values_rejected() -> None:
    nan_model = MagicMock()
    nan_model.encode.return_value = np.full((1, 384), np.nan, dtype=np.float32)
    service = EmbeddingService(expected_dimension=384, model=nan_model)

    with pytest.raises(EmbeddingDimensionError, match="non-finite"):
        service.embed_texts(["Chunk text"])


def test_empty_text_list_skips_model_call() -> None:
    fake_model = FakeEmbeddingModel(dimension=384)
    service = EmbeddingService(model=fake_model)

    assert service.embed_texts([]) == []
    assert fake_model.encode_calls == []


def test_memory_error_during_inference_handled_gracefully() -> None:
    oom_model = MagicMock()
    oom_model.encode.side_effect = MemoryError("Cannot allocate tensor")
    service = EmbeddingService(model=oom_model)

    with pytest.raises(EmbeddingMemoryError, match="Insufficient memory"):
        service.embed_texts(["Some chunk"])


def test_model_load_failure_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import sentence_transformers

    def failing_loader(*args, **kwargs):
        raise OSError("Unable to reach Hugging Face Hub")

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", failing_loader)
    service = EmbeddingService(model_name="sentence-transformers/all-MiniLM-L6-v2")

    with pytest.raises(EmbeddingModelLoadError, match="Failed to load embedding model"):
        service.get_model()
