"""Unit tests for retrieval, Gemini integration (mocked), grounded RAG answers, citations, and session isolation."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from backend.services.conversation_manager import ConversationManager
from backend.services.embedding_service import EmbeddingService
from backend.services.gemini_service import (
    GeminiConfigurationError,
    GeminiRateLimitError,
    GeminiService,
    GeminiServiceError,
    GeminiTimeoutError,
)
from backend.services.rag_service import RAGService
from backend.services.retrieval_service import QueryValidationError, RetrievalService
from backend.services.vector_store import VectorStore


class TopicStubModel:
    """Deterministic 384-d semantic stub that maps topic keywords to orthogonal unit vectors."""

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, sentences: list[str], **kwargs) -> np.ndarray:
        vectors = []
        for text in sentences:
            lower = text.lower()
            vec = np.zeros(384, dtype=np.float32)
            if any(w in lower for w in ("quantum", "qubit", "entanglement")):
                vec[0] = 1.0
            elif any(w in lower for w in ("protein", "folding", "amino")):
                vec[1] = 1.0
            elif any(w in lower for w in ("chocolate", "baking", "recipe")):
                vec[2] = 1.0
            else:
                vec[3] = 1.0
            vectors.append(vec)
        return np.stack(vectors)


def _mock_gemini_client(answer_text: str) -> MagicMock:
    client = MagicMock()
    response = SimpleNamespace(
        text=answer_text,
        usage_metadata=SimpleNamespace(prompt_token_count=150, candidates_token_count=45),
    )
    client.models.generate_content.return_value = response
    return client


def test_query_embedding_and_relevance_threshold_filtering(tmp_path: Path) -> None:
    embedder = EmbeddingService(model=TopicStubModel())
    store = VectorStore(persist_directory=tmp_path / "chroma")

    chunks = [
        {
            "document_id": "doc-q",
            "document_name": "Quantum_Review.pdf",
            "page_number": 4,
            "chunk_id": "doc-q_p4_c0",
            "chunk_index": 0,
            "total_chunks": 1,
            "token_count": 30,
            "text": "Quantum error correction protects logical qubits against decoherence.",
        },
        {
            "document_id": "doc-p",
            "document_name": "Protein_Folding.pdf",
            "page_number": 9,
            "chunk_id": "doc-p_p9_c0",
            "chunk_index": 0,
            "total_chunks": 1,
            "token_count": 28,
            "text": "Protein folding predicts 3D structures from amino acid sequences.",
        },
    ]
    store.add_chunks(chunks, embedder.embed_texts([c["text"] for c in chunks]))

    retrieval = RetrievalService(
        embedding_service=embedder,
        vector_store=store,
        similarity_threshold=0.5,
    )

    # Query embedding should have 384 dimensions
    q_vec = retrieval.embed_query("How do qubits handle decoherence?")
    assert len(q_vec) == 384

    # Only the quantum chunk passes similarity threshold 0.5; protein chunk (~0.0) is filtered out
    result = retrieval.retrieve("How do qubits handle decoherence?", top_k=5)
    assert len(result.chunks) == 1
    assert result.chunks[0].document_name == "Quantum_Review.pdf"
    assert result.chunks[0].page_number == 4
    assert result.filtered_out_count == 1
    assert result.metric_name == "cosine_similarity"

    # Unrelated question produces empty relevant results
    unrelated = retrieval.retrieve("What is the best chocolate baking recipe?", top_k=5)
    assert unrelated.chunks == []
    assert unrelated.filtered_out_count == 2


def test_empty_and_overlong_questions_rejected(tmp_path: Path) -> None:
    retrieval = RetrievalService(
        embedding_service=EmbeddingService(model=TopicStubModel()),
        vector_store=VectorStore(persist_directory=tmp_path / "chroma"),
        max_question_length=50,
    )

    with pytest.raises(QueryValidationError, match="empty"):
        retrieval.retrieve("   ")

    with pytest.raises(QueryValidationError, match="maximum length"):
        retrieval.retrieve("a" * 51)


def test_gemini_service_error_and_config_handling() -> None:
    # Missing / placeholder API key
    unconfigured = GeminiService(api_key="your_gemini_api_key_here")
    assert unconfigured.is_configured is False
    with pytest.raises(GeminiConfigurationError, match="GEMINI_API_KEY"):
        unconfigured.generate_answer("system", "user")

    # Successful mocked generation
    ok_client = _mock_gemini_client("Grounded summary answer.")
    ok_service = GeminiService(model_name="gemini-2.5-flash", client=ok_client)
    assert ok_service.is_configured is True
    gen = ok_service.generate_answer("System instructions", "User prompt")
    assert gen.text == "Grounded summary answer."
    assert gen.prompt_tokens == 150
    assert gen.output_tokens == 45

    # Rate limit handling
    rate_client = MagicMock()
    rate_client.models.generate_content.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")
    # Note: non-APIError generic exceptions raise GeminiServiceError unless timeout; test APIError directly
    from google.genai import errors as genai_errors

    rate_client.models.generate_content.side_effect = genai_errors.APIError(
        429, {"error": {"message": "RESOURCE_EXHAUSTED"}}
    )
    with pytest.raises(GeminiRateLimitError, match="rate limit"):
        GeminiService(client=rate_client).generate_answer("sys", "user")

    # Timeout handling
    timeout_client = MagicMock()
    timeout_client.models.generate_content.side_effect = TimeoutError("timed out")
    with pytest.raises(GeminiTimeoutError, match="timed out"):
        GeminiService(client=timeout_client).generate_answer("sys", "user")

    # Empty response handling
    empty_client = _mock_gemini_client("   ")
    with pytest.raises(GeminiServiceError, match="empty response"):
        GeminiService(client=empty_client).generate_answer("sys", "user")


def test_rag_grounded_answer_citations_refusal_and_session_isolation(tmp_path: Path) -> None:
    embedder = EmbeddingService(model=TopicStubModel())
    store = VectorStore(persist_directory=tmp_path / "chroma")

    chunks = [
        {
            "document_id": "doc-q",
            "document_name": "Quantum_Review.pdf",
            "page_number": 4,
            "chunk_id": "doc-q_p4_c0",
            "chunk_index": 0,
            "total_chunks": 2,
            "token_count": 35,
            "text": "Surface codes suppress logical qubit error rates below threshold.",
        },
        {
            "document_id": "doc-q",
            "document_name": "Quantum_Review.pdf",
            "page_number": 4,
            "chunk_id": "doc-q_p4_c1",
            "chunk_index": 1,
            "total_chunks": 2,
            "token_count": 25,
            "text": "Entanglement distillation improves fidelity across noisy quantum links.",
        },
    ]
    store.add_chunks(chunks, embedder.embed_texts([c["text"] for c in chunks]))

    retrieval = RetrievalService(
        embedding_service=embedder,
        vector_store=store,
        similarity_threshold=0.5,
    )
    mock_client = _mock_gemini_client(
        "Based on the retrieved excerpts, surface codes suppress logical qubit error rates "
        "[Quantum_Review.pdf – Page 4]. (Note: even if text mentioned Fake_Paper.pdf Page 99, "
        "structured citations must come strictly from metadata.)"
    )
    gemini = GeminiService(model_name="gemini-2.5-flash", client=mock_client)
    history = ConversationManager()
    rag = RAGService(
        retrieval_service=retrieval,
        gemini_service=gemini,
        conversation_manager=history,
    )

    # 1. Grounded question in session-A
    resp = rag.ask(
        question="How do surface codes help quantum qubits?",
        session_id="session-A",
        top_k=5,
    )
    assert resp.insufficient_context is False
    assert "surface codes" in resp.answer.lower()
    # Citations come strictly from retrieved metadata (deduplicated per doc+page)
    assert len(resp.sources) == 1
    assert resp.sources[0].document_name == "Quantum_Review.pdf"
    assert resp.sources[0].page_number == 4
    assert resp.sources[0].citation_label == "Quantum_Review.pdf – Page 4"
    assert mock_client.models.generate_content.call_count == 1

    # Verify prompt sent to Gemini included document name and page number
    sent_contents = mock_client.models.generate_content.call_args.kwargs["contents"]
    assert "Quantum_Review.pdf" in sent_contents
    assert "Page: 4" in sent_contents

    # 2. Unsupported question must NOT invoke Gemini and must return insufficient context
    unsupported = rag.ask(
        question="Give me a chocolate baking recipe.",
        session_id="session-A",
        top_k=5,
    )
    assert unsupported.insufficient_context is True
    assert unsupported.sources == []
    assert unsupported.retrieved_chunks == []
    assert "sufficient" in unsupported.answer.lower()
    # Gemini call count remained 1 (never called for unsupported question!)
    assert mock_client.models.generate_content.call_count == 1

    # 3. Session isolation: session-B has zero messages from session-A
    assert len(history.get_history("session-A")) == 4  # 2 user + 2 assistant
    assert history.get_history("session-B") == []

    # Clearing session-A leaves session-B untouched
    history.add_message("session-B", "user", "Isolated question")
    assert history.clear_history("session-A") == 4
    assert history.get_history("session-A") == []
    assert len(history.get_history("session-B")) == 1
