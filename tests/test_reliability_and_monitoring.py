"""Tests for Phase 5 reliability: structured logging redaction, Gemini retries/timeouts, ChromaDB failures, and /system/status."""

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
import numpy as np
import pytest

from backend.core.logging_config import (
    SecretRedactionFilter,
    StructuredJsonFormatter,
    redact_sensitive_text,
)
from backend.evaluation.evaluator import EvaluationRunner
from backend.main import create_app
from backend.services.auth_service import AuthService
from backend.services.conversation_manager import ConversationManager
from backend.services.document_manager import DocumentManager
from backend.services.embedding_service import EmbeddingService
from backend.services.gemini_service import (
    GeminiConfigurationError,
    GeminiService,
    GeminiTimeoutError,
)
from backend.services.job_manager import JobManager
from backend.services.rag_service import RAGService
from backend.services.retrieval_service import RetrievalService
from backend.services.vector_store import VectorStore, VectorStoreError


def test_secret_redaction_and_structured_json_logging() -> None:
    raw = "Failed with key AIzaSyD1234567890ABCDEFGHIJKLMN and Bearer eyJhbGciOi.token and GEMINI_API_KEY=secret123"
    redacted = redact_sensitive_text(raw)
    assert "AIzaSyD" not in redacted
    assert "eyJhbGciOi" not in redacted
    assert "secret123" not in redacted
    assert "[REDACTED" in redacted

    record = logging.LogRecord(
        name="test.logger",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Attempt with AIzaSyD1234567890ABCDEFGHIJKLMN",
        args=(),
        exc_info=None,
    )
    record.event = "unit_test"
    record.request_id = "req-abc123"
    SecretRedactionFilter().filter(record)
    formatted = StructuredJsonFormatter().format(record)
    parsed = json.loads(formatted)
    assert parsed["request_id"] == "req-abc123"
    assert parsed["event"] == "unit_test"
    assert "AIzaSyD" not in parsed["message"]


def test_gemini_exponential_backoff_retry_and_bounded_timeout() -> None:
    sleeps: list[float] = []

    # 1. Transient 429 rate limit succeeds on 3rd attempt with exponential backoff (0.5s, 1.0s)
    flaky_client = MagicMock()
    flaky_client.models.generate_content.side_effect = [
        genai_errors.APIError(429, {"error": {"message": "RESOURCE_EXHAUSTED"}}),
        genai_errors.APIError(503, {"error": {"message": "UNAVAILABLE"}}),
        SimpleNamespace(
            text="Recovered grounded answer.",
            usage_metadata=SimpleNamespace(prompt_token_count=40, candidates_token_count=12),
        ),
    ]
    svc = GeminiService(
        model_name="gemini-2.5-flash",
        max_retries=2,
        retry_base_delay=0.5,
        sleep_fn=sleeps.append,
        client=flaky_client,
    )
    res = svc.generate_answer("sys", "user")
    assert res.text == "Recovered grounded answer."
    assert res.attempts == 3
    assert sleeps == [0.5, 1.0]

    # 2. Persistent timeout exhausts retries and stops cleanly (no infinite loop)
    timeout_sleeps: list[float] = []
    timeout_client = MagicMock()
    timeout_client.models.generate_content.side_effect = TimeoutError("read timed out")
    timeout_svc = GeminiService(
        max_retries=2,
        retry_base_delay=0.25,
        sleep_fn=timeout_sleeps.append,
        client=timeout_client,
    )
    with pytest.raises(GeminiTimeoutError, match="timed out"):
        timeout_svc.generate_answer("sys", "user")
    assert timeout_client.models.generate_content.call_count == 3
    assert timeout_sleeps == [0.25, 0.5]

    # 3. Missing API key fails fast with zero retries
    unconfigured = GeminiService(api_key="", max_retries=3, sleep_fn=sleeps.append)
    with pytest.raises(GeminiConfigurationError):
        unconfigured.generate_answer("sys", "user")


def test_chromadb_unavailable_returns_503_and_unhealthy_system_status(tmp_path: Path) -> None:
    stub_model = MagicMock()
    stub_model.get_sentence_embedding_dimension.return_value = 384
    stub_model.encode.return_value = np.ones((1, 384), dtype=np.float32)

    embedder = EmbeddingService(model=stub_model)
    store = VectorStore(persist_directory=tmp_path / "chroma")
    doc_manager = DocumentManager(
        embedding_service=embedder,
        storage_dir=tmp_path / "processed",
        vector_store=store,
    )
    retrieval = RetrievalService(
        embedding_service=embedder,
        vector_store=store,
        document_manager=doc_manager,
    )
    gemini = GeminiService(api_key="AIzaSyFakeTestSecretKeyValue1234567890", model_name="gemini-2.5-flash")
    conv = ConversationManager()
    rag = RAGService(retrieval, gemini, conv)

    auth_service = AuthService(db_path=tmp_path / "auth.sqlite3", bcrypt_rounds=4)
    job_manager = JobManager(
        document_manager=doc_manager,
        jobs_dir=tmp_path / "jobs",
        staging_dir=tmp_path / "staging",
    )
    app = create_app(
        document_manager=doc_manager,
        vector_store=store,
        gemini_service=gemini,
        conversation_manager=conv,
        retrieval_service=retrieval,
        rag_service=rag,
        auth_service=auth_service,
        job_manager=job_manager,
    )
    app.state.evaluation_runner = EvaluationRunner(
        document_manager=doc_manager,
        retrieval_service=retrieval,
        rag_service=rag,
        agent_orchestrator=app.state.agent_orchestrator,
        storage_dir=tmp_path / "evals",
    )
    client = TestClient(app)
    reg = client.post(
        "/auth/register",
        json={
            "username": "rel_tester",
            "email": "rel_tester@example.com",
            "password": "Password123!",
        },
    )
    assert reg.status_code == 201
    client.headers.update({"Authorization": f"Bearer {reg.json()['access_token']}"})

    # Normal /system/status check: healthy, attaches X-Request-ID, never exposes GEMINI_API_KEY
    ok_status = client.get("/system/status")
    assert ok_status.status_code == 200
    assert "X-Request-ID" in ok_status.headers
    status_json = ok_status.json()
    assert status_json["overall_status"] == "healthy"
    assert status_json["chromadb"]["status"] == "ready"
    assert status_json["document_storage"]["status"] == "ready"
    assert "AIzaSyFakeTestSecretKeyValue" not in ok_status.text

    # Simulate ChromaDB failure during query & status check
    store.count = MagicMock(return_value=5)  # type: ignore[method-assign]
    store.count_filtered = MagicMock(return_value=5)  # type: ignore[method-assign]
    store.query = MagicMock(side_effect=VectorStoreError("ChromaDB connection lost"))  # type: ignore[method-assign]

    ret_fail = client.post("/chat/retrieve", json={"question": "Test query"})
    assert ret_fail.status_code == 503
    assert "ChromaDB" in ret_fail.json()["detail"]

    ask_fail = client.post("/chat/ask", json={"question": "Test query"})
    assert ask_fail.status_code == 503

    agent_fail = client.post("/agents/execute", json={"question": "Test query"})
    assert agent_fail.status_code == 503

    # Simulate count() failing for /system/status -> reports unhealthy honestly
    store.count = MagicMock(side_effect=RuntimeError("SQLite locked"))  # type: ignore[method-assign]
    bad_status = client.get("/system/status")
    assert bad_status.status_code == 200
    assert bad_status.json()["overall_status"] == "unhealthy"
    assert bad_status.json()["chromadb"]["status"] == "unavailable"
