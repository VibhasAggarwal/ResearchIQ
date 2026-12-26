"""Phase 6 tests: security safeguards, production config, restart persistence, and Docker/Render manifests."""

from pathlib import Path
from unittest.mock import MagicMock

from fastapi import APIRouter
from fastapi.testclient import TestClient
import numpy as np
import pymupdf as fitz
import pytest
import yaml

from backend.core.config import AppSettings
from backend.evaluation.evaluator import EvaluationRunner
from backend.main import create_app
from backend.services.auth_service import AuthService
from backend.services.chunking_service import ChunkingService
from backend.services.document_manager import DocumentManager
from backend.services.document_processor import (
    DocumentProcessor,
    InvalidFileTypeError,
    sanitize_filename,
)
from backend.services.embedding_service import EmbeddingService
from backend.services.gemini_service import GeminiService
from backend.services.job_manager import JobManager
from backend.services.retrieval_service import RetrievalService
from backend.services.vector_store import VectorStore
from frontend.components.config import get_frontend_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_pdf(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(45, 45, 550, 780), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def _stub_embedder() -> EmbeddingService:
    stub = MagicMock()
    stub.get_sentence_embedding_dimension.return_value = 384
    stub.encode.side_effect = lambda texts, **kw: np.full((len(texts), 384), 0.1, dtype=np.float32)
    return EmbeddingService(model=stub)


def test_filename_sanitization_blocks_path_traversal_and_unsafe_chars() -> None:
    assert sanitize_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert sanitize_filename(r"..\..\Windows\System32\report (2026).pdf") == "report (2026).pdf"
    assert sanitize_filename("bad<>:\"|?*name.pdf") == "bad_name.pdf"

    with pytest.raises(InvalidFileTypeError):
        sanitize_filename("file\x00.pdf")
    with pytest.raises(InvalidFileTypeError):
        sanitize_filename("..pdf")


def test_production_settings_cors_rejects_wildcard_and_docs_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "*, https://researchiq.streamlit.app/")
    monkeypatch.setenv("ENABLE_API_DOCS", "false")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "3")

    settings = AppSettings.from_env()
    assert settings.is_production is True
    assert settings.cors_allowed_origins == ["https://researchiq.streamlit.app"]
    assert "*" not in settings.cors_allowed_origins
    assert settings.enable_api_docs is False


def test_security_headers_rate_limit_body_limit_stack_trace_hiding_and_safe_status(
    tmp_path: Path,
) -> None:
    embedder = _stub_embedder()
    store = VectorStore(persist_directory=tmp_path / "chroma")
    doc_manager = DocumentManager(
        processor=DocumentProcessor(),
        chunker=ChunkingService(),
        embedding_service=embedder,
        storage_dir=tmp_path / "processed",
        vector_store=store,
    )
    settings = AppSettings(
        app_env="production",
        is_production=True,
        host="0.0.0.0",
        port=8000,
        cors_allowed_origins=["https://researchiq.streamlit.app"],
        enable_api_docs=False,
        max_pdf_size_mb=1.0,
        max_files_per_upload=2,
        max_request_body_mb=1.0,
        rate_limit_per_minute=3,
        chunk_size_tokens=800,
        chunk_overlap_tokens=150,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        data_dir=tmp_path,
        processed_docs_dir=tmp_path / "processed",
        chroma_db_dir=tmp_path / "chroma",
        evaluation_storage_dir=tmp_path / "evaluations",
        auth_db_path=tmp_path / "auth.sqlite3",
        jobs_dir=tmp_path / "jobs",
        staging_dir=tmp_path / "staging",
        reports_dir=tmp_path / "reports",
        jwt_expiration_minutes=60,
        rag_top_k=5,
        rag_similarity_threshold=0.25,
        agent_max_revisions=2,
        log_level="INFO",
    )
    auth_service = AuthService(db_path=tmp_path / "auth.sqlite3", bcrypt_rounds=4)
    app = create_app(
        document_manager=doc_manager,
        vector_store=store,
        gemini_service=GeminiService(api_key="AIzaSySecretKeyNeverExpose1234567890"),
        auth_service=auth_service,
        settings=settings,
    )

    # Add a synthetic crashing route to verify global handler hides stack traces
    crash_router = APIRouter()

    @crash_router.get("/test-crash")
    def trigger_crash():
        raise RuntimeError("Sensitive internal SQL password=topsecret")

    app.include_router(crash_router)

    client = TestClient(app, raise_server_exceptions=False)

    # 1. Docs disabled when ENABLE_API_DOCS=false
    assert client.get("/docs").status_code == 404

    # 2. /system/status includes security headers and hides raw host paths & API keys
    status_resp = client.get("/system/status")
    assert status_resp.status_code == 200
    assert status_resp.headers["X-Content-Type-Options"] == "nosniff"
    assert status_resp.headers["X-Frame-Options"] == "DENY"
    assert status_resp.headers["Referrer-Policy"] == "no-referrer"
    assert "AIzaSySecretKeyNeverExpose" not in status_resp.text
    assert str(tmp_path) not in status_resp.text

    # 3. Unhandled crash hides raw traceback/details from end users
    crash_resp = client.get("/test-crash")
    assert crash_resp.status_code == 500
    assert "topsecret" not in crash_resp.text
    assert "Traceback" not in crash_resp.text
    assert "request_id" in crash_resp.json()

    # 4. Oversized Content-Length rejected with 413
    big_resp = client.post(
        "/documents/upload",
        headers={"Content-Length": str(5 * 1024 * 1024)},
        content=b"small",
    )
    assert big_resp.status_code == 413

    # 5. Rate limiter returns 429 once limit (3/min) is exceeded, while /health stays exempt
    assert client.get("/documents").status_code == 429
    assert client.get("/health").status_code == 200


def test_path_traversal_blocked_on_document_and_evaluation_ids(tmp_path: Path) -> None:
    embedder = _stub_embedder()
    store = VectorStore(persist_directory=tmp_path / "chroma")
    doc_manager = DocumentManager(
        embedding_service=embedder,
        storage_dir=tmp_path / "processed",
        vector_store=store,
    )
    auth_service = AuthService(db_path=tmp_path / "auth.sqlite3", bcrypt_rounds=4)
    job_manager = JobManager(
        document_manager=doc_manager,
        jobs_dir=tmp_path / "jobs",
        staging_dir=tmp_path / "staging",
    )
    app = create_app(
        document_manager=doc_manager,
        vector_store=store,
        auth_service=auth_service,
        job_manager=job_manager,
    )
    app.state.evaluation_runner = EvaluationRunner(
        document_manager=doc_manager,
        retrieval_service=app.state.retrieval_service,
        rag_service=app.state.rag_service,
        agent_orchestrator=app.state.agent_orchestrator,
        storage_dir=tmp_path / "evaluations",
    )
    client = TestClient(app)
    reg = client.post(
        "/auth/register",
        json={
            "username": "path_tester",
            "email": "path_tester@example.com",
            "password": "Password123!",
        },
    )
    assert reg.status_code == 201
    client.headers.update({"Authorization": f"Bearer {reg.json()['access_token']}"})

    assert client.get("/documents/..%2F..%2F.env").status_code == 404
    assert client.get("/evaluation/results/..%2F..%2F.env").status_code == 404


def test_restart_persistence_preserves_documents_and_chromadb_vectors(tmp_path: Path) -> None:
    """Simulate a full container restart by reopening DocumentManager & VectorStore on the same directory."""
    chroma_dir = tmp_path / "chroma_db"
    processed_dir = tmp_path / "processed"
    embedder = _stub_embedder()

    # Run 1: Upload and index a PDF
    store_1 = VectorStore(persist_directory=chroma_dir)
    mgr_1 = DocumentManager(
        embedding_service=embedder,
        storage_dir=processed_dir,
        vector_store=store_1,
    )
    pdf_bytes = _make_pdf("Persistent vector storage ensures documents survive container restarts.")
    summary = mgr_1.process_and_store("persistence_test.pdf", pdf_bytes)
    assert store_1.count() == 1

    # Run 2: Simulate container restart with fresh in-memory instances backed by the same volume paths
    store_2 = VectorStore(persist_directory=chroma_dir)
    mgr_2 = DocumentManager(
        embedding_service=embedder,
        storage_dir=processed_dir,
        vector_store=store_2,
    )
    retrieval_2 = RetrievalService(
        embedding_service=embedder,
        vector_store=store_2,
        document_manager=mgr_2,
        similarity_threshold=0.0,
    )

    listed = mgr_2.list_documents()
    assert listed.total_documents == 1
    assert listed.documents[0].document_id == summary.document_id
    assert store_2.count() == 1

    ret = retrieval_2.retrieve("container restarts")
    assert len(ret.chunks) == 1
    assert ret.chunks[0].document_name == "persistence_test.pdf"
    assert ret.chunks[0].page_number == 1

    # Delete persists across a 3rd restart
    mgr_2.delete_document(summary.document_id)
    store_3 = VectorStore(persist_directory=chroma_dir)
    mgr_3 = DocumentManager(
        embedding_service=embedder,
        storage_dir=processed_dir,
        vector_store=store_3,
    )
    assert mgr_3.list_documents().total_documents == 0
    assert store_3.count() == 0


def test_frontend_production_config_resolves_backend_url_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Development defaults cleanly to localhost
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("BACKEND_URL", raising=False)
    dev_cfg = get_frontend_config()
    assert dev_cfg.is_production is False
    assert dev_cfg.backend_url == "http://127.0.0.1:8000"
    assert dev_cfg.config_warning is None

    # Production with missing BACKEND_URL warns instead of silently using localhost
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("BACKEND_URL", raising=False)
    prod_missing = get_frontend_config()
    assert prod_missing.is_production is True
    assert prod_missing.backend_url == ""
    assert prod_missing.config_warning is not None

    # Production with deployed HTTPS URL succeeds cleanly
    monkeypatch.setenv("BACKEND_URL", "https://researchiq-api.onrender.com/")
    prod_ok = get_frontend_config()
    assert prod_ok.backend_url == "https://researchiq-api.onrender.com"
    assert prod_ok.config_warning is None


def test_docker_and_render_deployment_manifests_are_valid() -> None:
    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert "backend" in compose["services"]
    assert "frontend" in compose["services"]
    assert compose["services"]["backend"]["restart"] == "unless-stopped"
    assert compose["services"]["frontend"]["restart"] == "unless-stopped"
    assert "healthcheck" in compose["services"]["backend"]
    assert "healthcheck" in compose["services"]["frontend"]
    assert "researchiq_data" in compose["volumes"]

    render = yaml.safe_load((PROJECT_ROOT / "render.yaml").read_text(encoding="utf-8"))
    svc = render["services"][0]
    assert svc["dockerfilePath"] == "./Dockerfile.backend"
    assert svc["healthCheckPath"] == "/health"
    assert svc["disk"]["mountPath"] == "/app/data"

    backend_df = (PROJECT_ROOT / "Dockerfile.backend").read_text(encoding="utf-8")
    frontend_df = (PROJECT_ROOT / "Dockerfile.frontend").read_text(encoding="utf-8")
    assert "USER appuser" in backend_df
    assert "HEALTHCHECK" in backend_df
    assert "USER appuser" in frontend_df
    assert "HEALTHCHECK" in frontend_df
