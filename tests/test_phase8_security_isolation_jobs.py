"""Phase 8 automated tests: JWT auth, multi-user data isolation, background jobs, storage reliability, caching, and telemetry."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import jwt
import numpy as np
import pymupdf as fitz

from backend.agents.analysis_agent import AnalysisAgent
from backend.agents.orchestrator import AgentOrchestrator
from backend.agents.research_agent import ResearchAgent
from backend.agents.verification_agent import VerificationAgent
from backend.core.logging_config import redact_sensitive_text
from backend.evaluation.evaluator import EvaluationRunner
from backend.main import create_app
from backend.services.auth_service import AuthService
from backend.services.chunking_service import ChunkingService
from backend.services.conversation_manager import ConversationManager
from backend.services.document_manager import DocumentManager
from backend.services.document_processor import DocumentProcessor
from backend.services.embedding_service import EmbeddingService
from backend.services.gemini_service import GeminiService
from backend.services.job_manager import JobManager
from backend.services.metrics_service import MetricsCollector
from backend.services.rag_service import RAGService
from backend.services.report_service import ReportService
from backend.services.retrieval_service import RetrievalService
from backend.services.vector_store import VectorStore, VectorStoreError


class SemanticStubEmbedder:
    """Deterministic 384-d embedder for fast isolated Phase 8 tests."""

    def __init__(self) -> None:
        self.encode_calls = 0

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, sentences: list[str], **kwargs) -> np.ndarray:
        self.encode_calls += 1
        rows = []
        for s in sentences:
            low = s.lower()
            v = np.zeros(384, dtype=np.float32)
            if any(k in low for k in ("quantum", "qubit", "entanglement")):
                v[0] = 1.0
            elif any(k in low for k in ("genomics", "crispr", "sequence")):
                v[1] = 1.0
            else:
                v[2] = 1.0
            rows.append(v)
        return np.stack(rows)


def _make_pdf(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        rc = page.insert_textbox(fitz.Rect(45, 45, 550, 780), text, fontsize=10)
        assert rc >= 0
    data = doc.tobytes()
    doc.close()
    return data


def _build_full_stack(
    tmp_path: Path,
    gemini_responses: list[str] | None = None,
    jwt_secret: str = "phase8-test-secret-key-at-least-32-bytes-long",
):
    stub = SemanticStubEmbedder()
    embedder = EmbeddingService(model=stub)
    metrics = MetricsCollector()
    store = VectorStore(persist_directory=tmp_path / "chroma_db")
    doc_manager = DocumentManager(
        processor=DocumentProcessor(),
        chunker=ChunkingService(chunk_size=120, chunk_overlap=20),
        embedding_service=embedder,
        storage_dir=tmp_path / "processed",
        vector_store=store,
        metrics_collector=metrics,
    )
    job_manager = JobManager(
        document_manager=doc_manager,
        jobs_dir=tmp_path / "jobs",
        staging_dir=tmp_path / "staging",
    )
    retrieval = RetrievalService(
        embedding_service=embedder,
        vector_store=store,
        document_manager=doc_manager,
        similarity_threshold=0.5,
        metrics_collector=metrics,
    )
    conv = ConversationManager()

    mock_client = MagicMock()
    if gemini_responses is not None:
        mock_client.models.generate_content.side_effect = [
            SimpleNamespace(
                text=txt,
                usage_metadata=SimpleNamespace(prompt_token_count=90, candidates_token_count=35),
            )
            for txt in gemini_responses
        ]
    else:
        mock_client.models.generate_content.return_value = SimpleNamespace(
            text="Grounded quantum answer from uploaded research.",
            usage_metadata=SimpleNamespace(prompt_token_count=90, candidates_token_count=35),
        )

    gemini = GeminiService(
        model_name="gemini-3.5-flash-lite",
        max_retries=0,
        client=mock_client,
        metrics_collector=metrics,
    )
    rag = RAGService(retrieval, gemini, conv)
    orchestrator = AgentOrchestrator(
        research_agent=ResearchAgent(retrieval, doc_manager),
        analysis_agent=AnalysisAgent(gemini),
        verification_agent=VerificationAgent(gemini),
        conversation_manager=conv,
        max_revisions=2,
        metrics_collector=metrics,
    )
    evaluator = EvaluationRunner(
        document_manager=doc_manager,
        retrieval_service=retrieval,
        rag_service=rag,
        agent_orchestrator=orchestrator,
        storage_dir=tmp_path / "evaluations",
    )
    report_service = ReportService(
        orchestrator=orchestrator,
        document_manager=doc_manager,
        storage_dir=tmp_path / "reports",
    )
    auth_service = AuthService(
        db_path=tmp_path / "auth.sqlite3",
        jwt_secret=jwt_secret,
        token_expiration_minutes=60,
        bcrypt_rounds=4,
    )

    app = create_app(
        document_manager=doc_manager,
        vector_store=store,
        gemini_service=gemini,
        conversation_manager=conv,
        retrieval_service=retrieval,
        rag_service=rag,
        agent_orchestrator=orchestrator,
        evaluation_runner=evaluator,
        auth_service=auth_service,
        job_manager=job_manager,
        metrics_collector=metrics,
        report_service=report_service,
    )
    return {
        "client": TestClient(app),
        "auth": auth_service,
        "docs": doc_manager,
        "store": store,
        "jobs": job_manager,
        "reports": report_service,
        "retrieval": retrieval,
        "metrics": metrics,
        "stub_embedder": stub,
    }


def _register_user(client: TestClient, username: str, email: str, password: str = "StrongPass123!") -> tuple[dict, dict]:
    resp = client.post(
        "/auth/register",
        json={"username": username, "email": email, "password": password},
    )
    assert resp.status_code == 201, resp.text
    payload = resp.json()
    return payload, {"Authorization": f"Bearer {payload['access_token']}"}


# ---------------------------------------------------------------------------
# 1. Authentication & Protected Endpoints
# ---------------------------------------------------------------------------


def test_authentication_lifecycle_bcrypt_jwt_expiration_logout_and_protected_routes(tmp_path: Path) -> None:
    stack = _build_full_stack(tmp_path)
    client: TestClient = stack["client"]
    auth: AuthService = stack["auth"]

    # Protected endpoints must reject unauthenticated callers with 401
    protected_calls = [
        ("GET", "/auth/me"),
        ("GET", "/documents"),
        ("GET", "/documents/jobs"),
        ("GET", "/rag/status"),
        ("GET", "/chat/history"),
        ("GET", "/reports"),
        ("GET", "/evaluation/results"),
        ("GET", "/system/metrics"),
    ]
    for method, path in protected_calls:
        resp = client.request(method, path)
        assert resp.status_code == 401, f"{method} {path} returned {resp.status_code}"

    # Register succeeds and stores a bcrypt hash (never plaintext password)
    reg_data, headers = _register_user(client, "alice", "alice@example.com", "TopSecretPass99!")
    assert reg_data["user"]["username"] == "alice"

    with sqlite3.connect(tmp_path / "auth.sqlite3") as conn:
        row = conn.execute("SELECT password_hash FROM users WHERE username = 'alice'").fetchone()
        assert row is not None
        assert "TopSecretPass99!" not in row[0]
        assert row[0].startswith("$2b$") or row[0].startswith("$2a$")

    # Duplicate registration fails with 409
    dup = client.post(
        "/auth/register",
        json={"username": "alice", "email": "alice2@example.com", "password": "StrongPass123!"},
    )
    assert dup.status_code == 409

    # Login by username and by email both work
    login_user = client.post("/auth/login", json={"identifier": "alice", "password": "TopSecretPass99!"})
    assert login_user.status_code == 200
    login_email = client.post(
        "/auth/login",
        json={"identifier": "alice@example.com", "password": "TopSecretPass99!"},
    )
    assert login_email.status_code == 200

    # Invalid credentials rejected with 401
    bad_pw = client.post("/auth/login", json={"identifier": "alice", "password": "WrongPassword!"})
    assert bad_pw.status_code == 401

    # /auth/me returns profile with valid token
    me = client.get("/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["username"] == "alice"

    # Expired JWT token rejected with 401
    expired_payload = {
        "sub": reg_data["user"]["user_id"],
        "username": "alice",
        "jti": "expired-jti-1",
        "iat": int((datetime.now(timezone.utc) - timedelta(hours=2)).timestamp()),
        "exp": int((datetime.now(timezone.utc) - timedelta(hours=1)).timestamp()),
    }
    expired_token = jwt.encode(expired_payload, auth._jwt_secret, algorithm="HS256")
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {expired_token}"}).status_code == 401

    # Logout revokes token server-side so reuse immediately fails with 401
    out = client.post("/auth/logout", headers=headers)
    assert out.status_code == 200
    assert out.json()["logged_out"] is True
    assert client.get("/auth/me", headers=headers).status_code == 401
    assert client.get("/documents", headers=headers).status_code == 401


def test_logging_redacts_jwt_and_passwords() -> None:
    sample = (
        "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ1MSJ9.sig123 "
        "password=MyRealPassword99! access_token=tok_secret_value"
    )
    cleaned = redact_sensitive_text(sample)
    assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in cleaned
    assert "MyRealPassword99!" not in cleaned
    assert "tok_secret_value" not in cleaned


# ---------------------------------------------------------------------------
# 2. Multi-User Data Isolation (Documents, Vectors, Chat, Reports, Evals, Jobs)
# ---------------------------------------------------------------------------


def test_strict_multi_user_isolation_across_all_resources(tmp_path: Path) -> None:
    analysis_json = json.dumps(
        {
            "main_answer": "Quantum entanglement enables teleportation [Quantum_Paper.pdf – Page 1].",
            "key_findings": ["Entanglement supports quantum teleportation."],
            "supporting_evidence_refs": ["Quantum_Paper.pdf – Page 1"],
            "contradictions": [],
            "uncertainties": [],
        }
    )
    verify_json = json.dumps(
        {
            "verification_status": "verified",
            "supported_claims": ["Entanglement enables teleportation."],
            "unsupported_claims": [],
            "misleading_interpretations": [],
            "suggested_corrections": [],
            "explanation": "Verified against page 1.",
        }
    )
    stack = _build_full_stack(
        tmp_path,
        gemini_responses=[
            "Quantum entanglement enables teleportation.",  # /chat/ask
            analysis_json,  # /reports/generate (Analysis)
            verify_json,  # /reports/generate (Verification)
        ],
    )
    client: TestClient = stack["client"]

    _, alice_headers = _register_user(client, "alice", "alice@lab.org")
    _, bob_headers = _register_user(client, "bob", "bob@lab.org")

    quantum_pdf = _make_pdf(["Quantum entanglement enables quantum teleportation across qubits."])
    genomics_pdf = _make_pdf(["CRISPR genomics sequence editing improves target specificity."])

    # Alice uploads Quantum_Paper.pdf
    up_a = client.post(
        "/documents/upload",
        headers=alice_headers,
        files=[("files", ("Quantum_Paper.pdf", quantum_pdf, "application/pdf"))],
    )
    assert up_a.status_code == 201
    alice_doc_id = up_a.json()["documents"][0]["document_id"]

    # Bob can independently upload the EXACT same PDF bytes without cross-user duplicate leak,
    # OR upload his own Genomics_Paper.pdf — here Bob uploads Genomics_Paper.pdf first.
    up_b = client.post(
        "/documents/upload",
        headers=bob_headers,
        files=[("files", ("Genomics_Paper.pdf", genomics_pdf, "application/pdf"))],
    )
    assert up_b.status_code == 201
    bob_doc_id = up_b.json()["documents"][0]["document_id"]

    # Document listing isolation
    assert [d["document_id"] for d in client.get("/documents", headers=alice_headers).json()["documents"]] == [alice_doc_id]
    assert [d["document_id"] for d in client.get("/documents", headers=bob_headers).json()["documents"]] == [bob_doc_id]

    # Cross-user document detail, chunks, and delete MUST return 404
    assert client.get(f"/documents/{alice_doc_id}", headers=bob_headers).status_code == 404
    assert client.get(f"/documents/{alice_doc_id}/chunks", headers=bob_headers).status_code == 404
    assert client.delete(f"/documents/{alice_doc_id}", headers=bob_headers).status_code == 404
    # Confirm Alice's document is untouched
    assert client.get(f"/documents/{alice_doc_id}", headers=alice_headers).status_code == 200

    # ChromaDB vector retrieval isolation: Bob searching for "quantum entanglement" gets ZERO chunks!
    bob_ret = client.post(
        "/chat/retrieve",
        headers=bob_headers,
        json={"question": "What does quantum entanglement enable?", "top_k": 5},
    )
    assert bob_ret.status_code == 200
    assert bob_ret.json()["retrieved_chunks"] == []

    # Alice searching for "quantum entanglement" gets her own chunk
    alice_ask = client.post(
        "/chat/ask",
        headers=alice_headers,
        json={"question": "What does quantum entanglement enable?", "session_id": "shared"},
    )
    assert alice_ask.status_code == 200
    assert alice_ask.json()["insufficient_context"] is False

    # Conversation history isolation even with identical session_id="shared"
    assert client.get("/chat/history", params={"session_id": "shared"}, headers=alice_headers).json()["total_messages"] == 2
    assert client.get("/chat/history", params={"session_id": "shared"}, headers=bob_headers).json()["total_messages"] == 0
    # Bob clearing session_id="shared" must NOT delete Alice's messages
    client.delete("/chat/history", params={"session_id": "shared"}, headers=bob_headers)
    assert client.get("/chat/history", params={"session_id": "shared"}, headers=alice_headers).json()["total_messages"] == 2

    # Research report isolation
    rep_a = client.post(
        "/reports/generate",
        headers=alice_headers,
        json={"title": "Alice Quantum Report", "topic": "Explain quantum entanglement"},
    )
    assert rep_a.status_code == 201, rep_a.text
    report_id = rep_a.json()["report_id"]

    assert client.get("/reports", headers=alice_headers).json()["total_reports"] == 1
    assert client.get("/reports", headers=bob_headers).json()["total_reports"] == 0
    assert client.get(f"/reports/{report_id}", headers=bob_headers).status_code == 404
    assert client.delete(f"/reports/{report_id}", headers=bob_headers).status_code == 404

    # Evaluation run isolation
    eval_a = client.post(
        "/evaluation/run",
        headers=alice_headers,
        json={"mode": "retrieval_only", "top_k": 5},
    )
    assert eval_a.status_code == 201
    run_id = eval_a.json()["run_id"]

    assert client.get("/evaluation/results", headers=alice_headers).json()["total_runs"] == 1
    assert client.get("/evaluation/results", headers=bob_headers).json()["total_runs"] == 0
    assert client.get(f"/evaluation/results/{run_id}", headers=bob_headers).status_code == 404


# ---------------------------------------------------------------------------
# 3. Background PDF Processing (Success, Duplicate Prevention, Failure & Retry)
# ---------------------------------------------------------------------------


def test_background_pdf_processing_success_duplicate_failure_and_retry(tmp_path: Path) -> None:
    stack = _build_full_stack(tmp_path)
    client: TestClient = stack["client"]
    store: VectorStore = stack["store"]

    _, alice_headers = _register_user(client, "alice", "alice@bg.org")
    _, bob_headers = _register_user(client, "bob", "bob@bg.org")

    valid_pdf = _make_pdf(["Quantum qubits maintain coherence in superconducting loops."])

    # 1. Async upload succeeds (FastAPI TestClient executes BackgroundTasks before returning)
    async_resp = client.post(
        "/documents/upload-async",
        headers=alice_headers,
        files=[("files", ("quantum_bg.pdf", valid_pdf, "application/pdf"))],
    )
    assert async_resp.status_code == 202
    job_id = async_resp.json()["jobs"][0]["job_id"]

    # Job status reaches completed with 100% progress and document_id populated
    job_status = client.get(f"/documents/jobs/{job_id}", headers=alice_headers)
    assert job_status.status_code == 200
    job_data = job_status.json()
    assert job_data["status"] == "completed"
    assert job_data["progress_percent"] == 100
    assert job_data["document_id"] is not None
    # Staged PDF cleaned up after completion
    assert list((tmp_path / "staging").glob("*.pdf")) == []

    # Cross-user job access denied
    assert client.get(f"/documents/jobs/{job_id}", headers=bob_headers).status_code == 404
    assert client.get("/documents/jobs", headers=bob_headers).json()["total_jobs"] == 0

    # 2. Duplicate job prevention returns 409
    dup_resp = client.post(
        "/documents/upload-async",
        headers=alice_headers,
        files=[("files", ("quantum_bg_dup.pdf", valid_pdf, "application/pdf"))],
    )
    assert dup_resp.status_code == 409

    # 3. Corrupted PDF fails cleanly in background job
    bad_resp = client.post(
        "/documents/upload-async",
        headers=alice_headers,
        files=[("files", ("corrupt.pdf", b"not-valid-pdf-bytes", "application/pdf"))],
    )
    assert bad_resp.status_code == 202
    bad_job_id = bad_resp.json()["jobs"][0]["job_id"]
    bad_job = client.get(f"/documents/jobs/{bad_job_id}", headers=alice_headers).json()
    assert bad_job["status"] == "failed"
    assert "corrupted" in (bad_job["error"] or "").lower()

    # 4. Transient storage failure -> job fails -> retry succeeds once failure clears!
    retry_pdf = _make_pdf(["CRISPR Cas12a enables precise sequence cleavage in eukaryotic cells."])
    orig_add_chunks = store.add_chunks
    store.add_chunks = MagicMock(side_effect=VectorStoreError("Transient Chroma lock"))  # type: ignore[method-assign]

    transient_resp = client.post(
        "/documents/upload-async",
        headers=alice_headers,
        files=[("files", ("retryable.pdf", retry_pdf, "application/pdf"))],
    )
    assert transient_resp.status_code == 202
    retry_job_id = transient_resp.json()["jobs"][0]["job_id"]
    failed_state = client.get(f"/documents/jobs/{retry_job_id}", headers=alice_headers).json()
    assert failed_state["status"] == "failed"
    assert failed_state["retry_count"] == 0

    # Restore VectorStore and trigger retry endpoint
    store.add_chunks = orig_add_chunks  # type: ignore[method-assign]
    retry_resp = client.post(f"/documents/jobs/{retry_job_id}/retry", headers=alice_headers)
    assert retry_resp.status_code == 202

    retried_state = client.get(f"/documents/jobs/{retry_job_id}", headers=alice_headers).json()
    assert retried_state["status"] == "completed"
    assert retried_state["retry_count"] == 1
    assert retried_state["document_id"] is not None


# ---------------------------------------------------------------------------
# 4. Storage Consistency, Rollback, Caching, Pagination, Metrics & Restart Persistence
# ---------------------------------------------------------------------------


def test_partial_failure_rollback_and_orphan_reconciliation(tmp_path: Path) -> None:
    embedder = EmbeddingService(model=SemanticStubEmbedder())
    store = VectorStore(persist_directory=tmp_path / "chroma_db")
    mgr = DocumentManager(
        processor=DocumentProcessor(),
        chunker=ChunkingService(chunk_size=120, chunk_overlap=20),
        embedding_service=embedder,
        storage_dir=tmp_path / "processed",
        vector_store=store,
    )

    # Simulate disk write failure after ChromaDB insertion -> must roll back ChromaDB vectors!
    pdf_bytes = _make_pdf(["Quantum rollback test content."])
    orig_persist = mgr._persist_record
    mgr._persist_record = MagicMock(side_effect=OSError("Disk full"))  # type: ignore[method-assign]

    try:
        mgr.process_and_store("fail_disk.pdf", pdf_bytes, user_id="u1")
        assert False, "Expected OSError"
    except OSError:
        pass

    assert store.count() == 0  # Rolled back cleanly with zero orphaned vectors!
    assert mgr.list_documents(user_id="u1").total_documents == 0

    # Restore persistence, store a valid doc, then inject an orphan vector + stray .tmp file
    mgr._persist_record = orig_persist  # type: ignore[method-assign]
    mgr.process_and_store("valid.pdf", pdf_bytes, user_id="u1")
    assert store.count() == 1

    store.add_chunks(
        [
            {
                "chunk_id": "orphan_doc_p1_c0",
                "document_id": "orphan_doc",
                "document_name": "ghost.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "total_chunks": 1,
                "text": "Orphaned chunk text",
            }
        ],
        [[0.1] * 384],
        user_id="u1",
    )
    stray_tmp = tmp_path / "processed" / "aborted.json.tmp"
    stray_tmp.write_text("partial", encoding="utf-8")
    assert store.count() == 2

    reconciled = mgr.reconcile_storage()
    assert reconciled["pruned_orphan_documents"] == 1
    assert reconciled["cleaned_temp_files"] == 1
    assert store.count() == 1
    assert not stray_tmp.exists()


def test_query_cache_pagination_metrics_and_full_restart_persistence(tmp_path: Path) -> None:
    stack = _build_full_stack(tmp_path)
    client: TestClient = stack["client"]
    stub: SemanticStubEmbedder = stack["stub_embedder"]

    alice_reg, alice_headers = _register_user(client, "alice", "alice@persist.org")
    _, bob_headers = _register_user(client, "bob", "bob@persist.org")

    # Upload 3 documents for Alice to test pagination
    for i in range(3):
        pdf = _make_pdf([f"Quantum entanglement study number {i} measuring qubit fidelity."])
        res = client.post(
            "/documents/upload",
            headers=alice_headers,
            files=[("files", (f"quantum_{i}.pdf", pdf, "application/pdf"))],
        )
        assert res.status_code == 201

    page1 = client.get("/documents", params={"limit": 2, "offset": 0}, headers=alice_headers).json()
    assert len(page1["documents"]) == 2
    assert page1["total_documents"] == 3
    assert page1["has_more"] is True

    page2 = client.get("/documents", params={"limit": 2, "offset": 2}, headers=alice_headers).json()
    assert len(page2["documents"]) == 1
    assert page2["has_more"] is False

    # Repeated retrieval hits query-embedding LRU cache (no extra encode() call!)
    encode_before = stub.encode_calls
    r1 = client.post("/chat/retrieve", headers=alice_headers, json={"question": "How is qubit fidelity measured?"})
    assert r1.status_code == 200
    assert stub.encode_calls == encode_before + 1

    r2 = client.post("/chat/retrieve", headers=alice_headers, json={"question": "How is qubit fidelity measured?"})
    assert r2.status_code == 200
    assert stub.encode_calls == encode_before + 1  # Cache hit!

    # Telemetry endpoint reports real live counters
    metrics_resp = client.get("/system/metrics", headers=alice_headers)
    assert metrics_resp.status_code == 200
    m = metrics_resp.json()
    assert m["api"]["total_requests"] >= 6
    assert m["documents"]["processed_success"] == 3
    assert m["retrieval"]["query_cache_hits"] >= 1
    assert m["retrieval"]["total_queries"] >= 2

    # Simulate FULL APPLICATION RESTART against the same tmp_path storage
    stack_restarted = _build_full_stack(tmp_path)
    client2: TestClient = stack_restarted["client"]

    # Existing user can log back in and still sees all 3 documents & ChromaDB search results
    login_resp = client2.post("/auth/login", json={"identifier": "alice", "password": "StrongPass123!"})
    assert login_resp.status_code == 200
    fresh_headers = {"Authorization": f"Bearer {login_resp.json()['access_token']}"}

    assert client2.get("/documents", headers=fresh_headers).json()["total_documents"] == 3
    ret_after_restart = client2.post(
        "/chat/retrieve",
        headers=fresh_headers,
        json={"question": "How is qubit fidelity measured?"},
    )
    assert ret_after_restart.status_code == 200
    assert len(ret_after_restart.json()["retrieved_chunks"]) == 3

    # Bob still sees 0 documents and 0 retrieval results after restart
    login_bob = client2.post("/auth/login", json={"identifier": "bob", "password": "StrongPass123!"})
    assert login_bob.status_code == 200
    bob_fresh = {"Authorization": f"Bearer {login_bob.json()['access_token']}"}
    assert client2.get("/documents", headers=bob_fresh).json()["total_documents"] == 0
    assert (
        client2.post(
            "/chat/retrieve",
            headers=bob_fresh,
            json={"question": "How is qubit fidelity measured?"},
        ).json()["retrieved_chunks"]
        == []
    )
