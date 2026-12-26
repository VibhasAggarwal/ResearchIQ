"""End-to-end FastAPI tests for Phase 3 RAG endpoints, ChromaDB sync, history, and status."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import numpy as np
import pymupdf as fitz

from backend.main import create_app
from backend.services.auth_service import AuthService
from backend.services.chunking_service import ChunkingService
from backend.services.conversation_manager import ConversationManager
from backend.services.document_manager import DocumentManager
from backend.services.document_processor import DocumentProcessor
from backend.services.embedding_service import EmbeddingService
from backend.services.gemini_service import GeminiService
from backend.services.job_manager import JobManager
from backend.services.rag_service import RAGService
from backend.services.retrieval_service import RetrievalService
from backend.services.vector_store import VectorStore


class TopicStubModel:
    """Deterministic 384-d semantic embedder separating two research domains cleanly."""

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, sentences: list[str], **kwargs) -> np.ndarray:
        rows = []
        for s in sentences:
            low = s.lower()
            v = np.zeros(384, dtype=np.float32)
            if any(k in low for k in ("transformer", "attention", "scaling")):
                v[0] = 1.0
            elif any(k in low for k in ("solar", "photovoltaic", "perovskite")):
                v[1] = 1.0
            elif any(k in low for k in ("pasta", "cooking", "tomato")):
                v[2] = 1.0
            else:
                v[3] = 1.0
            rows.append(v)
        return np.stack(rows)


def make_pdf_bytes(pages_text: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_textbox(fitz.Rect(45, 45, 550, 780), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def _build_rag_test_client(
    tmp_path: Path,
    gemini_configured: bool = True,
) -> tuple[TestClient, MagicMock | None]:
    embedder = EmbeddingService(model=TopicStubModel())
    vector_store = VectorStore(persist_directory=tmp_path / "chroma_db")
    doc_manager = DocumentManager(
        processor=DocumentProcessor(),
        chunker=ChunkingService(chunk_size=120, chunk_overlap=20),
        embedding_service=embedder,
        storage_dir=tmp_path / "processed",
        vector_store=vector_store,
    )
    retrieval_service = RetrievalService(
        embedding_service=embedder,
        vector_store=vector_store,
        document_manager=doc_manager,
        similarity_threshold=0.5,
    )

    mock_client: MagicMock | None = None
    if gemini_configured:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(
            text="The paper explains that transformer scaling laws depend on compute and dataset size.",
            usage_metadata=SimpleNamespace(prompt_token_count=180, candidates_token_count=32),
        )
        gemini_service = GeminiService(model_name="gemini-2.5-flash", client=mock_client)
    else:
        gemini_service = GeminiService(api_key="", model_name="gemini-2.5-flash")

    conv_manager = ConversationManager()
    rag_service = RAGService(
        retrieval_service=retrieval_service,
        gemini_service=gemini_service,
        conversation_manager=conv_manager,
    )
    auth_service = AuthService(db_path=tmp_path / "auth.sqlite3", bcrypt_rounds=4)
    job_manager = JobManager(
        document_manager=doc_manager,
        jobs_dir=tmp_path / "jobs",
        staging_dir=tmp_path / "staging",
    )
    app = create_app(
        document_manager=doc_manager,
        vector_store=vector_store,
        gemini_service=gemini_service,
        conversation_manager=conv_manager,
        retrieval_service=retrieval_service,
        rag_service=rag_service,
        auth_service=auth_service,
        job_manager=job_manager,
    )
    client = TestClient(app)
    reg = client.post(
        "/auth/register",
        json={
            "username": "rag_tester",
            "email": "rag_tester@example.com",
            "password": "Password123!",
        },
    )
    assert reg.status_code == 201
    client.headers.update({"Authorization": f"Bearer {reg.json()['access_token']}"})
    return client, mock_client


def test_full_rag_lifecycle_upload_retrieve_ask_history_and_delete(tmp_path: Path) -> None:
    client, mock_gemini = _build_rag_test_client(tmp_path, gemini_configured=True)

    pdf_ai = make_pdf_bytes(
        [
            "Introduction to neural architectures.",
            "Transformer attention mechanisms follow predictable scaling laws with compute.",
        ]
    )
    pdf_solar = make_pdf_bytes(
        [
            "Perovskite solar cells achieve high photovoltaic efficiency in laboratory tests.",
        ]
    )

    # 1. Upload two distinct PDFs
    up = client.post(
        "/documents/upload",
        files=[
            ("files", ("Transformer_Scaling.pdf", pdf_ai, "application/pdf")),
            ("files", ("Solar_Cells.pdf", pdf_solar, "application/pdf")),
        ],
    )
    assert up.status_code == 201
    docs = {d["filename"]: d["document_id"] for d in up.json()["documents"]}
    ai_doc_id = docs["Transformer_Scaling.pdf"]
    solar_doc_id = docs["Solar_Cells.pdf"]

    # 2. Check /rag/status reports ChromaDB chunks, embeddings, and Gemini ready
    status_resp = client.get("/rag/status")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["status"] == "ready"
    assert status_data["total_documents"] == 2
    assert status_data["chromadb"]["total_indexed_chunks"] == 3
    assert status_data["gemini"]["configured"] is True

    # 3. POST /chat/retrieve (retrieval only, no LLM call)
    ret_resp = client.post(
        "/chat/retrieve",
        json={"question": "What do transformer scaling laws say?", "top_k": 5},
    )
    assert ret_resp.status_code == 200
    ret_data = ret_resp.json()
    assert len(ret_data["retrieved_chunks"]) == 1
    assert ret_data["retrieved_chunks"][0]["document_name"] == "Transformer_Scaling.pdf"
    assert ret_data["retrieved_chunks"][0]["page_number"] == 2
    assert mock_gemini is not None and mock_gemini.models.generate_content.call_count == 0

    # Document-filtered retrieval targeting Solar_Cells.pdf for a transformer question returns 0 relevant chunks
    filtered_ret = client.post(
        "/chat/retrieve",
        json={
            "question": "What do transformer scaling laws say?",
            "document_id": solar_doc_id,
            "top_k": 5,
        },
    )
    assert filtered_ret.status_code == 200
    assert filtered_ret.json()["retrieved_chunks"] == []

    # 4. POST /chat/ask returns grounded answer + verified citations
    ask_resp = client.post(
        "/chat/ask",
        json={
            "question": "How do transformer attention scaling laws behave?",
            "session_id": "sess-1",
            "top_k": 5,
        },
    )
    assert ask_resp.status_code == 200
    ask_data = ask_resp.json()
    assert ask_data["insufficient_context"] is False
    assert "scaling laws" in ask_data["answer"].lower()
    assert len(ask_data["sources"]) == 1
    assert ask_data["sources"][0]["citation_label"] == "Transformer_Scaling.pdf – Page 2"
    assert ask_data["processing_info"]["model_name"] == "gemini-2.5-flash"

    # 5. Unsupported question returns insufficient context without calling Gemini
    prev_calls = mock_gemini.models.generate_content.call_count
    unsup_resp = client.post(
        "/chat/ask",
        json={
            "question": "How do I cook tomato pasta?",
            "session_id": "sess-1",
        },
    )
    assert unsup_resp.status_code == 200
    assert unsup_resp.json()["insufficient_context"] is True
    assert unsup_resp.json()["sources"] == []
    assert mock_gemini.models.generate_content.call_count == prev_calls

    # 6. History endpoints and session isolation
    hist_1 = client.get("/chat/history", params={"session_id": "sess-1"})
    assert hist_1.status_code == 200
    assert hist_1.json()["total_messages"] == 4

    hist_2 = client.get("/chat/history", params={"session_id": "sess-2"})
    assert hist_2.status_code == 200
    assert hist_2.json()["total_messages"] == 0

    clear_1 = client.delete("/chat/history", params={"session_id": "sess-1"})
    assert clear_1.status_code == 200
    assert clear_1.json()["cleared_messages"] == 4
    assert client.get("/chat/history", params={"session_id": "sess-1"}).json()["total_messages"] == 0

    # 7. Delete Transformer_Scaling.pdf and confirm it is removed from ChromaDB retrieval
    del_resp = client.delete(f"/documents/{ai_doc_id}")
    assert del_resp.status_code == 200

    after_del_ret = client.post(
        "/chat/retrieve",
        json={"question": "What do transformer scaling laws say?", "top_k": 5},
    )
    assert after_del_ret.status_code == 200
    assert after_del_ret.json()["retrieved_chunks"] == []


def test_chat_api_error_cases_missing_doc_and_unconfigured_gemini(tmp_path: Path) -> None:
    client, _ = _build_rag_test_client(tmp_path, gemini_configured=False)

    # /rag/status reports degraded when GEMINI_API_KEY is missing
    rag_status = client.get("/rag/status").json()
    assert rag_status["status"] == "degraded"
    assert rag_status["gemini"]["configured"] is False

    # Unknown document_id returns 404
    missing_doc = client.post(
        "/chat/retrieve",
        json={"question": "Test question", "document_id": "nonexistent-id"},
    )
    assert missing_doc.status_code == 404

    # Upload a PDF, then ask a matching question without GEMINI_API_KEY -> 503 Service Unavailable
    pdf_bytes = make_pdf_bytes(["Transformer attention models scale smoothly with data."])
    assert (
        client.post(
            "/documents/upload",
            files=[("files", ("paper.pdf", pdf_bytes, "application/pdf"))],
        ).status_code
        == 201
    )

    no_key_resp = client.post(
        "/chat/ask",
        json={"question": "How do transformer models scale?"},
    )
    assert no_key_resp.status_code == 503
    assert "GEMINI_API_KEY" in no_key_resp.json()["detail"]
