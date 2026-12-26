"""FastAPI integration tests for POST /agents/execute and Standard RAG compatibility."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import numpy as np
import pymupdf as fitz

from backend.agents.analysis_agent import AnalysisAgent
from backend.agents.orchestrator import AgentOrchestrator
from backend.agents.research_agent import ResearchAgent
from backend.agents.verification_agent import VerificationAgent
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
from backend.services.report_service import ReportService
from backend.services.retrieval_service import RetrievalService
from backend.services.vector_store import VectorStore


class DualTopicStubModel:
    """Deterministic 384-d embedder for multi-agent FastAPI integration tests."""

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, sentences: list[str], **kwargs) -> np.ndarray:
        rows = []
        for s in sentences:
            low = s.lower()
            v = np.zeros(384, dtype=np.float32)
            if "compare" in low:
                v[0] = 0.7071
                v[1] = 0.7071
            elif any(k in low for k in ("transformer", "attention", "scaling")):
                v[0] = 1.0
            elif any(k in low for k in ("solar", "perovskite", "photovoltaic")):
                v[1] = 1.0
            elif any(k in low for k in ("croissant", "baking", "recipe")):
                v[2] = 1.0
            else:
                v[3] = 1.0
            rows.append(v)
        return np.stack(rows)


def make_pdf_bytes(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(45, 45, 550, 780), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def _build_client(
    tmp_path: Path,
    gemini_responses: list[str] | None = None,
    gemini_configured: bool = True,
) -> tuple[TestClient, MagicMock | None]:
    embedder = EmbeddingService(model=DualTopicStubModel())
    store = VectorStore(persist_directory=tmp_path / "chroma_db")
    doc_manager = DocumentManager(
        processor=DocumentProcessor(),
        chunker=ChunkingService(chunk_size=120, chunk_overlap=20),
        embedding_service=embedder,
        storage_dir=tmp_path / "processed",
        vector_store=store,
    )
    retrieval = RetrievalService(
        embedding_service=embedder,
        vector_store=store,
        document_manager=doc_manager,
        similarity_threshold=0.5,
    )
    conv_manager = ConversationManager()

    mock_client: MagicMock | None = None
    if gemini_configured:
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            SimpleNamespace(
                text=txt,
                usage_metadata=SimpleNamespace(prompt_token_count=120, candidates_token_count=55),
            )
            for txt in (gemini_responses or [])
        ]
        gemini_service = GeminiService(model_name="gemini-2.5-flash", client=mock_client)
    else:
        gemini_service = GeminiService(api_key="", model_name="gemini-2.5-flash")

    rag_service = RAGService(
        retrieval_service=retrieval,
        gemini_service=gemini_service,
        conversation_manager=conv_manager,
    )
    orchestrator = AgentOrchestrator(
        research_agent=ResearchAgent(retrieval, doc_manager),
        analysis_agent=AnalysisAgent(gemini_service),
        verification_agent=VerificationAgent(gemini_service),
        conversation_manager=conv_manager,
        max_revisions=2,
    )
    auth_service = AuthService(db_path=tmp_path / "auth.sqlite3", bcrypt_rounds=4)
    job_manager = JobManager(
        document_manager=doc_manager,
        jobs_dir=tmp_path / "jobs",
        staging_dir=tmp_path / "staging",
    )
    report_service = ReportService(
        orchestrator=orchestrator,
        document_manager=doc_manager,
        storage_dir=tmp_path / "reports",
    )
    app = create_app(
        document_manager=doc_manager,
        vector_store=store,
        gemini_service=gemini_service,
        conversation_manager=conv_manager,
        retrieval_service=retrieval,
        rag_service=rag_service,
        agent_orchestrator=orchestrator,
        auth_service=auth_service,
        job_manager=job_manager,
        report_service=report_service,
    )
    client = TestClient(app)
    reg = client.post(
        "/auth/register",
        json={
            "username": "agent_tester",
            "email": "agent_tester@example.com",
            "password": "Password123!",
        },
    )
    assert reg.status_code == 201
    client.headers.update({"Authorization": f"Bearer {reg.json()['access_token']}"})
    return client, mock_client


def test_multi_agent_endpoint_and_standard_rag_compatibility(tmp_path: Path) -> None:
    analysis_qa = json.dumps(
        {
            "main_answer": "Transformer attention scaling depends on compute and data [Transformer_Paper.pdf – Page 2].",
            "key_findings": ["Scaling depends on compute and dataset size."],
            "supporting_evidence_refs": ["Transformer_Paper.pdf – Page 2"],
            "contradictions": [],
            "uncertainties": [],
        }
    )
    verify_qa = json.dumps(
        {
            "verification_status": "verified",
            "supported_claims": ["Transformer scaling depends on compute and data."],
            "unsupported_claims": [],
            "misleading_interpretations": [],
            "suggested_corrections": [],
            "explanation": "Fully verified against retrieved page 2.",
        }
    )
    analysis_compare = json.dumps(
        {
            "main_answer": (
                "Transformer_Paper.pdf studies compute scaling [Transformer_Paper.pdf – Page 2], "
                "whereas Solar_Paper.pdf studies perovskite efficiency [Solar_Paper.pdf – Page 1]."
            ),
            "key_findings": [
                "Transformer_Paper.pdf focuses on scaling laws.",
                "Solar_Paper.pdf focuses on perovskite photovoltaic efficiency.",
            ],
            "supporting_evidence_refs": [
                "Transformer_Paper.pdf – Page 2",
                "Solar_Paper.pdf – Page 1",
            ],
            "contradictions": [],
            "uncertainties": [],
        }
    )
    verify_compare = json.dumps(
        {
            "verification_status": "verified",
            "supported_claims": ["Both documents' focus areas are accurately summarized."],
            "unsupported_claims": [],
            "misleading_interpretations": [],
            "suggested_corrections": [],
            "explanation": "All claims and citations match both PDFs.",
        }
    )
    standard_rag_answer = "Standard RAG answer: transformer scaling follows predictable power laws."

    client, mock_gemini = _build_client(
        tmp_path,
        gemini_responses=[
            analysis_qa,
            verify_qa,
            analysis_compare,
            verify_compare,
            standard_rag_answer,
        ],
    )

    pdf_1 = make_pdf_bytes(
        [
            "Background on deep learning.",
            "Transformer attention scaling follows predictable power laws with compute and data.",
        ]
    )
    pdf_2 = make_pdf_bytes(
        [
            "Perovskite solar cells deliver high photovoltaic efficiency in laboratory benchmarks.",
        ]
    )

    up = client.post(
        "/documents/upload",
        files=[
            ("files", ("Transformer_Paper.pdf", pdf_1, "application/pdf")),
            ("files", ("Solar_Paper.pdf", pdf_2, "application/pdf")),
        ],
    )
    assert up.status_code == 201
    doc_ids = {d["filename"]: d["document_id"] for d in up.json()["documents"]}

    # 1. Multi-Agent QA via POST /agents/execute
    ma_resp = client.post(
        "/agents/execute",
        json={
            "question": "How do transformer attention scaling laws behave?",
            "session_id": "ma-session",
            "top_k": 5,
        },
    )
    assert ma_resp.status_code == 200
    ma_data = ma_resp.json()
    assert ma_data["overall_status"] == "verified"
    assert ma_data["intent"] == "question_answering"
    assert ma_data["sources"][0]["citation_label"] == "Transformer_Paper.pdf – Page 2"
    assert [s["agent_name"] for s in ma_data["execution_trace"]] == [
        "Task Router",
        "Research Agent",
        "Analysis Agent",
        "Verification Agent",
    ]

    # 2. Multi-Agent Document Comparison across selected_document_ids
    cmp_resp = client.post(
        "/agents/execute",
        json={
            "question": "Compare the focus of these two research papers",
            "selected_document_ids": [
                doc_ids["Transformer_Paper.pdf"],
                doc_ids["Solar_Paper.pdf"],
            ],
            "session_id": "ma-session",
        },
    )
    assert cmp_resp.status_code == 200
    cmp_data = cmp_resp.json()
    assert cmp_data["intent"] == "document_comparison"
    assert cmp_data["overall_status"] == "verified"
    cited_docs = {s["document_name"] for s in cmp_data["sources"]}
    assert cited_docs == {"Transformer_Paper.pdf", "Solar_Paper.pdf"}

    # 3. Unsupported question refuses cleanly without calling Gemini
    calls_before = mock_gemini.models.generate_content.call_count
    unsup_resp = client.post(
        "/agents/execute",
        json={
            "question": "What is the best croissant baking recipe?",
            "session_id": "ma-session",
        },
    )
    assert unsup_resp.status_code == 200
    unsup_data = unsup_resp.json()
    assert unsup_data["overall_status"] == "insufficient_evidence"
    assert unsup_data["insufficient_evidence"] is True
    assert unsup_data["sources"] == []
    assert any(
        s["agent_name"] == "Analysis Agent" and s["status"] == "skipped"
        for s in unsup_data["execution_trace"]
    )
    assert mock_gemini.models.generate_content.call_count == calls_before

    # 4. Standard RAG mode (`POST /chat/ask`) remains fully functional
    rag_resp = client.post(
        "/chat/ask",
        json={
            "question": "How does transformer scaling work?",
            "session_id": "rag-session",
        },
    )
    assert rag_resp.status_code == 200
    assert "Standard RAG answer" in rag_resp.json()["answer"]


def test_agents_execute_missing_document_and_missing_api_key(tmp_path: Path) -> None:
    client, _ = _build_client(tmp_path, gemini_configured=False)

    # Missing document_id -> 404
    not_found = client.post(
        "/agents/execute",
        json={"question": "Summarize this", "document_id": "unknown-doc"},
    )
    assert not_found.status_code == 404

    # Upload doc then run multi-agent without GEMINI_API_KEY -> 503
    pdf_bytes = make_pdf_bytes(["Transformer scaling laws describe compute efficiency."])
    assert (
        client.post(
            "/documents/upload",
            files=[("files", ("Transformer_Paper.pdf", pdf_bytes, "application/pdf"))],
        ).status_code
        == 201
    )

    no_key = client.post(
        "/agents/execute",
        json={"question": "What do transformer scaling laws describe?"},
    )
    assert no_key.status_code == 503
    assert "GEMINI_API_KEY" in no_key.json()["detail"]
