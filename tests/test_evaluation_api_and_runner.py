"""Integration tests for Phase 5 evaluation runner, multi-agent scenarios, and /evaluation/* endpoints."""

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
from backend.evaluation.evaluator import EvaluationRunner
from backend.evaluation.schemas import EvaluationCase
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


class EvalStubEmbedder:
    """Deterministic 384-d semantic embedder for multi-scenario evaluation tests."""

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, sentences: list[str], **kwargs) -> np.ndarray:
        rows = []
        for s in sentences:
            low = s.lower()
            v = np.zeros(384, dtype=np.float32)
            if "compare" in low or "contradict" in low:
                v[0] = 0.7071
                v[1] = 0.7071
            elif any(k in low for k in ("crispr", "spcas9", "cleavage", "80 percent")):
                v[0] = 1.0
            elif any(k in low for k in ("battery", "sulfide", "10 ms", "conductivity", "contradictory")):
                v[1] = 1.0
            elif any(k in low for k in ("croissant", "sourdough", "baking")):
                v[2] = 1.0
            else:
                v[3] = 1.0
            rows.append(v)
        return np.stack(rows)


def make_pdf(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(45, 45, 550, 780), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def _build_eval_app(
    tmp_path: Path,
    gemini_side_effects: list[object] | None = None,
) -> tuple[TestClient, dict[str, str]]:
    embedder = EmbeddingService(model=EvalStubEmbedder())
    store = VectorStore(persist_directory=tmp_path / "chroma")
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
    conv = ConversationManager()

    mock_client = MagicMock()
    if gemini_side_effects is not None:
        mock_client.models.generate_content.side_effect = gemini_side_effects
    gemini = GeminiService(
        model_name="gemini-2.5-flash",
        max_retries=0,
        client=mock_client,
    )
    rag = RAGService(retrieval, gemini, conv)
    orchestrator = AgentOrchestrator(
        research_agent=ResearchAgent(retrieval, doc_manager),
        analysis_agent=AnalysisAgent(gemini),
        verification_agent=VerificationAgent(gemini),
        conversation_manager=conv,
        max_revisions=2,
    )
    runner = EvaluationRunner(
        document_manager=doc_manager,
        retrieval_service=retrieval,
        rag_service=rag,
        agent_orchestrator=orchestrator,
        storage_dir=tmp_path / "evaluations",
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
        gemini_service=gemini,
        conversation_manager=conv,
        retrieval_service=retrieval,
        rag_service=rag,
        agent_orchestrator=orchestrator,
        evaluation_runner=runner,
        auth_service=auth_service,
        job_manager=job_manager,
        report_service=report_service,
    )
    client = TestClient(app)
    reg = client.post(
        "/auth/register",
        json={
            "username": "eval_tester",
            "email": "eval_tester@example.com",
            "password": "Password123!",
        },
    )
    assert reg.status_code == 201
    client.headers.update({"Authorization": f"Bearer {reg.json()['access_token']}"})

    # Seed two PDFs (including a contradictory note on conductivity)
    pdf_a = make_pdf(
        [
            "CRISPR overview page 1.",
            "High-fidelity SpCas9 reduces off-target DNA cleavage by 80 percent.",
        ]
    )
    pdf_b = make_pdf(
        [
            "Solid-state battery overview page 1.",
            "Argyrodite sulfide electrolytes reach 10 mS/cm conductivity; rival study reported only 2 mS/cm.",
        ]
    )
    up = client.post(
        "/documents/upload",
        files=[
            ("files", ("CRISPR_Gene_Editing.pdf", pdf_a, "application/pdf")),
            ("files", ("Solid_State_Batteries.pdf", pdf_b, "application/pdf")),
        ],
    )
    assert up.status_code == 201
    doc_ids = {d["filename"]: d["document_id"] for d in up.json()["documents"]}
    return client, doc_ids


def _ok_resp(payload: dict) -> SimpleNamespace:
    return SimpleNamespace(
        text=json.dumps(payload),
        usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=40),
    )


def test_evaluation_endpoints_multi_agent_scenarios_and_persistence(tmp_path: Path) -> None:
    """Test factual, insufficient-evidence, multi-PDF contradictory, revision, and timeout failure cases."""
    side_effects = [
        # Case 1 (factual) — Analysis + Verification PASS
        _ok_resp(
            {
                "main_answer": "High-fidelity SpCas9 reduces off-target DNA cleavage by 80 percent [CRISPR_Gene_Editing.pdf – Page 2].",
                "key_findings": ["80% reduction in off-target cleavage."],
                "supporting_evidence_refs": ["CRISPR_Gene_Editing.pdf – Page 2"],
                "contradictions": [],
                "uncertainties": [],
            }
        ),
        _ok_resp(
            {
                "verification_status": "verified",
                "supported_claims": ["SpCas9 reduces off-target cleavage by 80%."],
                "unsupported_claims": [],
                "misleading_interpretations": [],
                "suggested_corrections": [],
                "explanation": "Supported by page 2.",
            }
        ),
        # Case 2 (insufficient evidence) -> NO Gemini calls!
        # Case 3 (multi-PDF contradictory + 1 revision triggered by unsupported claim!)
        _ok_resp(
            {
                "main_answer": "Studies contradict on conductivity (10 vs 2 mS/cm) and SpCas9 cures aging.",
                "key_findings": ["Contradictory conductivity values."],
                "supporting_evidence_refs": [
                    "CRISPR_Gene_Editing.pdf – Page 2",
                    "Solid_State_Batteries.pdf – Page 2",
                ],
                "contradictions": ["Conductivity reported as 10 mS/cm vs 2 mS/cm."],
                "uncertainties": [],
            }
        ),
        _ok_resp(
            {
                "verification_status": "partially_supported",
                "supported_claims": ["Conductivity contradiction 10 vs 2 mS/cm."],
                "unsupported_claims": ["SpCas9 cures aging."],
                "misleading_interpretations": [],
                "suggested_corrections": ["Remove unsupported aging claim."],
                "explanation": "Flagged unsupported aging claim.",
            }
        ),
        _ok_resp(
            {
                "main_answer": (
                    "CRISPR_Gene_Editing.pdf reports 80 percent off-target cleavage reduction "
                    "[CRISPR_Gene_Editing.pdf – Page 2], while Solid_State_Batteries.pdf notes "
                    "contradictory conductivity values of 10 mS/cm vs 2 mS/cm [Solid_State_Batteries.pdf – Page 2]."
                ),
                "key_findings": ["80% cleavage reduction", "Contradictory 10 vs 2 mS/cm conductivity."],
                "supporting_evidence_refs": [
                    "CRISPR_Gene_Editing.pdf – Page 2",
                    "Solid_State_Batteries.pdf – Page 2",
                ],
                "contradictions": ["10 mS/cm vs 2 mS/cm conductivity."],
                "uncertainties": [],
            }
        ),
        _ok_resp(
            {
                "verification_status": "verified",
                "supported_claims": ["80% reduction", "10 vs 2 mS/cm contradiction"],
                "unsupported_claims": [],
                "misleading_interpretations": [],
                "suggested_corrections": [],
                "explanation": "Revised answer passed verification.",
            }
        ),
        # Case 4 (API timeout failure) -> TimeoutError caught honestly as failed case
        TimeoutError("Upstream Gemini timed out"),
    ]

    client, doc_ids = _build_eval_app(tmp_path, gemini_side_effects=side_effects)

    # Empty results initially
    init_list = client.get("/evaluation/results")
    assert init_list.status_code == 200
    assert init_list.json()["total_runs"] == 0

    custom_cases = [
        EvaluationCase(
            case_id="case_factual",
            question="How does SpCas9 affect off-target DNA cleavage?",
            category="factual",
            expected_documents=["CRISPR_Gene_Editing.pdf"],
            expected_pages=[2],
            expected_answer_points=["SpCas9 reduces off-target DNA cleavage by 80 percent"],
        ),
        EvaluationCase(
            case_id="case_insufficient",
            question="What is the recipe for French sourdough croissants?",
            category="insufficient_evidence",
            expect_insufficient_evidence=True,
        ),
        EvaluationCase(
            case_id="case_contradictory_multi",
            question="Compare and identify contradictory findings across both PDFs.",
            category="contradictory",
            expected_documents=["CRISPR_Gene_Editing.pdf", "Solid_State_Batteries.pdf"],
            expected_answer_points=["80 percent off-target cleavage", "10 mS/cm", "2 mS/cm"],
            selected_document_ids=[
                doc_ids["CRISPR_Gene_Editing.pdf"],
                doc_ids["Solid_State_Batteries.pdf"],
            ],
        ),
        EvaluationCase(
            case_id="case_timeout",
            question="What SpCas9 cleavage reduction is achieved?",
            category="factual",
            expected_documents=["CRISPR_Gene_Editing.pdf"],
            expected_pages=[2],
        ),
    ]

    run_resp = client.post(
        "/evaluation/run",
        json={
            "mode": "multi_agent",
            "top_k": 5,
            "cases": [c.model_dump() for c in custom_cases],
        },
    )
    assert run_resp.status_code == 201, run_resp.text
    report = run_resp.json()
    run_id = report["run_id"]
    metrics = report["metrics"]

    assert metrics["total_questions"] == 4
    assert metrics["passed_cases"] == 3
    assert metrics["failed_cases"] == 1
    assert metrics["unsupported_detection_rate"] == 1.0
    assert metrics["total_revisions"] == 1
    assert metrics["total_failed_agent_attempts"] >= 1
    assert metrics["agent_success_rate"] == 0.75
    assert report["failed_cases"][0]["case_id"] == "case_timeout"
    assert "timed out" in report["failed_cases"][0]["failure_reason"].lower()

    # Persisted listing & fetch by run_id
    listed = client.get("/evaluation/results").json()
    assert listed["total_runs"] == 1
    assert listed["runs"][0]["run_id"] == run_id

    fetched = client.get(f"/evaluation/results/{run_id}")
    assert fetched.status_code == 200
    assert fetched.json()["run_id"] == run_id

    # Unknown run_id -> 404
    assert client.get("/evaluation/results/does-not-exist").status_code == 404


def test_retrieval_only_evaluation_auto_generated_from_uploaded_pdfs(tmp_path: Path) -> None:
    client, _ = _build_eval_app(tmp_path, gemini_side_effects=[])

    # Run retrieval_only with no custom cases -> auto-builds cases from the 2 uploaded PDFs + negative case
    resp = client.post("/evaluation/run", json={"mode": "retrieval_only", "top_k": 5})
    assert resp.status_code == 201, resp.text
    report = resp.json()
    assert report["dataset_source"] == "uploaded_documents"
    assert report["metrics"]["total_questions"] >= 3
    assert report["metrics"]["precision_at_k"] > 0.0
    assert report["metrics"]["recall_at_k"] > 0.0
    assert report["metrics"]["mrr"] > 0.0
    assert report["metrics"]["unsupported_detection_rate"] == 1.0
    # In retrieval_only mode, answer metrics are honestly None (not fabricated!)
    assert report["metrics"]["citation_accuracy"] is None
    assert report["metrics"]["groundedness"] is None
