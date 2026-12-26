"""Unit tests for Task Router, Research/Analysis/Verification Agents, and AgentOrchestrator."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from backend.agents.analysis_agent import AnalysisAgent, AnalysisAgentError
from backend.agents.orchestrator import AgentOrchestrator
from backend.agents.research_agent import ResearchAgent
from backend.agents.schemas import AnalysisResult
from backend.agents.task_router import classify_task
from backend.agents.verification_agent import VerificationAgent, audit_citations_against_evidence
from backend.services.conversation_manager import ConversationManager
from backend.services.embedding_service import EmbeddingService
from backend.services.gemini_service import GeminiService
from backend.services.retrieval_service import RetrievalService
from backend.services.vector_store import VectorStore


class MultiDomainStubModel:
    """Deterministic 384-d embedder separating research topics cleanly."""

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, sentences: list[str], **kwargs) -> np.ndarray:
        rows = []
        for s in sentences:
            low = s.lower()
            v = np.zeros(384, dtype=np.float32)
            if "compare" in low:
                # Matches both paper A (axis 0) and paper B (axis 1) equally
                v[0] = 0.7071
                v[1] = 0.7071
            elif any(k in low for k in ("crispr", "cas9", "gene")):
                v[0] = 1.0
            elif any(k in low for k in ("battery", "electrolyte", "lithium")):
                v[1] = 1.0
            elif any(k in low for k in ("croissant", "pasta", "baking")):
                v[2] = 1.0
            else:
                v[3] = 1.0
            rows.append(v)
        return np.stack(rows)


def _seed_store(tmp_path: Path) -> tuple[RetrievalService, VectorStore]:
    embedder = EmbeddingService(model=MultiDomainStubModel())
    store = VectorStore(persist_directory=tmp_path / "chroma")
    chunks = [
        {
            "document_id": "doc-crispr",
            "document_name": "CRISPR_Paper.pdf",
            "page_number": 4,
            "chunk_id": "doc-crispr_p4_c0",
            "chunk_index": 0,
            "total_chunks": 1,
            "token_count": 32,
            "text": "High-fidelity SpCas9 reduces off-target gene cleavage by 80 percent.",
        },
        {
            "document_id": "doc-battery",
            "document_name": "Battery_Report.pdf",
            "page_number": 7,
            "chunk_id": "doc-battery_p7_c0",
            "chunk_index": 0,
            "total_chunks": 1,
            "token_count": 30,
            "text": "Sulfide solid electrolytes reach 10 mS/cm lithium ionic conductivity at 25C.",
        },
    ]
    store.add_chunks(chunks, embedder.embed_texts([c["text"] for c in chunks]))
    retrieval = RetrievalService(
        embedding_service=embedder,
        vector_store=store,
        similarity_threshold=0.5,
    )
    return retrieval, store


def _queued_gemini_service(json_payloads: list[dict | str]) -> tuple[GeminiService, MagicMock]:
    mock_client = MagicMock()
    responses = [
        SimpleNamespace(
            text=item if isinstance(item, str) else json.dumps(item),
            usage_metadata=SimpleNamespace(prompt_token_count=120, candidates_token_count=60),
        )
        for item in json_payloads
    ]
    mock_client.models.generate_content.side_effect = responses
    return GeminiService(model_name="gemini-2.5-flash", client=mock_client), mock_client


def test_rule_based_task_router_classifies_all_five_intents() -> None:
    assert classify_task("Compare CRISPR_Paper.pdf and Battery_Report.pdf").intent == "document_comparison"
    assert classify_task("Summarize the key takeaways of this study").intent == "document_summarization"
    assert classify_task("Extract all performance metrics reported").intent == "information_extraction"
    assert classify_task("Can you elaborate on that?", has_history=True).intent == "follow_up"
    assert classify_task("What reduces Cas9 off-target cleavage?").intent == "question_answering"


def test_research_agent_retrieval_comparison_and_insufficient_evidence(tmp_path: Path) -> None:
    retrieval, _ = _seed_store(tmp_path)
    agent = ResearchAgent(retrieval_service=retrieval)

    # 1. Relevant QA retrieval
    res = agent.run("How does SpCas9 affect gene cleavage?", intent="question_answering")
    assert res.evidence_sufficient is True
    assert res.confidence == "high"
    assert len(res.evidence) == 1
    assert res.evidence[0].document_name == "CRISPR_Paper.pdf"
    assert res.evidence[0].page_number == 4
    assert res.sources[0].citation_label == "CRISPR_Paper.pdf – Page 4"

    # 2. Comparison across two selected documents retrieves from EACH document
    comp = agent.run(
        "Compare the findings across both papers",
        intent="document_comparison",
        selected_document_ids=["doc-crispr", "doc-battery"],
    )
    assert comp.evidence_sufficient is True
    assert {e.document_id for e in comp.evidence} == {"doc-crispr", "doc-battery"}

    # 3. Insufficient evidence handling
    empty = agent.run("How do I bake French croissants?", intent="question_answering")
    assert empty.evidence_sufficient is False
    assert empty.confidence == "insufficient"
    assert empty.evidence == []
    assert empty.sources == []


def test_analysis_agent_generates_grounded_structured_result(tmp_path: Path) -> None:
    retrieval, _ = _seed_store(tmp_path)
    research_res = ResearchAgent(retrieval).run("How does SpCas9 reduce off-target gene editing?")

    gemini, _ = _queued_gemini_service(
        [
            {
                "main_answer": "High-fidelity SpCas9 cuts off-target gene cleavage by 80 percent [CRISPR_Paper.pdf – Page 4].",
                "key_findings": ["80% reduction in off-target cleavage using high-fidelity SpCas9."],
                "supporting_evidence_refs": ["CRISPR_Paper.pdf – Page 4"],
                "contradictions": [],
                "uncertainties": ["Long-term clinical outcomes are not reported in the excerpt."],
            }
        ]
    )
    analysis = AnalysisAgent(gemini).run("How does SpCas9 reduce off-target gene editing?", research_res)
    assert "80 percent" in analysis.main_answer
    assert len(analysis.key_findings) == 1
    assert analysis.supporting_evidence_refs == ["CRISPR_Paper.pdf – Page 4"]
    assert len(analysis.uncertainties) == 1

    # Refuses to run with empty evidence
    empty_research = ResearchAgent(retrieval).run("How to bake croissants?")
    with pytest.raises(AnalysisAgentError, match="without retrieved document evidence"):
        AnalysisAgent(gemini).run("How to bake croissants?", empty_research)


def test_verification_agent_supported_unsupported_and_citation_validation(tmp_path: Path) -> None:
    retrieval, _ = _seed_store(tmp_path)
    research_res = ResearchAgent(retrieval).run("How does SpCas9 reduce off-target gene editing?")

    # 1. Valid supported answer passes verification
    good_analysis = AnalysisResult(
        main_answer="High-fidelity SpCas9 reduces off-target gene cleavage by 80 percent [CRISPR_Paper.pdf – Page 4].",
        key_findings=["80% reduction in off-target cleavage."],
        supporting_evidence_refs=["CRISPR_Paper.pdf – Page 4"],
    )
    gemini_ok, _ = _queued_gemini_service(
        [
            {
                "verification_status": "verified",
                "supported_claims": ["High-fidelity SpCas9 reduces off-target cleavage by 80%."],
                "unsupported_claims": [],
                "misleading_interpretations": [],
                "suggested_corrections": [],
                "explanation": "Every claim and citation matches CRISPR_Paper.pdf – Page 4.",
            }
        ]
    )
    ver_ok = VerificationAgent(gemini_ok).run("Q", good_analysis, research_res)
    assert ver_ok.passed is True
    assert ver_ok.verification_status == "verified"
    assert ver_ok.invalid_citations == []
    assert ver_ok.valid_source_references == ["CRISPR_Paper.pdf – Page 4"]

    # 2. Unsupported claim is rejected EVEN IF LLM mistakenly labels status "verified"
    gemini_lenient, _ = _queued_gemini_service(
        [
            {
                "verification_status": "verified",
                "supported_claims": ["SpCas9 reduces off-target cleavage by 80%."],
                "unsupported_claims": ["FDA approved SpCas9 in 2025."],
                "misleading_interpretations": [],
                "suggested_corrections": ["Remove the unsupported FDA claim."],
                "explanation": "Found an unsupported FDA claim.",
            }
        ]
    )
    ver_unsup = VerificationAgent(gemini_lenient).run("Q", good_analysis, research_res)
    assert ver_unsup.passed is False
    assert ver_unsup.verification_status == "partially_supported"
    assert len(ver_unsup.unsupported_claims) == 1

    # 3. Deterministic citation validation catches invented PDF name / wrong page number
    bad_cite_analysis = AnalysisResult(
        main_answer="SpCas9 reduces off-target cleavage [CRISPR_Paper.pdf – Page 99] and [Invented_Study.pdf – Page 2].",
        supporting_evidence_refs=["CRISPR_Paper.pdf – Page 99"],
    )
    valid_refs, invalid_cites = audit_citations_against_evidence(bad_cite_analysis, research_res.evidence)
    assert valid_refs == ["CRISPR_Paper.pdf – Page 4"]
    assert "CRISPR_Paper.pdf – Page 99" in invalid_cites
    assert "Invented_Study.pdf – Page 2" in invalid_cites

    gemini_cites, _ = _queued_gemini_service(
        [
            {
                "verification_status": "verified",
                "supported_claims": ["SpCas9 reduces off-target cleavage."],
                "unsupported_claims": [],
                "misleading_interpretations": [],
                "suggested_corrections": [],
                "explanation": "Claims match text.",
            }
        ]
    )
    ver_bad_cite = VerificationAgent(gemini_cites).run("Q", bad_cite_analysis, research_res)
    assert ver_bad_cite.passed is False
    assert len(ver_bad_cite.invalid_citations) == 2


def test_orchestrator_order_revision_workflow_max_revisions_and_session_isolation(tmp_path: Path) -> None:
    retrieval, _ = _seed_store(tmp_path)
    research_agent = ResearchAgent(retrieval)
    conv_manager = ConversationManager()

    # Case A: Fails first verification -> revises once -> passes verification
    gemini_rev, mock_client_rev = _queued_gemini_service(
        [
            # Draft 0 (Analysis) — includes unsupported claim
            {
                "main_answer": "SpCas9 reduces off-target cleavage by 80% and costs $10.",
                "key_findings": ["80% reduction", "Costs $10"],
                "supporting_evidence_refs": ["CRISPR_Paper.pdf – Page 4"],
                "contradictions": [],
                "uncertainties": [],
            },
            # Verification 0 — flags unsupported cost claim
            {
                "verification_status": "partially_supported",
                "supported_claims": ["80% reduction in off-target cleavage."],
                "unsupported_claims": ["SpCas9 costs $10."],
                "misleading_interpretations": [],
                "suggested_corrections": ["Remove the unsupported $10 cost claim."],
                "explanation": "Cost claim is not in retrieved evidence.",
            },
            # Revision 1 (Analysis) — corrected draft
            {
                "main_answer": "High-fidelity SpCas9 reduces off-target gene cleavage by 80 percent [CRISPR_Paper.pdf – Page 4].",
                "key_findings": ["80% reduction in off-target cleavage."],
                "supporting_evidence_refs": ["CRISPR_Paper.pdf – Page 4"],
                "contradictions": [],
                "uncertainties": ["Cost is not reported in the document."],
            },
            # Verification 1 — passes!
            {
                "verification_status": "verified",
                "supported_claims": ["80% reduction in off-target cleavage."],
                "unsupported_claims": [],
                "misleading_interpretations": [],
                "suggested_corrections": [],
                "explanation": "Revised answer is fully supported.",
            },
        ]
    )
    orchestrator = AgentOrchestrator(
        research_agent=research_agent,
        analysis_agent=AnalysisAgent(gemini_rev),
        verification_agent=VerificationAgent(gemini_rev),
        conversation_manager=conv_manager,
        max_revisions=2,
    )

    resp = orchestrator.execute(
        "How does SpCas9 reduce off-target gene cleavage?",
        session_id="session-alpha",
    )
    assert resp.overall_status == "verified_after_revision"
    assert resp.revision_count == 1
    assert "$10" not in resp.final_answer
    assert [step.agent_name for step in resp.execution_trace] == [
        "Task Router",
        "Research Agent",
        "Analysis Agent",
        "Verification Agent",
        "Analysis Agent",
        "Verification Agent",
    ]
    assert resp.execution_trace[3].status == "revision_requested"
    assert resp.execution_trace[5].status == "completed"
    assert mock_client_rev.models.generate_content.call_count == 4

    # Session isolation: session-beta has zero messages from session-alpha
    assert len(conv_manager.get_history("session-alpha")) == 2
    assert conv_manager.get_history("session-beta") == []

    # Case B: Maximum revision enforcement (stops strictly after 2 revisions -> 3 total analysis+verify cycles)
    failing_cycle = [
        {
            "main_answer": "Unsupported claim every time.",
            "key_findings": ["Unsupported"],
            "supporting_evidence_refs": ["CRISPR_Paper.pdf – Page 4"],
            "contradictions": [],
            "uncertainties": [],
        },
        {
            "verification_status": "unsupported",
            "supported_claims": [],
            "unsupported_claims": ["Unsupported claim every time."],
            "misleading_interpretations": [],
            "suggested_corrections": ["Stick strictly to evidence."],
            "explanation": "Still unsupported.",
        },
    ]
    gemini_max, mock_client_max = _queued_gemini_service(failing_cycle * 3)
    orch_max = AgentOrchestrator(
        research_agent=research_agent,
        analysis_agent=AnalysisAgent(gemini_max),
        verification_agent=VerificationAgent(gemini_max),
        conversation_manager=conv_manager,
        max_revisions=2,
    )
    max_resp = orch_max.execute(
        "How does SpCas9 reduce off-target gene cleavage?",
        session_id="session-beta",
    )
    assert max_resp.revision_count == 2
    assert max_resp.overall_status == "partially_verified"
    assert max_resp.warning is not None
    # 3 analysis calls + 3 verification calls = 6 total LLM calls (never exceeds max_revisions=2)
    assert mock_client_max.models.generate_content.call_count == 6


def test_orchestrator_agent_failure_handling_records_real_failed_trace(tmp_path: Path) -> None:
    retrieval, _ = _seed_store(tmp_path)
    gemini_bad, _ = _queued_gemini_service(["NOT VALID JSON AT ALL"])
    orchestrator = AgentOrchestrator(
        research_agent=ResearchAgent(retrieval),
        analysis_agent=AnalysisAgent(gemini_bad),
        verification_agent=VerificationAgent(gemini_bad),
        conversation_manager=ConversationManager(),
    )

    resp = orchestrator.execute("How does SpCas9 affect gene cleavage?")
    assert resp.overall_status == "failed"
    assert resp.warning is not None
    assert resp.execution_trace[-1].agent_name == "Analysis Agent"
    assert resp.execution_trace[-1].status == "failed"
    assert resp.execution_trace[-1].error is not None
