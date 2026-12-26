"""Smoke and UI structure tests for the ResearchIQ Streamlit dashboard (Phase 4)."""

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from frontend.components.api_client import ApiResult

APP_PATH = Path(__file__).resolve().parent.parent / "frontend" / "app.py"


def _ready_rag_status(chunks: int = 0) -> ApiResult:
    return ApiResult(
        ok=True,
        status_code=200,
        data={
            "status": "ready",
            "chromadb": {"status": "ready", "total_indexed_chunks": chunks},
            "embedding": {"model_name": "sentence-transformers/all-MiniLM-L6-v2", "expected_dimension": 384},
            "gemini": {"configured": True, "model_name": "gemini-2.5-flash", "status": "ready"},
            "retrieval": {"default_top_k": 5, "similarity_threshold": 0.25},
            "total_documents": 1 if chunks > 0 else 0,
        },
    )


def _empty_jobs() -> ApiResult:
    return ApiResult(ok=True, status_code=200, data={"jobs": [], "total_jobs": 0, "limit": 20, "offset": 0, "has_more": False})


def _empty_reports() -> ApiResult:
    return ApiResult(ok=True, status_code=200, data={"reports": [], "total_reports": 0, "limit": 20, "offset": 0, "has_more": False})


def test_streamlit_auth_gate_shown_when_unauthenticated() -> None:
    """Unauthenticated visitors must see the Sign In / Create Account gate."""
    with patch("frontend.components.sidebar.check_backend_health", return_value=(True, "Backend Online")):
        app = AppTest.from_file(APP_PATH).run(timeout=15)

    assert not app.exception
    main_markdown = "\n".join(md.value for md in app.markdown)
    assert "Sign in to ResearchIQ" in main_markdown
    assert "Your AI Research Workspace" not in main_markdown


def test_streamlit_dashboard_renders_mode_selector_and_empty_library() -> None:
    """Authenticated dashboard should render mode switch, logout, jobs, reports, and empty library."""
    empty_list = ApiResult(
        ok=True,
        status_code=200,
        data={"documents": [], "total_documents": 0, "total_chunks": 0},
    )
    empty_history = ApiResult(
        ok=True,
        status_code=200,
        data={"session_id": "test", "messages": [], "total_messages": 0},
    )

    with (
        patch("frontend.components.sidebar.check_backend_health", return_value=(True, "Backend Online")),
        patch("frontend.components.api_client.ResearchIQApiClient.list_documents", return_value=empty_list),
        patch("frontend.components.api_client.ResearchIQApiClient.list_jobs", return_value=_empty_jobs()),
        patch("frontend.components.api_client.ResearchIQApiClient.list_reports", return_value=_empty_reports()),
        patch("frontend.components.api_client.ResearchIQApiClient.get_rag_status", return_value=_ready_rag_status(0)),
        patch("frontend.components.api_client.ResearchIQApiClient.get_chat_history", return_value=empty_history),
    ):
        app = AppTest.from_file(APP_PATH)
        app.session_state["auth_token"] = "test-jwt-token"
        app.session_state["auth_user"] = {
            "user_id": "user-1",
            "username": "ada_lovelace",
            "email": "ada@example.com",
        }
        app.run(timeout=15)

    assert not app.exception

    sidebar_markdown = "\n".join(md.value for md in app.sidebar.markdown)
    assert "ResearchIQ" in sidebar_markdown
    assert "Production Hardened" in sidebar_markdown
    assert "ada_lovelace" in sidebar_markdown
    assert "Gemini Ready" in sidebar_markdown
    assert any(btn.label == "Log Out" for btn in app.sidebar.button)

    main_markdown = "\n".join(md.value for md in app.markdown)
    assert "Your AI Research Workspace" in main_markdown
    assert "Document Library" in main_markdown
    assert "Research Assistant" in main_markdown
    assert "Research Reports" in main_markdown

    # Mode radio offers Multi-Agent Research and Standard RAG
    assert len(app.radio) == 1
    assert "Multi-Agent Research" in app.radio[0].options
    assert "Standard RAG" in app.radio[0].options
    assert any(btn.label == "Send" for btn in app.button)
    assert any(btn.label == "Clear Chat" for btn in app.button)


def test_streamlit_dashboard_renders_multi_agent_trace_verification_and_citations() -> None:
    """Dashboard should render multi-agent verification status, execution trace, findings, and citations."""
    doc_id = "doc-test-001"
    populated_list = ApiResult(
        ok=True,
        status_code=200,
        data={
            "documents": [
                {
                    "document_id": doc_id,
                    "filename": "transformers_survey.pdf",
                    "file_hash": "a" * 64,
                    "file_size_bytes": 12450,
                    "page_count": 2,
                    "chunk_count": 3,
                    "status": "processed",
                    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                    "embedding_dimension": 384,
                    "embeddings_generated": True,
                    "empty_pages": [],
                    "uploaded_at": "2026-12-21T10:00:00Z",
                }
            ],
            "total_documents": 1,
            "total_chunks": 3,
        },
    )
    doc_detail = ApiResult(
        ok=True,
        status_code=200,
        data={
            "document_id": doc_id,
            "filename": "transformers_survey.pdf",
            "file_hash": "a" * 64,
            "file_size_bytes": 12450,
            "page_count": 2,
            "chunk_count": 3,
            "status": "processed",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_dimension": 384,
            "embeddings_generated": True,
            "empty_pages": [],
            "total_characters": 120,
            "chunk_size_config": 800,
            "chunk_overlap_config": 150,
            "extracted_text_preview": "Self-attention mechanisms enable parallel sequence modeling.",
            "pages": [
                {"page_number": 1, "char_count": 60, "has_text": True, "text": "Self-attention mechanisms."},
            ],
        },
    )
    doc_chunks = ApiResult(
        ok=True,
        status_code=200,
        data={
            "document_id": doc_id,
            "document_name": "transformers_survey.pdf",
            "total_chunks": 1,
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_dimension": 384,
            "embeddings_generated": True,
            "chunks": [
                {
                    "document_id": doc_id,
                    "document_name": "transformers_survey.pdf",
                    "page_number": 1,
                    "chunk_id": f"{doc_id}_p1_c0",
                    "chunk_index": 0,
                    "total_chunks": 1,
                    "token_count": 8,
                    "text": "Self-attention mechanisms enable parallel sequence modeling.",
                }
            ],
        },
    )
    chat_history = ApiResult(
        ok=True,
        status_code=200,
        data={
            "session_id": "test",
            "total_messages": 2,
            "messages": [
                {
                    "message_id": "m1",
                    "role": "user",
                    "content": "What does self-attention enable?",
                    "timestamp": "2026-12-21T10:01:00Z",
                    "sources": [],
                    "insufficient_context": False,
                    "mode": "multi_agent",
                },
                {
                    "message_id": "m2",
                    "role": "assistant",
                    "content": "Self-attention enables parallel sequence modeling.",
                    "timestamp": "2026-12-21T10:01:02Z",
                    "mode": "multi_agent",
                    "sources": [
                        {
                            "document_id": doc_id,
                            "document_name": "transformers_survey.pdf",
                            "page_number": 1,
                            "chunk_id": f"{doc_id}_p1_c0",
                            "citation_label": "transformers_survey.pdf – Page 1",
                            "similarity_score": 0.87,
                            "distance": 0.13,
                            "excerpt": "Self-attention mechanisms enable parallel sequence modeling.",
                        }
                    ],
                    "insufficient_context": False,
                    "agent_details": {
                        "intent": "question_answering",
                        "overall_status": "verified",
                        "revision_count": 0,
                        "max_revisions": 2,
                        "warning": None,
                        "research": {
                            "findings": ["Retrieved 1 relevant chunk from transformers_survey.pdf (Page 1)."],
                            "confidence": "high",
                            "sufficiency_reason": "Found 1 high-relevance chunk.",
                        },
                        "analysis": {
                            "key_findings": ["Self-attention supports parallel modeling."],
                            "contradictions": [],
                            "uncertainties": [],
                            "revision_number": 0,
                        },
                        "verification": {
                            "verification_status": "verified",
                            "passed": True,
                            "supported_claims": ["Self-attention enables parallel sequence modeling."],
                            "unsupported_claims": [],
                            "invalid_citations": [],
                            "explanation": "All claims match Page 1.",
                        },
                        "execution_trace": [
                            {
                                "step_index": 1,
                                "agent_name": "Research Agent",
                                "task_performed": "Retrieve relevant evidence",
                                "status": "completed",
                                "duration_ms": 22.5,
                                "output_summary": "Retrieved 1 relevant chunk.",
                                "error": None,
                            },
                            {
                                "step_index": 2,
                                "agent_name": "Analysis Agent",
                                "task_performed": "Generate grounded analysis",
                                "status": "completed",
                                "duration_ms": 840.0,
                                "output_summary": "Generated grounded answer.",
                                "error": None,
                            },
                            {
                                "step_index": 3,
                                "agent_name": "Verification Agent",
                                "task_performed": "Audit claims and citations",
                                "status": "completed",
                                "duration_ms": 620.0,
                                "output_summary": "Verification passed.",
                                "error": None,
                            },
                        ],
                    },
                },
            ],
        },
    )

    with (
        patch("frontend.components.sidebar.check_backend_health", return_value=(True, "Backend Online")),
        patch("frontend.components.api_client.ResearchIQApiClient.list_documents", return_value=populated_list),
        patch("frontend.components.api_client.ResearchIQApiClient.list_jobs", return_value=_empty_jobs()),
        patch("frontend.components.api_client.ResearchIQApiClient.list_reports", return_value=_empty_reports()),
        patch("frontend.components.api_client.ResearchIQApiClient.get_rag_status", return_value=_ready_rag_status(3)),
        patch("frontend.components.api_client.ResearchIQApiClient.get_document", return_value=doc_detail),
        patch("frontend.components.api_client.ResearchIQApiClient.get_document_chunks", return_value=doc_chunks),
        patch("frontend.components.api_client.ResearchIQApiClient.get_chat_history", return_value=chat_history),
    ):
        app = AppTest.from_file(APP_PATH)
        app.session_state["auth_token"] = "test-jwt-token"
        app.session_state["auth_user"] = {
            "user_id": "user-1",
            "username": "ada_lovelace",
            "email": "ada@example.com",
        }
        app.run(timeout=15)

    assert not app.exception
    all_markdown = "\n".join(md.value for md in app.markdown)
    assert "transformers_survey.pdf – Page 1" in all_markdown
    assert "Verified" in all_markdown
    assert "Research Agent" in all_markdown
    assert "Verification Agent" in all_markdown
    assert any(btn.label == "Delete" for btn in app.button)
