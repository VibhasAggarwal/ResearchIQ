"""Streamlit AppTest checks for the Phase 5 Evaluation Dashboard page."""

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from frontend.components.api_client import ApiResult

DASHBOARD_PATH = (
    Path(__file__).resolve().parent.parent
    / "frontend"
    / "pages"
    / "1_Evaluation_Dashboard.py"
)


def _mock_system_status() -> ApiResult:
    return ApiResult(
        ok=True,
        status_code=200,
        data={
            "overall_status": "healthy",
            "checked_at": "2026-12-21T10:30:00Z",
            "fastapi": {"status": "ready", "version": "0.5.0", "uptime_seconds": 12.5},
            "gemini": {"status": "ready", "configured": True, "model_name": "gemini-2.5-flash"},
            "embedding": {"status": "ready", "model_name": "sentence-transformers/all-MiniLM-L6-v2"},
            "chromadb": {"status": "ready", "total_indexed_chunks": 4},
            "document_storage": {"status": "ready", "total_documents": 2, "total_chunks": 4},
            "evaluation_storage": {"status": "ready", "total_runs": 0},
        },
    )


def _mock_rag_status() -> ApiResult:
    return ApiResult(
        ok=True,
        status_code=200,
        data={
            "status": "ready",
            "chromadb": {"status": "ready", "total_indexed_chunks": 4},
            "gemini": {"configured": True, "model_name": "gemini-2.5-flash"},
        },
    )


def _mock_system_metrics() -> ApiResult:
    return ApiResult(
        ok=True,
        status_code=200,
        data={
            "uptime_seconds": 15.0,
            "api": {
                "total_requests": 12,
                "failed_requests": 1,
                "avg_response_time_ms": 24.5,
                "p95_response_time_ms": 58.2,
                "status_counts": {"200": 11, "401": 1},
            },
            "documents": {
                "processed_count": 2,
                "failed_count": 0,
                "avg_processing_ms": 145.0,
                "avg_embedding_ms": 62.0,
            },
            "retrieval": {
                "query_count": 5,
                "error_count": 0,
                "avg_latency_ms": 18.4,
                "embedding_cache_hits": 2,
                "embedding_cache_misses": 3,
            },
            "gemini": {
                "call_count": 4,
                "failure_count": 0,
                "avg_latency_ms": 910.0,
            },
            "agents": {
                "execution_count": 2,
                "failure_count": 0,
                "avg_duration_ms": 1650.0,
            },
        },
    )


def test_evaluation_dashboard_shows_honest_empty_state_before_any_run() -> None:
    empty_runs = ApiResult(ok=True, status_code=200, data={"runs": [], "total_runs": 0})
    docs = ApiResult(ok=True, status_code=200, data={"documents": [], "total_documents": 0, "total_chunks": 0})

    with (
        patch("frontend.components.sidebar.check_backend_health", return_value=(True, "Backend Online")),
        patch("frontend.components.api_client.ResearchIQApiClient.list_documents", return_value=docs),
        patch("frontend.components.api_client.ResearchIQApiClient.get_rag_status", return_value=_mock_rag_status()),
        patch("frontend.components.api_client.ResearchIQApiClient.get_system_status", return_value=_mock_system_status()),
        patch("frontend.components.api_client.ResearchIQApiClient.get_system_metrics", return_value=_mock_system_metrics()),
        patch("frontend.components.api_client.ResearchIQApiClient.list_evaluation_results", return_value=empty_runs),
    ):
        app = AppTest.from_file(DASHBOARD_PATH)
        app.session_state["auth_token"] = "test-jwt-token"
        app.session_state["auth_user"] = {
            "user_id": "user-1",
            "username": "eval_user",
            "email": "eval@example.com",
        }
        app.run(timeout=15)

    assert not app.exception
    md = "\n".join(m.value for m in app.markdown)
    assert "Evaluation Dashboard" in md
    assert "No evaluation runs recorded yet" in md
    assert "System Health Monitor" in md
    assert "Live Application Telemetry" in md
    assert any(btn.label == "Run Evaluation" for btn in app.button)


def test_evaluation_dashboard_renders_metrics_charts_and_failed_cases() -> None:
    sample_metrics = {
        "total_questions": 2,
        "passed_cases": 1,
        "failed_cases": 1,
        "pass_rate": 0.5,
        "precision_at_k": 0.75,
        "recall_at_k": 0.5,
        "mrr": 0.5,
        "citation_accuracy": 1.0,
        "answer_relevance": 0.8,
        "groundedness": 0.9,
        "unsupported_detection_rate": 1.0,
        "avg_response_time_ms": 420.5,
        "agent_success_rate": 0.5,
        "total_revisions": 1,
        "total_failed_agent_attempts": 1,
    }
    runs_list = ApiResult(
        ok=True,
        status_code=200,
        data={
            "total_runs": 1,
            "runs": [
                {
                    "run_id": "eval_test_run_1",
                    "created_at": "2026-12-21T10:31:00Z",
                    "mode": "multi_agent",
                    "top_k": 5,
                    "dataset_source": "uploaded_documents",
                    "metrics": sample_metrics,
                }
            ],
        },
    )
    run_detail = ApiResult(
        ok=True,
        status_code=200,
        data={
            "run_id": "eval_test_run_1",
            "created_at": "2026-12-21T10:31:00Z",
            "mode": "multi_agent",
            "top_k": 5,
            "dataset_source": "uploaded_documents",
            "metrics": sample_metrics,
            "case_results": [
                {
                    "case_id": "c1",
                    "question": "How does SpCas9 reduce off-target cleavage?",
                    "category": "factual",
                    "passed": True,
                    "failure_reason": None,
                    "expected_documents": ["CRISPR.pdf"],
                    "expected_pages": [2],
                    "expected_answer_points": ["80 percent"],
                    "expect_insufficient_evidence": False,
                    "retrieved_sources": ["CRISPR.pdf – Page 2"],
                    "actual_answer": "SpCas9 reduces off-target cleavage by 80 percent.",
                    "retrieval_metrics": {"precision_at_k": 1.0, "recall_at_k": 1.0, "reciprocal_rank": 1.0, "retrieved_count": 1, "relevant_retrieved_count": 1},
                    "answer_metrics": {"citation_accuracy": 1.0, "answer_relevance": 0.8, "groundedness": 0.9, "unsupported_detection": None},
                    "latency_ms": 380.0,
                },
                {
                    "case_id": "c2",
                    "question": "What is the battery voltage?",
                    "category": "factual",
                    "passed": False,
                    "failure_reason": "Retrieval missed expected document(s)/page(s): ['Battery.pdf'] [3]",
                    "expected_documents": ["Battery.pdf"],
                    "expected_pages": [3],
                    "expected_answer_points": ["4.2V"],
                    "expect_insufficient_evidence": False,
                    "retrieved_sources": [],
                    "actual_answer": None,
                    "retrieval_metrics": {"precision_at_k": 0.5, "recall_at_k": 0.0, "reciprocal_rank": 0.0, "retrieved_count": 0, "relevant_retrieved_count": 0},
                    "answer_metrics": {"citation_accuracy": None, "answer_relevance": None, "groundedness": None, "unsupported_detection": None},
                    "latency_ms": 461.0,
                },
            ],
            "failed_cases": [
                {
                    "case_id": "c2",
                    "question": "What is the battery voltage?",
                    "category": "factual",
                    "passed": False,
                    "failure_reason": "Retrieval missed expected document(s)/page(s): ['Battery.pdf'] [3]",
                    "expected_documents": ["Battery.pdf"],
                    "expected_pages": [3],
                    "expected_answer_points": ["4.2V"],
                    "expect_insufficient_evidence": False,
                    "retrieved_sources": [],
                    "actual_answer": None,
                    "retrieval_metrics": {"precision_at_k": 0.5, "recall_at_k": 0.0, "reciprocal_rank": 0.0, "retrieved_count": 0, "relevant_retrieved_count": 0},
                    "answer_metrics": {"citation_accuracy": None, "answer_relevance": None, "groundedness": None, "unsupported_detection": None},
                    "latency_ms": 461.0,
                }
            ],
            "metric_definitions": {"precision_at_k": "Relevant / Retrieved"},
        },
    )
    docs = ApiResult(ok=True, status_code=200, data={"documents": [{"document_id": "d1"}], "total_documents": 1, "total_chunks": 2})

    with (
        patch("frontend.components.sidebar.check_backend_health", return_value=(True, "Backend Online")),
        patch("frontend.components.api_client.ResearchIQApiClient.list_documents", return_value=docs),
        patch("frontend.components.api_client.ResearchIQApiClient.get_rag_status", return_value=_mock_rag_status()),
        patch("frontend.components.api_client.ResearchIQApiClient.get_system_status", return_value=_mock_system_status()),
        patch("frontend.components.api_client.ResearchIQApiClient.get_system_metrics", return_value=_mock_system_metrics()),
        patch("frontend.components.api_client.ResearchIQApiClient.list_evaluation_results", return_value=runs_list),
        patch("frontend.components.api_client.ResearchIQApiClient.get_evaluation_result", return_value=run_detail),
    ):
        app = AppTest.from_file(DASHBOARD_PATH)
        app.session_state["auth_token"] = "test-jwt-token"
        app.session_state["auth_user"] = {
            "user_id": "user-1",
            "username": "eval_user",
            "email": "eval@example.com",
        }
        app.run(timeout=15)

    assert not app.exception
    md = "\n".join(m.value for m in app.markdown)
    assert "75.0%" in md  # Precision@K
    assert "90.0%" in md  # Groundedness
    assert "Failed Test Cases Inspector" in md
    assert "What is the battery voltage?" in md
