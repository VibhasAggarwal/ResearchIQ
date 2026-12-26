"""Pydantic schemas for RAG & Multi-Agent evaluation runs, metrics, and system monitoring."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

EvaluationMode = Literal["multi_agent", "standard_rag", "retrieval_only"]
EvaluationCategory = Literal[
    "factual",
    "insufficient_evidence",
    "multi_document",
    "contradictory",
    "unsupported_claim",
    "custom",
]


class EvaluationCase(BaseModel):
    """Single ground-truth evaluation test case."""

    case_id: str
    question: str = Field(..., min_length=1, max_length=2000)
    category: EvaluationCategory = "factual"
    expected_documents: list[str] = Field(default_factory=list)
    expected_pages: list[int] = Field(default_factory=list)
    expected_answer_points: list[str] = Field(default_factory=list)
    expect_insufficient_evidence: bool = False
    document_id: str | None = None
    selected_document_ids: list[str] | None = None


class RetrievalCaseMetrics(BaseModel):
    """Per-case retrieval quality metrics."""

    precision_at_k: float = Field(..., ge=0.0, le=1.0)
    recall_at_k: float = Field(..., ge=0.0, le=1.0)
    reciprocal_rank: float = Field(..., ge=0.0, le=1.0)
    retrieved_count: int = Field(..., ge=0)
    relevant_retrieved_count: int = Field(..., ge=0)


class AnswerQualityCaseMetrics(BaseModel):
    """Per-case answer, citation, groundedness, and refusal quality metrics."""

    citation_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    answer_relevance: float | None = Field(default=None, ge=0.0, le=1.0)
    groundedness: float | None = Field(default=None, ge=0.0, le=1.0)
    unsupported_detection: float | None = Field(default=None, ge=0.0, le=1.0)


class MultiAgentCaseMetrics(BaseModel):
    """Per-case observability and behavioral metrics for the multi-agent orchestrator."""

    research_retrieved_relevant: bool
    analysis_used_evidence: bool | None = None
    verification_checked_claims: bool | None = None
    orchestrator_sequence_valid: bool
    revision_count: int = Field(default=0, ge=0)
    failed_attempts: int = Field(default=0, ge=0)
    overall_status: str
    execution_time_ms: float = Field(..., ge=0.0)


class CaseEvaluationResult(BaseModel):
    """Complete evaluation outcome for one question."""

    case_id: str
    question: str
    category: EvaluationCategory
    passed: bool
    failure_reason: str | None = None
    expected_documents: list[str] = Field(default_factory=list)
    expected_pages: list[int] = Field(default_factory=list)
    expected_answer_points: list[str] = Field(default_factory=list)
    expect_insufficient_evidence: bool = False
    retrieved_sources: list[str] = Field(default_factory=list)
    actual_answer: str | None = None
    retrieval_metrics: RetrievalCaseMetrics
    answer_metrics: AnswerQualityCaseMetrics
    agent_metrics: MultiAgentCaseMetrics | None = None
    latency_ms: float = Field(..., ge=0.0)
    error: str | None = None


class EvaluationAggregateMetrics(BaseModel):
    """Aggregate scores computed strictly from actual evaluation case runs."""

    total_questions: int = Field(..., ge=0)
    passed_cases: int = Field(..., ge=0)
    failed_cases: int = Field(..., ge=0)
    pass_rate: float = Field(..., ge=0.0, le=1.0)
    precision_at_k: float = Field(..., ge=0.0, le=1.0)
    recall_at_k: float = Field(..., ge=0.0, le=1.0)
    mrr: float = Field(..., ge=0.0, le=1.0)
    citation_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    answer_relevance: float | None = Field(default=None, ge=0.0, le=1.0)
    groundedness: float | None = Field(default=None, ge=0.0, le=1.0)
    unsupported_detection_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    avg_response_time_ms: float = Field(..., ge=0.0)
    agent_success_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    total_revisions: int = Field(default=0, ge=0)
    total_failed_agent_attempts: int = Field(default=0, ge=0)


class EvaluationRunRequest(BaseModel):
    """Request payload for POST /evaluation/run."""

    mode: EvaluationMode = "multi_agent"
    top_k: int = Field(default=5, ge=1, le=20)
    similarity_threshold: float | None = Field(default=None, ge=-1.0, le=1.0)
    cases: list[EvaluationCase] | None = Field(
        default=None,
        description="Optional custom evaluation cases. If omitted, cases are generated from uploaded PDFs.",
    )


class EvaluationRunReport(BaseModel):
    """Full persisted report for one user-scoped evaluation run."""

    run_id: str
    user_id: str = "default"
    created_at: datetime
    mode: EvaluationMode
    top_k: int
    dataset_source: str
    metrics: EvaluationAggregateMetrics
    case_results: list[CaseEvaluationResult] = Field(default_factory=list)
    failed_cases: list[CaseEvaluationResult] = Field(default_factory=list)
    metric_definitions: dict[str, str] = Field(default_factory=dict)


class EvaluationRunSummary(BaseModel):
    """Concise summary returned by GET /evaluation/results."""

    run_id: str
    created_at: datetime
    mode: EvaluationMode
    top_k: int
    dataset_source: str
    metrics: EvaluationAggregateMetrics


class EvaluationRunListResponse(BaseModel):
    """List of recorded evaluation runs."""

    runs: list[EvaluationRunSummary] = Field(default_factory=list)
    total_runs: int = Field(..., ge=0)


class SystemStatusResponse(BaseModel):
    """Live diagnostic report returned by GET /system/status (no secrets exposed)."""

    overall_status: Literal["healthy", "degraded", "unhealthy"]
    checked_at: datetime
    fastapi: dict[str, Any]
    gemini: dict[str, Any]
    embedding: dict[str, Any]
    chromadb: dict[str, Any]
    document_storage: dict[str, Any]
    evaluation_storage: dict[str, Any]
