"""Structured Pydantic schemas for inter-agent communication, observability, and API responses."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.models.schemas import SourceCitation

TaskIntent = Literal[
    "question_answering",
    "document_summarization",
    "document_comparison",
    "information_extraction",
    "follow_up",
]


class EvidenceItem(BaseModel):
    """Single retrieved piece of document evidence passed between agents."""

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    total_chunks: int = Field(..., ge=1)
    text: str
    similarity_score: float
    distance: float
    citation_label: str = Field(..., examples=["Research_Paper.pdf – Page 4"])


class ResearchResult(BaseModel):
    """Structured output of the Research Agent."""

    query: str
    intent: TaskIntent
    findings: list[str] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    sources: list[SourceCitation] = Field(default_factory=list)
    source_metadata: list[dict[str, Any]] = Field(default_factory=list)
    retrieval_relevance: dict[str, Any] = Field(default_factory=dict)
    evidence_sufficient: bool = False
    confidence: Literal["high", "medium", "low", "insufficient"] = "insufficient"
    sufficiency_reason: str = ""


class AnalysisResult(BaseModel):
    """Structured output of the Analysis Agent."""

    main_answer: str
    key_findings: list[str] = Field(default_factory=list)
    supporting_evidence_refs: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    revision_number: int = Field(default=0, ge=0)


class VerificationResult(BaseModel):
    """Structured output of the Verification Agent."""

    verification_status: Literal["verified", "partially_supported", "unsupported", "failed"]
    passed: bool
    supported_claims: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    misleading_interpretations: list[str] = Field(default_factory=list)
    valid_source_references: list[str] = Field(default_factory=list)
    suggested_corrections: list[str] = Field(default_factory=list)
    explanation: str


class AgentExecutionTrace(BaseModel):
    """Observable execution record for a single agent step."""

    step_index: int = Field(..., ge=1)
    agent_name: str
    task_performed: str
    status: Literal["completed", "failed", "skipped", "revision_requested"]
    started_at: datetime
    ended_at: datetime
    duration_ms: float = Field(..., ge=0.0)
    output_summary: str
    error: str | None = None


class AgentExecuteRequest(BaseModel):
    """Request schema for POST /agents/execute."""

    question: str = Field(..., min_length=1, max_length=2000)
    document_id: str | None = Field(
        default=None,
        description="Optional single document_id to scope the multi-agent workflow.",
    )
    selected_document_ids: list[str] | None = Field(
        default=None,
        description="Optional list of document IDs (e.g., for multi-document comparison).",
    )
    top_k: int = Field(default=5, ge=1, le=20)
    session_id: str = Field(
        default="default",
        min_length=1,
        max_length=128,
        description="Session identifier for isolated conversation history.",
    )
    similarity_threshold: float | None = Field(default=None, ge=-1.0, le=1.0)


class FinalAgentResponse(BaseModel):
    """Final structured response returned by the Agent Orchestrator and POST /agents/execute."""

    question: str
    intent: TaskIntent
    final_answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    research_result: ResearchResult
    analysis_result: AnalysisResult | None = None
    verification_result: VerificationResult | None = None
    execution_trace: list[AgentExecutionTrace] = Field(default_factory=list)
    overall_status: Literal[
        "verified",
        "verified_after_revision",
        "partially_verified",
        "insufficient_evidence",
        "failed",
    ]
    revision_count: int = Field(default=0, ge=0)
    max_revisions: int = Field(default=2, ge=0)
    session_id: str
    insufficient_evidence: bool = False
    warning: str | None = None
