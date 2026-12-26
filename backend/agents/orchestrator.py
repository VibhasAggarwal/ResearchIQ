"""Central Agent Orchestrator coordinating routing, research, analysis, verification, and bounded revisions."""

from datetime import datetime, timezone
import logging
import time
from typing import Any

from backend.agents.analysis_agent import AnalysisAgent, AnalysisAgentError
from backend.agents.prompts import INSUFFICIENT_EVIDENCE_ANSWER
from backend.agents.research_agent import ResearchAgent
from backend.agents.schemas import (
    AgentExecutionTrace,
    AnalysisResult,
    FinalAgentResponse,
    ResearchResult,
    VerificationResult,
)
from backend.agents.task_router import classify_task
from backend.agents.verification_agent import VerificationAgent, VerificationAgentError
from backend.core.logging_config import log_structured_event
from backend.services.conversation_manager import ConversationManager
from backend.services.gemini_service import GeminiServiceError

logger = logging.getLogger(__name__)

MAX_ALLOWED_REVISIONS = 2


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _record_trace(
    traces: list[AgentExecutionTrace],
    *,
    agent_name: str,
    task_performed: str,
    status: str,
    started_at: datetime,
    started_perf: float,
    output_summary: str,
    error: str | None = None,
) -> None:
    ended_at = _utc_now()
    duration_ms = round((time.perf_counter() - started_perf) * 1000.0, 2)
    traces.append(
        AgentExecutionTrace(
            step_index=len(traces) + 1,
            agent_name=agent_name,
            task_performed=task_performed,
            status=status,  # type: ignore[arg-type]
            started_at=started_at,
            ended_at=ended_at,
            duration_ms=duration_ms,
            output_summary=output_summary,
            error=error,
        )
    )


def _build_history_agent_details(response: FinalAgentResponse) -> dict[str, Any]:
    """Build a safe, UI-ready summary of multi-agent execution for session history storage."""
    return {
        "intent": response.intent,
        "overall_status": response.overall_status,
        "revision_count": response.revision_count,
        "max_revisions": response.max_revisions,
        "warning": response.warning,
        "research": {
            "findings": response.research_result.findings,
            "confidence": response.research_result.confidence,
            "sufficiency_reason": response.research_result.sufficiency_reason,
            "evidence_count": len(response.research_result.evidence),
            "source_metadata": response.research_result.source_metadata,
            "retrieval_relevance": response.research_result.retrieval_relevance,
        },
        "analysis": (
            {
                "key_findings": response.analysis_result.key_findings,
                "contradictions": response.analysis_result.contradictions,
                "uncertainties": response.analysis_result.uncertainties,
                "revision_number": response.analysis_result.revision_number,
            }
            if response.analysis_result
            else None
        ),
        "verification": (
            response.verification_result.model_dump(mode="json")
            if response.verification_result
            else None
        ),
        "execution_trace": [
            step.model_dump(mode="json") for step in response.execution_trace
        ],
    }


class AgentOrchestrator:
    """Orchestrates the specialized multi-agent research workflow with real tracing and bounded revisions."""

    def __init__(
        self,
        research_agent: ResearchAgent,
        analysis_agent: AnalysisAgent,
        verification_agent: VerificationAgent,
        conversation_manager: ConversationManager,
        max_revisions: int = MAX_ALLOWED_REVISIONS,
        metrics_collector: Any | None = None,
    ) -> None:
        if max_revisions < 0 or max_revisions > MAX_ALLOWED_REVISIONS:
            raise ValueError(f"max_revisions must be between 0 and {MAX_ALLOWED_REVISIONS}.")
        self.research_agent = research_agent
        self.analysis_agent = analysis_agent
        self.verification_agent = verification_agent
        self.conversation_manager = conversation_manager
        self.max_revisions = max_revisions
        self.metrics_collector = metrics_collector

    def execute(
        self,
        question: str,
        *,
        document_id: str | None = None,
        selected_document_ids: list[str] | None = None,
        top_k: int = 5,
        session_id: str = "default",
        similarity_threshold: float | None = None,
        user_id: str = "default",
        persist_history: bool = True,
    ) -> FinalAgentResponse:
        """Execute Task Router -> Research -> Analysis -> Verification -> Revision (max 2)."""
        traces: list[AgentExecutionTrace] = []
        recent_history = self.conversation_manager.get_recent_context(
            session_id,
            user_id=user_id,
        )

        selected_count = len(selected_document_ids or []) + (1 if document_id else 0)

        # ------------------------------------------------------------------
        # Step 1: Deterministic Task Routing (no LLM call)
        # ------------------------------------------------------------------
        route_start_dt, route_perf = _utc_now(), time.perf_counter()
        routing = classify_task(
            question,
            has_history=bool(recent_history),
            selected_document_count=selected_count,
        )
        _record_trace(
            traces,
            agent_name="Task Router",
            task_performed="Classify research intent",
            status="completed",
            started_at=route_start_dt,
            started_perf=route_perf,
            output_summary=f"Classified as '{routing.intent}'. {routing.reason}",
        )

        # ------------------------------------------------------------------
        # Step 2: Research Agent (single retrieval pass; preserved throughout)
        # ------------------------------------------------------------------
        res_start_dt, res_perf = _utc_now(), time.perf_counter()
        research_result: ResearchResult = self.research_agent.run(
            question=question,
            intent=routing.intent,
            document_id=document_id,
            selected_document_ids=selected_document_ids,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            user_id=user_id,
        )
        doc_count = len(research_result.source_metadata)
        chunk_count = len(research_result.evidence)
        _record_trace(
            traces,
            agent_name=self.research_agent.name,
            task_performed="Retrieve and curate relevant document evidence",
            status="completed",
            started_at=res_start_dt,
            started_perf=res_perf,
            output_summary=(
                f"Retrieved {chunk_count} relevant chunk(s) across {doc_count} document(s) "
                f"(confidence: {research_result.confidence})."
            ),
        )

        # ------------------------------------------------------------------
        # Guardrail: Refuse cleanly if retrieved evidence is insufficient
        # ------------------------------------------------------------------
        if not research_result.evidence_sufficient or not research_result.evidence:
            skip_dt, skip_perf = _utc_now(), time.perf_counter()
            _record_trace(
                traces,
                agent_name=self.analysis_agent.name,
                task_performed="Generate grounded analysis",
                status="skipped",
                started_at=skip_dt,
                started_perf=skip_perf,
                output_summary="Skipped because no relevant evidence met the similarity threshold.",
            )
            _record_trace(
                traces,
                agent_name=self.verification_agent.name,
                task_performed="Verify claims and citations",
                status="skipped",
                started_at=skip_dt,
                started_perf=skip_perf,
                output_summary="Skipped because no answer was generated.",
            )

            insufficient_resp = FinalAgentResponse(
                question=research_result.query,
                intent=routing.intent,
                final_answer=INSUFFICIENT_EVIDENCE_ANSWER,
                sources=[],
                research_result=research_result,
                analysis_result=None,
                verification_result=None,
                execution_trace=traces,
                overall_status="insufficient_evidence",
                revision_count=0,
                max_revisions=self.max_revisions,
                session_id=session_id,
                insufficient_evidence=True,
                warning=research_result.sufficiency_reason,
            )
            if persist_history:
                self._persist_history(
                    session_id,
                    research_result.query,
                    document_id,
                    insufficient_resp,
                    user_id=user_id,
                )
            if self.metrics_collector is not None:
                self.metrics_collector.record_agent_execution(
                    duration_ms=round(sum(s.duration_ms for s in traces), 2),
                    failed=False,
                )
            return insufficient_resp

        # ------------------------------------------------------------------
        # Step 3 & 4: Analysis -> Verification with bounded revision loop
        # ------------------------------------------------------------------
        analysis_result: AnalysisResult | None = None
        verification_result: VerificationResult | None = None
        revision_count = 0

        for attempt in range(self.max_revisions + 1):
            is_revision = attempt > 0
            analysis_task = (
                f"Revise answer using verification feedback (revision {attempt}/{self.max_revisions})"
                if is_revision
                else f"Analyze evidence for {routing.intent.replace('_', ' ')}"
            )
            an_start_dt, an_perf = _utc_now(), time.perf_counter()
            try:
                analysis_result = self.analysis_agent.run(
                    question=research_result.query,
                    research_result=research_result,
                    history_messages=recent_history if routing.intent == "follow_up" else recent_history[-4:],
                    verification_feedback=verification_result if is_revision else None,
                    previous_analysis=analysis_result if is_revision else None,
                    revision_number=attempt,
                )
            except GeminiServiceError as exc:
                _record_trace(
                    traces,
                    agent_name=self.analysis_agent.name,
                    task_performed=analysis_task,
                    status="failed",
                    started_at=an_start_dt,
                    started_perf=an_perf,
                    output_summary="Analysis Agent failed due to Gemini API error.",
                    error=str(exc),
                )
                raise
            except (AnalysisAgentError, Exception) as exc:
                logger.exception("Analysis Agent failed on attempt %d", attempt)
                _record_trace(
                    traces,
                    agent_name=self.analysis_agent.name,
                    task_performed=analysis_task,
                    status="failed",
                    started_at=an_start_dt,
                    started_perf=an_perf,
                    output_summary="Analysis Agent failed to produce a valid structured analysis.",
                    error=str(exc),
                )
                return FinalAgentResponse(
                    question=research_result.query,
                    intent=routing.intent,
                    final_answer=(
                        "The Analysis Agent encountered an error while generating a structured "
                        "answer from the retrieved evidence. Please try again."
                    ),
                    sources=research_result.sources,
                    research_result=research_result,
                    analysis_result=analysis_result,
                    verification_result=verification_result,
                    execution_trace=traces,
                    overall_status="failed",
                    revision_count=revision_count,
                    max_revisions=self.max_revisions,
                    session_id=session_id,
                    insufficient_evidence=False,
                    warning=f"Analysis Agent failed: {exc}",
                )

            _record_trace(
                traces,
                agent_name=self.analysis_agent.name,
                task_performed=analysis_task,
                status="completed",
                started_at=an_start_dt,
                started_perf=an_perf,
                output_summary=(
                    f"Generated grounded analysis with {len(analysis_result.key_findings)} key finding(s)"
                    + (
                        f" and {len(analysis_result.contradictions)} contradiction(s)."
                        if analysis_result.contradictions
                        else "."
                    )
                ),
            )

            # Verification Agent audits the proposed analysis against the ORIGINAL preserved evidence
            ver_start_dt, ver_perf = _utc_now(), time.perf_counter()
            ver_task = (
                f"Re-verify revised answer (revision {attempt}/{self.max_revisions})"
                if is_revision
                else "Audit factual claims and citations against retrieved evidence"
            )
            try:
                verification_result = self.verification_agent.run(
                    question=research_result.query,
                    analysis_result=analysis_result,
                    research_result=research_result,
                )
            except GeminiServiceError as exc:
                _record_trace(
                    traces,
                    agent_name=self.verification_agent.name,
                    task_performed=ver_task,
                    status="failed",
                    started_at=ver_start_dt,
                    started_perf=ver_perf,
                    output_summary="Verification Agent failed due to Gemini API error.",
                    error=str(exc),
                )
                raise
            except (VerificationAgentError, Exception) as exc:
                logger.exception("Verification Agent failed on attempt %d", attempt)
                _record_trace(
                    traces,
                    agent_name=self.verification_agent.name,
                    task_performed=ver_task,
                    status="failed",
                    started_at=ver_start_dt,
                    started_perf=ver_perf,
                    output_summary="Verification Agent failed while auditing the proposed answer.",
                    error=str(exc),
                )
                return FinalAgentResponse(
                    question=research_result.query,
                    intent=routing.intent,
                    final_answer=(
                        "Verification could not be completed due to an internal audit error. "
                        "The unverified draft was withheld to avoid presenting unchecked claims."
                    ),
                    sources=research_result.sources,
                    research_result=research_result,
                    analysis_result=analysis_result,
                    verification_result=None,
                    execution_trace=traces,
                    overall_status="failed",
                    revision_count=revision_count,
                    max_revisions=self.max_revisions,
                    session_id=session_id,
                    insufficient_evidence=False,
                    warning=f"Verification Agent failed: {exc}",
                )

            if verification_result.passed:
                _record_trace(
                    traces,
                    agent_name=self.verification_agent.name,
                    task_performed=ver_task,
                    status="completed",
                    started_at=ver_start_dt,
                    started_perf=ver_perf,
                    output_summary=(
                        f"Verification passed ({len(verification_result.supported_claims)} supported claim(s), "
                        f"0 unsupported, 0 invalid citations)."
                    ),
                )
                break

            # Verification did not pass
            will_revise = attempt < self.max_revisions
            _record_trace(
                traces,
                agent_name=self.verification_agent.name,
                task_performed=ver_task,
                status="revision_requested" if will_revise else "completed",
                started_at=ver_start_dt,
                started_perf=ver_perf,
                output_summary=(
                    f"Flagged {len(verification_result.unsupported_claims)} unsupported claim(s) and "
                    f"{len(verification_result.invalid_citations)} invalid citation(s). "
                    + ("Requesting revision from Analysis Agent." if will_revise else "Maximum revisions reached.")
                ),
            )

            if will_revise:
                revision_count += 1
            else:
                break

        # ------------------------------------------------------------------
        # Step 5: Assemble final verified/caveated response
        # ------------------------------------------------------------------
        assert analysis_result is not None
        assert verification_result is not None

        warning_parts: list[str] = []
        if research_result.confidence == "low":
            warning_parts.append(research_result.sufficiency_reason)

        if verification_result.passed:
            overall_status = "verified_after_revision" if revision_count > 0 else "verified"
        else:
            overall_status = "partially_verified"
            warning_parts.append(
                f"Verification still flagged issues after {revision_count} revision attempt(s): "
                f"{verification_result.explanation}"
            )

        final_response = FinalAgentResponse(
            question=research_result.query,
            intent=routing.intent,
            final_answer=analysis_result.main_answer,
            sources=research_result.sources,
            research_result=research_result,
            analysis_result=analysis_result,
            verification_result=verification_result,
            execution_trace=traces,
            overall_status=overall_status,  # type: ignore[arg-type]
            revision_count=revision_count,
            max_revisions=self.max_revisions,
            session_id=session_id,
            insufficient_evidence=False,
            warning=" ".join(warning_parts) if warning_parts else None,
        )

        total_agent_ms = round(sum(step.duration_ms for step in traces), 2)
        verification_attempts = sum(
            1 for step in traces if step.agent_name == self.verification_agent.name and step.status != "skipped"
        )
        log_structured_event(
            logger,
            event="multi_agent_complete",
            message="Multi-agent research execution completed",
            session_id=session_id,
            request_type=f"multi_agent:{routing.intent}",
            agent_duration_ms=total_agent_ms,
            retrieved_chunks=len(research_result.evidence),
            verification_attempts=verification_attempts,
            revision_count=revision_count,
        )

        if self.metrics_collector is not None:
            self.metrics_collector.record_agent_execution(
                duration_ms=total_agent_ms,
                failed=False,
            )

        if persist_history:
            self._persist_history(
                session_id,
                research_result.query,
                document_id,
                final_response,
                user_id=user_id,
            )
        return final_response

    def _persist_history(
        self,
        session_id: str,
        question: str,
        document_id: str | None,
        response: FinalAgentResponse,
        *,
        user_id: str = "default",
    ) -> None:
        """Save user and multi-agent assistant turns to user-isolated session history."""
        self.conversation_manager.add_message(
            session_id=session_id,
            role="user",
            content=question,
            document_id_filter=document_id,
            mode="multi_agent",
            user_id=user_id,
        )
        self.conversation_manager.add_message(
            session_id=session_id,
            role="assistant",
            content=response.final_answer,
            sources=response.sources,
            insufficient_context=response.insufficient_evidence,
            document_id_filter=document_id,
            mode="multi_agent",
            agent_details=_build_history_agent_details(response),
            user_id=user_id,
        )
