"""Evaluation runner executing real retrieval, RAG, and multi-agent evaluations with disk persistence."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import threading
import time
import uuid

from backend.agents.orchestrator import AgentOrchestrator
from backend.core.logging_config import log_structured_event
from backend.evaluation.dataset import build_cases_from_uploaded_documents
from backend.evaluation.metrics import (
    METRIC_DEFINITIONS,
    compute_answer_relevance,
    compute_citation_accuracy,
    compute_groundedness,
    compute_mrr,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
    compute_unsupported_detection,
    validate_orchestrator_sequence,
)
from backend.evaluation.schemas import (
    AnswerQualityCaseMetrics,
    CaseEvaluationResult,
    EvaluationAggregateMetrics,
    EvaluationCase,
    EvaluationMode,
    EvaluationRunListResponse,
    EvaluationRunReport,
    EvaluationRunSummary,
    MultiAgentCaseMetrics,
    RetrievalCaseMetrics,
)
from backend.services.document_manager import DocumentManager
from backend.services.rag_service import RAGService
from backend.services.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)

DEFAULT_EVAL_STORAGE_DIR = (
    Path(__file__).resolve().parent.parent.parent / "data" / "evaluations"
)


class EvaluationNotFoundError(Exception):
    """Raised when an evaluation run_id does not exist."""


class EvaluationSetupError(ValueError):
    """Raised when evaluation cannot run (e.g., no uploaded documents and no custom cases)."""


def _safe_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


class EvaluationRunner:
    """Runs real RAG & Multi-Agent evaluations and persists reports under data/evaluations/."""

    def __init__(
        self,
        document_manager: DocumentManager,
        retrieval_service: RetrievalService,
        rag_service: RAGService,
        agent_orchestrator: AgentOrchestrator,
        storage_dir: Path | None = None,
    ) -> None:
        self.document_manager = document_manager
        self.retrieval_service = retrieval_service
        self.rag_service = rag_service
        self.agent_orchestrator = agent_orchestrator
        self.storage_dir = (
            Path(storage_dir) if storage_dir is not None else DEFAULT_EVAL_STORAGE_DIR
        )
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _run_path(self, run_id: str) -> Path:
        if (
            not run_id
            or "\x00" in run_id
            or "/" in run_id
            or "\\" in run_id
            or ".." in run_id
        ):
            raise EvaluationNotFoundError("Invalid evaluation run identifier.")
        base = self.storage_dir.resolve()
        candidate = (base / f"{run_id}.json").resolve()
        if candidate.parent != base:
            raise EvaluationNotFoundError("Invalid evaluation run identifier.")
        return candidate

    def _persist_report(self, report: EvaluationRunReport) -> None:
        target = self._run_path(report.run_id)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(target)

    def get_storage_status(self) -> dict[str, object]:
        """Return safe diagnostics for evaluation storage without exposing host paths."""
        try:
            runs = list(self.storage_dir.glob("*.json"))
            return {
                "status": "ready",
                "total_runs": len(runs),
            }
        except Exception as exc:
            logger.error("Evaluation storage check failed: %s", exc)
            return {
                "status": "unavailable",
                "total_runs": 0,
            }

    def list_runs(self, *, user_id: str | None = None) -> EvaluationRunListResponse:
        """List persisted evaluation run summaries scoped strictly to user_id."""
        summaries: list[EvaluationRunSummary] = []
        with self._lock:
            for path in self.storage_dir.glob("*.json"):
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    report = EvaluationRunReport(**raw)
                    if user_id is not None and report.user_id != user_id:
                        continue
                    summaries.append(
                        EvaluationRunSummary(
                            run_id=report.run_id,
                            created_at=report.created_at,
                            mode=report.mode,
                            top_k=report.top_k,
                            dataset_source=report.dataset_source,
                            metrics=report.metrics,
                        )
                    )
                except Exception:
                    continue

        summaries.sort(key=lambda item: item.created_at, reverse=True)
        return EvaluationRunListResponse(runs=summaries, total_runs=len(summaries))

    def get_run(self, run_id: str, *, user_id: str | None = None) -> EvaluationRunReport:
        """Load one persisted EvaluationRunReport by run_id enforcing user ownership."""
        with self._lock:
            path = self._run_path(run_id)
            if not path.exists():
                raise EvaluationNotFoundError(f"Evaluation run '{run_id}' was not found.")
            raw = json.loads(path.read_text(encoding="utf-8"))
            report = EvaluationRunReport(**raw)
            if user_id is not None and report.user_id != user_id:
                raise EvaluationNotFoundError(f"Evaluation run '{run_id}' was not found.")
            return report

    def _evaluate_single_case(
        self,
        case: EvaluationCase,
        *,
        mode: EvaluationMode,
        top_k: int,
        similarity_threshold: float | None,
        user_id: str = "default",
    ) -> CaseEvaluationResult:
        started = time.perf_counter()
        eval_session_id = f"eval-{uuid.uuid4().hex[:12]}"

        retrieved_pairs: list[tuple[str, int]] = []
        retrieved_texts: list[str] = []
        retrieved_labels: list[str] = []
        returned_citations: list[tuple[str, int]] = []
        actual_answer: str | None = None
        flagged_insufficient = False
        verification_dict: dict | None = None
        agent_metrics: MultiAgentCaseMetrics | None = None
        error_msg: str | None = None

        try:
            if mode == "retrieval_only":
                res = self.retrieval_service.retrieve(
                    question=case.question,
                    document_id=case.document_id,
                    top_k=top_k,
                    similarity_threshold=similarity_threshold,
                    user_id=user_id,
                )
                retrieved_pairs = [(c.document_name, c.page_number) for c in res.chunks]
                retrieved_texts = [c.text for c in res.chunks]
                retrieved_labels = [f"{c.document_name} – Page {c.page_number}" for c in res.chunks]
                flagged_insufficient = len(res.chunks) == 0

            elif mode == "standard_rag":
                rag_resp = self.rag_service.ask(
                    question=case.question,
                    document_id=case.document_id,
                    top_k=top_k,
                    session_id=eval_session_id,
                    similarity_threshold=similarity_threshold,
                    user_id=user_id,
                )
                retrieved_pairs = [
                    (c.document_name, c.page_number) for c in rag_resp.retrieved_chunks
                ]
                retrieved_texts = [c.text for c in rag_resp.retrieved_chunks]
                retrieved_labels = [
                    f"{c.document_name} – Page {c.page_number}" for c in rag_resp.retrieved_chunks
                ]
                returned_citations = [
                    (s.document_name, s.page_number) for s in rag_resp.sources
                ]
                actual_answer = rag_resp.answer
                flagged_insufficient = rag_resp.insufficient_context

            else:  # multi_agent
                agent_resp = self.agent_orchestrator.execute(
                    question=case.question,
                    document_id=case.document_id,
                    selected_document_ids=case.selected_document_ids,
                    top_k=top_k,
                    session_id=eval_session_id,
                    similarity_threshold=similarity_threshold,
                    user_id=user_id,
                )
                retrieved_pairs = [
                    (e.document_name, e.page_number) for e in agent_resp.research_result.evidence
                ]
                retrieved_texts = [e.text for e in agent_resp.research_result.evidence]
                retrieved_labels = [e.citation_label for e in agent_resp.research_result.evidence]
                returned_citations = [
                    (s.document_name, s.page_number) for s in agent_resp.sources
                ]
                actual_answer = agent_resp.final_answer
                flagged_insufficient = agent_resp.insufficient_evidence
                verification_dict = (
                    agent_resp.verification_result.model_dump(mode="json")
                    if agent_resp.verification_result is not None
                    else None
                )

                trace_dicts = [s.model_dump(mode="json") for s in agent_resp.execution_trace]
                failed_attempts = sum(1 for s in trace_dicts if s.get("status") == "failed")
                seq_valid = validate_orchestrator_sequence(
                    trace_dicts,
                    insufficient_evidence=agent_resp.insufficient_evidence,
                    max_revisions=agent_resp.max_revisions,
                )
                elapsed_so_far = round((time.perf_counter() - started) * 1000.0, 2)

                p_check, rel_cnt = compute_precision_at_k(
                    retrieved_pairs,
                    case.expected_documents,
                    case.expected_pages,
                    expect_insufficient_evidence=case.expect_insufficient_evidence,
                )
                research_ok = (
                    (len(retrieved_pairs) == 0)
                    if case.expect_insufficient_evidence
                    else (rel_cnt > 0 and p_check > 0)
                )
                agent_metrics = MultiAgentCaseMetrics(
                    research_retrieved_relevant=research_ok,
                    analysis_used_evidence=(
                        None
                        if agent_resp.insufficient_evidence
                        else (agent_resp.analysis_result is not None and bool(agent_resp.analysis_result.main_answer))
                    ),
                    verification_checked_claims=(
                        None
                        if agent_resp.insufficient_evidence
                        else (agent_resp.verification_result is not None)
                    ),
                    orchestrator_sequence_valid=seq_valid,
                    revision_count=agent_resp.revision_count,
                    failed_attempts=failed_attempts,
                    overall_status=agent_resp.overall_status,
                    execution_time_ms=elapsed_so_far,
                )
                if agent_resp.overall_status == "failed":
                    error_msg = agent_resp.warning or "Multi-agent execution failed."

        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
        finally:
            # Clean up temporary evaluation session history so user sessions stay spotless
            self.rag_service.conversation_manager.clear_history(
                eval_session_id,
                user_id=user_id,
            )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        precision_k, relevant_count = compute_precision_at_k(
            retrieved_pairs,
            case.expected_documents,
            case.expected_pages,
            expect_insufficient_evidence=case.expect_insufficient_evidence,
        )
        recall_k = compute_recall_at_k(
            retrieved_pairs,
            case.expected_documents,
            case.expected_pages,
            expect_insufficient_evidence=case.expect_insufficient_evidence,
        )
        rr = compute_reciprocal_rank(
            retrieved_pairs,
            case.expected_documents,
            case.expected_pages,
            expect_insufficient_evidence=case.expect_insufficient_evidence,
        )
        retrieval_metrics = RetrievalCaseMetrics(
            precision_at_k=precision_k,
            recall_at_k=recall_k,
            reciprocal_rank=rr,
            retrieved_count=len(retrieved_pairs),
            relevant_retrieved_count=relevant_count,
        )

        unsupported_det = compute_unsupported_detection(
            expect_insufficient_evidence=case.expect_insufficient_evidence,
            flagged_insufficient=flagged_insufficient,
            citation_count=len(returned_citations),
        )

        if mode == "retrieval_only" or error_msg is not None:
            answer_metrics = AnswerQualityCaseMetrics(
                citation_accuracy=None,
                answer_relevance=None,
                groundedness=None,
                unsupported_detection=unsupported_det if error_msg is None else (0.0 if case.expect_insufficient_evidence else None),
            )
        else:
            citation_acc = compute_citation_accuracy(
                returned_citations,
                retrieved_pairs,
                case.expected_documents,
                case.expected_pages,
                expect_insufficient_evidence=case.expect_insufficient_evidence,
            )
            answer_rel = compute_answer_relevance(
                actual_answer or "",
                case.expected_answer_points,
                expect_insufficient_evidence=case.expect_insufficient_evidence,
                flagged_insufficient=flagged_insufficient,
            )
            grounded = compute_groundedness(
                actual_answer or "",
                retrieved_texts,
                verification_result=verification_dict,
                expect_insufficient_evidence=case.expect_insufficient_evidence,
                flagged_insufficient=flagged_insufficient,
            )
            answer_metrics = AnswerQualityCaseMetrics(
                citation_accuracy=citation_acc,
                answer_relevance=answer_rel,
                groundedness=grounded,
                unsupported_detection=unsupported_det,
            )

        # Determine clear pass/fail criteria and explicit failure reason
        failure_reasons: list[str] = []
        if error_msg:
            failure_reasons.append(error_msg)
        elif case.expect_insufficient_evidence:
            if not flagged_insufficient:
                failure_reasons.append(
                    "Expected insufficient-evidence refusal, but system returned retrieved chunks or an answer."
                )
            if returned_citations:
                failure_reasons.append(
                    f"Expected 0 citations on unsupported question, received {len(returned_citations)}."
                )
        else:
            if recall_k == 0.0:
                failure_reasons.append(
                    f"Retrieval missed expected document(s)/page(s): {case.expected_documents} {case.expected_pages or ''}".strip()
                )
            if mode != "retrieval_only":
                if (answer_metrics.citation_accuracy or 0.0) == 0.0:
                    failure_reasons.append("Returned citations did not match expected relevant sources.")
                if (answer_metrics.groundedness or 0.0) < 0.5:
                    failure_reasons.append(
                        f"Groundedness score too low ({answer_metrics.groundedness})."
                    )
            if agent_metrics is not None and not agent_metrics.orchestrator_sequence_valid:
                failure_reasons.append("Orchestrator execution sequence was invalid.")

        passed = len(failure_reasons) == 0

        return CaseEvaluationResult(
            case_id=case.case_id,
            question=case.question,
            category=case.category,
            passed=passed,
            failure_reason="; ".join(failure_reasons) if failure_reasons else None,
            expected_documents=case.expected_documents,
            expected_pages=case.expected_pages,
            expected_answer_points=case.expected_answer_points,
            expect_insufficient_evidence=case.expect_insufficient_evidence,
            retrieved_sources=retrieved_labels,
            actual_answer=actual_answer,
            retrieval_metrics=retrieval_metrics,
            answer_metrics=answer_metrics,
            agent_metrics=agent_metrics,
            latency_ms=latency_ms,
            error=error_msg,
        )

    def run_evaluation(
        self,
        *,
        mode: EvaluationMode = "multi_agent",
        top_k: int = 5,
        similarity_threshold: float | None = None,
        cases: list[EvaluationCase] | None = None,
        user_id: str = "default",
    ) -> EvaluationRunReport:
        """Execute an evaluation suite scoped strictly to user_id and persist the report."""
        if cases is not None:
            if not cases:
                raise EvaluationSetupError("Evaluation cases list cannot be empty.")
            eval_cases = cases
            dataset_source = "custom_cases"
        else:
            eval_cases = build_cases_from_uploaded_documents(
                self.document_manager,
                user_id=user_id,
            )
            if not eval_cases:
                raise EvaluationSetupError(
                    "No uploaded documents found to evaluate. Upload at least one PDF in the "
                    "Research Workspace or supply custom evaluation cases."
                )
            dataset_source = "uploaded_documents"

        run_id = f"eval_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        case_results: list[CaseEvaluationResult] = []

        for case in eval_cases:
            case_results.append(
                self._evaluate_single_case(
                    case,
                    mode=mode,
                    top_k=top_k,
                    similarity_threshold=similarity_threshold,
                    user_id=user_id,
                )
            )

        total = len(case_results)
        passed_cases = sum(1 for r in case_results if r.passed)
        failed_list = [r for r in case_results if not r.passed]

        # Compute aggregate metrics cleanly (answerable cases for MRR; all evaluated cases for Precision/Recall)
        answerable = [r for r in case_results if not r.expect_insufficient_evidence]
        precision_vals = [r.retrieval_metrics.precision_at_k for r in case_results]
        recall_vals = [r.retrieval_metrics.recall_at_k for r in case_results]
        mrr_vals = [r.retrieval_metrics.reciprocal_rank for r in answerable]

        cite_vals = [
            r.answer_metrics.citation_accuracy
            for r in case_results
            if r.answer_metrics.citation_accuracy is not None
        ]
        rel_vals = [
            r.answer_metrics.answer_relevance
            for r in case_results
            if r.answer_metrics.answer_relevance is not None
        ]
        ground_vals = [
            r.answer_metrics.groundedness
            for r in case_results
            if r.answer_metrics.groundedness is not None
        ]
        unsup_vals = [
            r.answer_metrics.unsupported_detection
            for r in case_results
            if r.answer_metrics.unsupported_detection is not None
        ]
        latencies = [r.latency_ms for r in case_results]

        agent_cases = [r for r in case_results if r.agent_metrics is not None]
        if mode == "multi_agent":
            agent_successes = sum(
                1
                for r in case_results
                if r.passed
                and r.agent_metrics is not None
                and r.agent_metrics.orchestrator_sequence_valid
                and r.agent_metrics.failed_attempts == 0
            )
            agent_success_rate: float | None = round(agent_successes / total, 4) if total else None
            total_revisions = sum(
                r.agent_metrics.revision_count for r in agent_cases if r.agent_metrics is not None
            )
            total_failed_agent_attempts = sum(
                r.agent_metrics.failed_attempts for r in agent_cases if r.agent_metrics is not None
            ) + sum(1 for r in case_results if r.agent_metrics is None and r.error is not None)
        else:
            agent_success_rate = None
            total_revisions = 0
            total_failed_agent_attempts = 0

        metrics = EvaluationAggregateMetrics(
            total_questions=total,
            passed_cases=passed_cases,
            failed_cases=len(failed_list),
            pass_rate=round(passed_cases / total, 4) if total else 0.0,
            precision_at_k=round(sum(precision_vals) / total, 4) if total else 0.0,
            recall_at_k=round(sum(recall_vals) / total, 4) if total else 0.0,
            mrr=compute_mrr(mrr_vals),
            citation_accuracy=_safe_mean(cite_vals),
            answer_relevance=_safe_mean(rel_vals),
            groundedness=_safe_mean(ground_vals),
            unsupported_detection_rate=_safe_mean(unsup_vals),
            avg_response_time_ms=round(sum(latencies) / total, 2) if total else 0.0,
            agent_success_rate=agent_success_rate,
            total_revisions=total_revisions,
            total_failed_agent_attempts=total_failed_agent_attempts,
        )

        report = EvaluationRunReport(
            run_id=run_id,
            user_id=user_id,
            created_at=datetime.now(timezone.utc),
            mode=mode,
            top_k=top_k,
            dataset_source=dataset_source,
            metrics=metrics,
            case_results=case_results,
            failed_cases=failed_list,
            metric_definitions=dict(METRIC_DEFINITIONS),
        )

        with self._lock:
            self._persist_report(report)

        log_structured_event(
            logger,
            event="evaluation_run_complete",
            message="Evaluation suite run completed",
            request_type=f"evaluation:{mode}",
            duration_ms=round(sum(latencies), 2),
        )

        return report
