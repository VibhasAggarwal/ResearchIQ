"""User-scoped grounded Research Report generation and persistence service."""

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import uuid

from pydantic import BaseModel, Field

from backend.agents.orchestrator import AgentOrchestrator
from backend.models.schemas import SourceCitation
from backend.services.document_manager import DocumentManager

DEFAULT_REPORTS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "reports"


class ReportNotFoundError(Exception):
    """Raised when a report ID does not exist or is not owned by the requesting user."""


class ReportGenerationError(ValueError):
    """Raised when report generation cannot start (e.g., user has no uploaded documents)."""


class ResearchReportSchema(BaseModel):
    """Persisted grounded research report owned by a single user."""

    report_id: str
    user_id: str
    title: str
    topic: str
    created_at: datetime
    overall_status: str
    executive_summary: str
    key_findings: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    sources: list[SourceCitation] = Field(default_factory=list)
    document_names: list[str] = Field(default_factory=list)
    revision_count: int = 0


class ResearchReportSummary(BaseModel):
    """Concise listing item for user's saved research reports."""

    report_id: str
    title: str
    topic: str
    created_at: datetime
    overall_status: str
    source_count: int


class ResearchReportListResponse(BaseModel):
    """Paginated list of user-owned research reports."""

    reports: list[ResearchReportSummary] = Field(default_factory=list)
    total_reports: int = 0
    limit: int = 50
    offset: int = 0
    has_more: bool = False


class ReportService:
    """Generates and persists strictly user-isolated grounded research reports."""

    def __init__(
        self,
        orchestrator: AgentOrchestrator,
        document_manager: DocumentManager,
        storage_dir: Path | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.document_manager = document_manager
        self.storage_dir = Path(storage_dir) if storage_dir is not None else DEFAULT_REPORTS_DIR
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _report_path(self, report_id: str) -> Path:
        if (
            not report_id
            or "\x00" in report_id
            or "/" in report_id
            or "\\" in report_id
            or ".." in report_id
        ):
            raise ReportNotFoundError("Invalid report identifier.")
        base = self.storage_dir.resolve()
        candidate = (base / f"{report_id}.json").resolve()
        if candidate.parent != base:
            raise ReportNotFoundError("Invalid report identifier.")
        return candidate

    def generate_report(
        self,
        *,
        user_id: str,
        topic: str,
        title: str | None = None,
        selected_document_ids: list[str] | None = None,
        top_k: int = 8,
    ) -> ResearchReportSchema:
        """Generate a verified grounded report over the user's own uploaded documents."""
        cleaned_topic = (topic or "").strip()
        if not cleaned_topic:
            raise ReportGenerationError("Report topic cannot be empty.")

        owned_docs = self.document_manager.list_documents(user_id=user_id, limit=50)
        if owned_docs.total_documents == 0:
            raise ReportGenerationError(
                "Upload at least one PDF before generating a research report."
            )

        prompt_question = f"Summarize and synthesize the evidence regarding: {cleaned_topic}"
        result = self.orchestrator.execute(
            prompt_question,
            selected_document_ids=selected_document_ids,
            top_k=top_k,
            session_id=f"report-{uuid.uuid4().hex[:8]}",
            user_id=user_id,
            persist_history=False,
        )

        report_id = f"rep_{uuid.uuid4().hex[:14]}"
        report_title = (title or "").strip() or f"Research Report: {cleaned_topic[:80]}"
        doc_names = sorted({s.document_name for s in result.sources})

        report = ResearchReportSchema(
            report_id=report_id,
            user_id=user_id,
            title=report_title,
            topic=cleaned_topic,
            created_at=datetime.now(timezone.utc),
            overall_status=result.overall_status,
            executive_summary=result.final_answer,
            key_findings=result.analysis_result.key_findings if result.analysis_result else [],
            contradictions=result.analysis_result.contradictions if result.analysis_result else [],
            limitations=result.analysis_result.uncertainties if result.analysis_result else [],
            sources=result.sources,
            document_names=doc_names,
            revision_count=result.revision_count,
        )

        with self._lock:
            target = self._report_path(report_id)
            tmp = target.with_suffix(".json.tmp")
            tmp.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            tmp.replace(target)

        return report

    def list_reports(
        self,
        *,
        user_id: str,
        limit: int = 50,
        offset: int = 0,
    ) -> ResearchReportListResponse:
        """List saved research reports owned strictly by user_id."""
        items: list[ResearchReportSummary] = []
        with self._lock:
            for path in self.storage_dir.glob("*.json"):
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    rep = ResearchReportSchema(**raw)
                    if rep.user_id != user_id:
                        continue
                    items.append(
                        ResearchReportSummary(
                            report_id=rep.report_id,
                            title=rep.title,
                            topic=rep.topic,
                            created_at=rep.created_at,
                            overall_status=rep.overall_status,
                            source_count=len(rep.sources),
                        )
                    )
                except Exception:
                    continue

        items.sort(key=lambda r: r.created_at, reverse=True)
        total = len(items)
        page = items[offset : offset + limit]
        return ResearchReportListResponse(
            reports=page,
            total_reports=total,
            limit=limit,
            offset=offset,
            has_more=(offset + len(page)) < total,
        )

    def get_report(self, report_id: str, *, user_id: str) -> ResearchReportSchema:
        """Fetch one research report enforcing strict user ownership."""
        with self._lock:
            path = self._report_path(report_id)
            if not path.exists():
                raise ReportNotFoundError(f"Report '{report_id}' was not found.")
            raw = json.loads(path.read_text(encoding="utf-8"))
            rep = ResearchReportSchema(**raw)
            if rep.user_id != user_id:
                raise ReportNotFoundError(f"Report '{report_id}' was not found.")
            return rep

    def delete_report(self, report_id: str, *, user_id: str) -> bool:
        """Delete one research report enforcing strict user ownership."""
        with self._lock:
            rep = self.get_report(report_id, user_id=user_id)
            path = self._report_path(rep.report_id)
            if path.exists():
                path.unlink()
            return True
