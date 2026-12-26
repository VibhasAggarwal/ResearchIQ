"""Background PDF ingestion job manager with status tracking, duplicate prevention, and safe retries."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import threading
import time
import uuid

from backend.services.document_manager import (
    DocumentManager,
    DuplicateDocumentError,
)
from backend.services.document_processor import compute_sha256

logger = logging.getLogger(__name__)

DEFAULT_JOBS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "jobs"
DEFAULT_STAGING_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "staging"
MAX_JOB_RETRIES = 3


class JobNotFoundError(Exception):
    """Raised when a job ID does not exist or is not owned by the user."""


class JobStateError(ValueError):
    """Raised when a job action (e.g., retry) is invalid for the current job state."""


class DuplicateJobError(DuplicateDocumentError):
    """Raised when an identical PDF is already queued or processing for this user."""

    error_code = "duplicate_processing_job"
    http_status = 409


@dataclass
class ProcessingJob:
    """Persisted metadata and real progress state for one background PDF ingestion job."""

    job_id: str
    user_id: str
    filename: str
    file_hash: str
    file_size_bytes: int
    chunk_size: int | None
    chunk_overlap: int | None
    status: str  # pending | processing | completed | failed
    stage: str
    progress_percent: int
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None
    processing_time_ms: float | None = None
    document_id: str | None = None
    page_count: int | None = None
    chunk_count: int | None = None
    error: str | None = None
    retry_count: int = 0


class JobManager:
    """Thread-safe persistent manager for non-blocking background PDF processing."""

    def __init__(
        self,
        document_manager: DocumentManager,
        jobs_dir: Path | None = None,
        staging_dir: Path | None = None,
    ) -> None:
        self.document_manager = document_manager
        self.jobs_dir = Path(jobs_dir) if jobs_dir is not None else DEFAULT_JOBS_DIR
        self.staging_dir = Path(staging_dir) if staging_dir is not None else DEFAULT_STAGING_DIR
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.staging_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._jobs: dict[str, ProcessingJob] = {}
        self._load_existing_jobs()

    def _job_path(self, job_id: str) -> Path:
        if (
            not job_id
            or "\x00" in job_id
            or "/" in job_id
            or "\\" in job_id
            or ".." in job_id
        ):
            raise JobNotFoundError("Invalid job identifier.")
        base = self.jobs_dir.resolve()
        candidate = (base / f"{job_id}.json").resolve()
        if candidate.parent != base:
            raise JobNotFoundError("Invalid job identifier.")
        return candidate

    def _staging_path(self, job_id: str) -> Path:
        base = self.staging_dir.resolve()
        candidate = (base / f"{job_id}.pdf").resolve()
        if candidate.parent != base:
            raise JobNotFoundError("Invalid job identifier.")
        return candidate

    def _persist_job(self, job: ProcessingJob) -> None:
        target = self._job_path(job.job_id)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(asdict(job), indent=2), encoding="utf-8")
        tmp.replace(target)

    def _load_existing_jobs(self) -> None:
        """Reload job records and recover any interrupted jobs from a prior crash/restart."""
        with self._lock:
            for path in sorted(self.jobs_dir.glob("*.json")):
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    job = ProcessingJob(**raw)
                except (OSError, json.JSONDecodeError, TypeError):
                    continue
                if job.status in ("pending", "processing"):
                    job.status = "failed"
                    job.stage = "interrupted"
                    job.error = (
                        "Server restarted before background processing completed. "
                        "Use retry to process this file again."
                    )
                    job.completed_at = datetime.now(timezone.utc).isoformat()
                    self._persist_job(job)
                self._jobs[job.job_id] = job

    def enqueue_pdf(
        self,
        *,
        user_id: str,
        filename: str,
        file_bytes: bytes,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> ProcessingJob:
        """Validate, deduplicate, stage bytes safely on disk, and create a Pending job."""
        clean_name = self.document_manager.processor.validate_upload(filename, file_bytes)
        if chunk_size is not None or chunk_overlap is not None:
            eff_size = chunk_size if chunk_size is not None else 800
            eff_overlap = chunk_overlap if chunk_overlap is not None else 150
            self.document_manager.chunker.validate_config(eff_size, eff_overlap)

        file_hash = compute_sha256(file_bytes)

        with self._lock:
            existing_doc = self.document_manager.find_duplicate_by_hash(
                file_hash, user_id=user_id
            )
            if existing_doc is not None:
                raise DuplicateDocumentError(
                    message=(
                        f"'{clean_name}' is a duplicate of already uploaded document "
                        f"'{existing_doc.filename}' (SHA-256 match)."
                    ),
                    existing_document_id=existing_doc.document_id,
                    existing_filename=existing_doc.filename,
                )

            for job in self._jobs.values():
                if (
                    job.user_id == user_id
                    and job.file_hash == file_hash
                    and job.status in ("pending", "processing")
                ):
                    raise DuplicateJobError(
                        message=(
                            f"'{clean_name}' is already queued or processing (job '{job.job_id}')."
                        ),
                        existing_document_id=job.job_id,
                        existing_filename=job.filename,
                    )

            job_id = f"job_{uuid.uuid4().hex[:16]}"
            staging_file = self._staging_path(job_id)
            staging_file.write_bytes(file_bytes)

            job = ProcessingJob(
                job_id=job_id,
                user_id=user_id,
                filename=clean_name,
                file_hash=file_hash,
                file_size_bytes=len(file_bytes),
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                status="pending",
                stage="queued",
                progress_percent=0,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            self._persist_job(job)
            self._jobs[job_id] = job
            return job

    def execute_job(self, job_id: str) -> ProcessingJob:
        """Execute a staged background PDF job synchronously inside a worker thread."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(f"Job '{job_id}' was not found.")
            if job.status not in ("pending",):
                return job

            staging_file = self._staging_path(job_id)
            if not staging_file.exists():
                job.status = "failed"
                job.stage = "failed"
                job.error = "Staged PDF file is missing and cannot be processed."
                job.completed_at = datetime.now(timezone.utc).isoformat()
                self._persist_job(job)
                return job

            job.status = "processing"
            job.stage = "starting"
            job.progress_percent = 5
            job.started_at = datetime.now(timezone.utc).isoformat()
            job.error = None
            self._persist_job(job)
            file_bytes = staging_file.read_bytes()

        started_perf = time.perf_counter()

        def _on_progress(stage: str, pct: int) -> None:
            with self._lock:
                current = self._jobs.get(job_id)
                if current is not None and current.status == "processing":
                    current.stage = stage
                    current.progress_percent = pct
                    self._persist_job(current)

        try:
            summary = self.document_manager.process_and_store(
                filename=job.filename,
                file_bytes=file_bytes,
                chunk_size=job.chunk_size,
                chunk_overlap=job.chunk_overlap,
                user_id=job.user_id,
                progress_callback=_on_progress,
            )
            elapsed_ms = round((time.perf_counter() - started_perf) * 1000.0, 2)
            with self._lock:
                job.status = "completed"
                job.stage = "completed"
                job.progress_percent = 100
                job.document_id = summary.document_id
                job.page_count = summary.page_count
                job.chunk_count = summary.chunk_count
                job.processing_time_ms = elapsed_ms
                job.completed_at = datetime.now(timezone.utc).isoformat()
                job.error = None
                self._persist_job(job)

                # Clean up staging file after successful indexing so no orphan files accumulate
                staging_file = self._staging_path(job_id)
                if staging_file.exists():
                    staging_file.unlink()
            return job
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - started_perf) * 1000.0, 2)
            logger.error("Background PDF job %s failed: %s", job_id, exc)
            with self._lock:
                job.status = "failed"
                job.stage = "failed"
                job.error = str(exc)
                job.processing_time_ms = elapsed_ms
                job.completed_at = datetime.now(timezone.utc).isoformat()
                self._persist_job(job)
            return job

    def prepare_retry(self, job_id: str, *, user_id: str) -> ProcessingJob:
        """Reset a failed owned job back to Pending so it can be safely re-executed."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.user_id != user_id:
                raise JobNotFoundError(f"Job '{job_id}' was not found.")
            if job.status != "failed":
                raise JobStateError(
                    f"Only failed jobs can be retried (current status: '{job.status}')."
                )
            if job.retry_count >= MAX_JOB_RETRIES:
                raise JobStateError(
                    f"Maximum retry limit ({MAX_JOB_RETRIES}) reached for job '{job_id}'."
                )
            if not self._staging_path(job_id).exists():
                raise JobStateError(
                    "Staged PDF file is no longer available for retry. Please re-upload the PDF."
                )

            job.status = "pending"
            job.stage = "queued_for_retry"
            job.progress_percent = 0
            job.error = None
            job.completed_at = None
            job.retry_count += 1
            self._persist_job(job)
            return job

    def get_job(self, job_id: str, *, user_id: str) -> ProcessingJob:
        """Return one owned job record (404 for other users)."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.user_id != user_id:
                raise JobNotFoundError(f"Job '{job_id}' was not found.")
            return job

    def list_jobs(
        self,
        *,
        user_id: str,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[ProcessingJob], int]:
        """Return paginated background processing jobs owned by user_id (newest first)."""
        with self._lock:
            owned = [job for job in self._jobs.values() if job.user_id == user_id]
        owned.sort(key=lambda j: j.created_at, reverse=True)
        return owned[offset : offset + limit], len(owned)
