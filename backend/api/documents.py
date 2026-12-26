"""Protected FastAPI routes for sync & async PDF uploads, background jobs, inspection, and deletion."""

from dataclasses import asdict

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from backend.api.dependencies import get_current_user
from backend.models.schemas import (
    DeleteDocumentResponse,
    DocumentChunksResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentSummary,
    DocumentUploadErrorItem,
    UploadDocumentsResponse,
)
from backend.services.auth_service import AuthenticatedUser
from backend.services.chunking_service import (
    DEFAULT_CHUNK_OVERLAP_TOKENS,
    DEFAULT_CHUNK_SIZE_TOKENS,
)
from backend.services.document_manager import (
    DocumentManager,
    DocumentNotFoundError,
    DuplicateDocumentError,
)
from backend.services.document_processor import DocumentProcessingError
from backend.services.embedding_service import EmbeddingError
from backend.services.job_manager import (
    DuplicateJobError,
    JobManager,
    JobNotFoundError,
    JobStateError,
    ProcessingJob,
)
from backend.services.vector_store import VectorStoreError

router = APIRouter(prefix="/documents", tags=["Documents"])


class ProcessingJobResponse(BaseModel):
    """Status and progress response for a background PDF processing job."""

    job_id: str
    filename: str
    file_size_bytes: int
    status: str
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


class AsyncUploadResponse(BaseModel):
    """Response returned immediately when PDFs are queued for background processing."""

    jobs: list[ProcessingJobResponse] = Field(default_factory=list)
    errors: list[DocumentUploadErrorItem] = Field(default_factory=list)
    total_queued: int = 0
    total_failed: int = 0


class JobListResponse(BaseModel):
    """Paginated list of background PDF processing jobs for the current user."""

    jobs: list[ProcessingJobResponse] = Field(default_factory=list)
    total_jobs: int = 0
    limit: int = 50
    offset: int = 0
    has_more: bool = False


def _job_to_schema(job: ProcessingJob) -> ProcessingJobResponse:
    data = asdict(job)
    data.pop("user_id", None)
    data.pop("file_hash", None)
    data.pop("chunk_size", None)
    data.pop("chunk_overlap", None)
    return ProcessingJobResponse(**data)


def get_document_manager(request: Request) -> DocumentManager:
    return request.app.state.document_manager


def get_job_manager(request: Request) -> JobManager:
    return request.app.state.job_manager


@router.post(
    "/upload",
    response_model=UploadDocumentsResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and process one or more PDF documents synchronously",
)
async def upload_documents(
    request: Request,
    files: list[UploadFile] = File(..., description="One or more PDF files to process."),
    chunk_size: int = Query(default=DEFAULT_CHUNK_SIZE_TOKENS, gt=0, le=4000),
    chunk_overlap: int = Query(default=DEFAULT_CHUNK_OVERLAP_TOKENS, ge=0, le=2000),
    current_user: AuthenticatedUser = Depends(get_current_user),
    manager: DocumentManager = Depends(get_document_manager),
) -> UploadDocumentsResponse | JSONResponse:
    """Validate, extract text, chunk, embed, and index PDFs owned strictly by current_user."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one PDF file must be provided.",
        )

    max_files = getattr(request.app.state, "max_files_per_upload", 10)
    if len(files) > max_files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Too many files uploaded at once ({len(files)}). Maximum allowed per request is {max_files}.",
        )

    if chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="chunk_overlap must be strictly smaller than chunk_size.",
        )

    uploaded_docs: list[DocumentSummary] = []
    error_items: list[DocumentUploadErrorItem] = []
    failure_statuses: list[int] = []

    for upload_file in files:
        filename = upload_file.filename or "unnamed.pdf"
        try:
            file_bytes = await upload_file.read()
        except Exception as exc:
            error_items.append(
                DocumentUploadErrorItem(
                    filename=filename,
                    status="error",
                    error_code="file_read_error",
                    message=f"Could not read uploaded file '{filename}': {exc}",
                )
            )
            failure_statuses.append(status.HTTP_400_BAD_REQUEST)
            continue
        finally:
            await upload_file.close()

        try:
            summary = await run_in_threadpool(
                manager.process_and_store,
                filename,
                file_bytes,
                chunk_size,
                chunk_overlap,
                user_id=current_user.user_id,
            )
            uploaded_docs.append(summary)
        except DuplicateDocumentError as exc:
            error_items.append(
                DocumentUploadErrorItem(
                    filename=filename,
                    status="duplicate",
                    error_code=exc.error_code,
                    message=str(exc),
                    existing_document_id=exc.existing_document_id,
                )
            )
            failure_statuses.append(exc.http_status)
        except DocumentProcessingError as exc:
            error_items.append(
                DocumentUploadErrorItem(
                    filename=filename,
                    status="rejected",
                    error_code=exc.error_code,
                    message=str(exc),
                )
            )
            failure_statuses.append(exc.http_status)
        except EmbeddingError as exc:
            error_items.append(
                DocumentUploadErrorItem(
                    filename=filename,
                    status="error",
                    error_code=exc.error_code,
                    message=str(exc),
                )
            )
            failure_statuses.append(exc.http_status)
        except VectorStoreError as exc:
            error_items.append(
                DocumentUploadErrorItem(
                    filename=filename,
                    status="error",
                    error_code="vector_store_unavailable",
                    message=f"Vector database (ChromaDB) is unavailable: {exc}",
                )
            )
            failure_statuses.append(status.HTTP_503_SERVICE_UNAVAILABLE)
        except ValueError as exc:
            error_items.append(
                DocumentUploadErrorItem(
                    filename=filename,
                    status="rejected",
                    error_code="validation_error",
                    message=str(exc),
                )
            )
            failure_statuses.append(status.HTTP_400_BAD_REQUEST)

    payload = UploadDocumentsResponse(
        documents=uploaded_docs,
        errors=error_items,
        total_uploaded=len(uploaded_docs),
        total_failed=len(error_items),
    )

    if uploaded_docs and not error_items:
        return payload

    if uploaded_docs and error_items:
        return JSONResponse(
            status_code=status.HTTP_207_MULTI_STATUS,
            content=payload.model_dump(mode="json"),
        )

    unique_statuses = set(failure_statuses)
    if len(unique_statuses) == 1:
        resolved_status = next(iter(unique_statuses))
    elif status.HTTP_503_SERVICE_UNAVAILABLE in unique_statuses:
        resolved_status = status.HTTP_503_SERVICE_UNAVAILABLE
    else:
        resolved_status = status.HTTP_400_BAD_REQUEST

    detail_message = (
        error_items[0].message
        if len(error_items) == 1
        else "; ".join(f"{item.filename}: {item.message}" for item in error_items)
    )
    body = payload.model_dump(mode="json")
    body["detail"] = detail_message
    return JSONResponse(status_code=resolved_status, content=body)


@router.post(
    "/upload-async",
    response_model=AsyncUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue one or more PDFs for non-blocking background processing",
)
async def upload_documents_async(
    request: Request,
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(..., description="One or more PDF files to queue."),
    chunk_size: int = Query(default=DEFAULT_CHUNK_SIZE_TOKENS, gt=0, le=4000),
    chunk_overlap: int = Query(default=DEFAULT_CHUNK_OVERLAP_TOKENS, ge=0, le=2000),
    current_user: AuthenticatedUser = Depends(get_current_user),
    job_manager: JobManager = Depends(get_job_manager),
) -> AsyncUploadResponse | JSONResponse:
    """Validate, stage, and queue PDFs in FastAPI BackgroundTasks without blocking API requests."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one PDF file must be provided.",
        )

    max_files = getattr(request.app.state, "max_files_per_upload", 10)
    if len(files) > max_files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Too many files uploaded at once ({len(files)}). Maximum allowed per request is {max_files}.",
        )

    if chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="chunk_overlap must be strictly smaller than chunk_size.",
        )

    queued_jobs: list[ProcessingJobResponse] = []
    error_items: list[DocumentUploadErrorItem] = []
    failure_statuses: list[int] = []

    for upload_file in files:
        filename = upload_file.filename or "unnamed.pdf"
        try:
            file_bytes = await upload_file.read()
        except Exception as exc:
            error_items.append(
                DocumentUploadErrorItem(
                    filename=filename,
                    status="error",
                    error_code="file_read_error",
                    message=f"Could not read uploaded file '{filename}': {exc}",
                )
            )
            failure_statuses.append(status.HTTP_400_BAD_REQUEST)
            continue
        finally:
            await upload_file.close()

        try:
            job = await run_in_threadpool(
                job_manager.enqueue_pdf,
                user_id=current_user.user_id,
                filename=filename,
                file_bytes=file_bytes,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            background_tasks.add_task(job_manager.execute_job, job.job_id)
            queued_jobs.append(_job_to_schema(job))
        except (DuplicateJobError, DuplicateDocumentError) as exc:
            error_items.append(
                DocumentUploadErrorItem(
                    filename=filename,
                    status="duplicate",
                    error_code=exc.error_code,
                    message=str(exc),
                    existing_document_id=exc.existing_document_id,
                )
            )
            failure_statuses.append(exc.http_status)
        except DocumentProcessingError as exc:
            error_items.append(
                DocumentUploadErrorItem(
                    filename=filename,
                    status="rejected",
                    error_code=exc.error_code,
                    message=str(exc),
                )
            )
            failure_statuses.append(exc.http_status)
        except ValueError as exc:
            error_items.append(
                DocumentUploadErrorItem(
                    filename=filename,
                    status="rejected",
                    error_code="validation_error",
                    message=str(exc),
                )
            )
            failure_statuses.append(status.HTTP_400_BAD_REQUEST)

    payload = AsyncUploadResponse(
        jobs=queued_jobs,
        errors=error_items,
        total_queued=len(queued_jobs),
        total_failed=len(error_items),
    )

    if queued_jobs and not error_items:
        return payload

    if queued_jobs and error_items:
        return JSONResponse(
            status_code=status.HTTP_207_MULTI_STATUS,
            content=payload.model_dump(mode="json"),
        )

    unique_statuses = set(failure_statuses)
    resolved_status = (
        next(iter(unique_statuses)) if len(unique_statuses) == 1 else status.HTTP_400_BAD_REQUEST
    )
    detail_message = (
        error_items[0].message
        if len(error_items) == 1
        else "; ".join(f"{item.filename}: {item.message}" for item in error_items)
    )
    body = payload.model_dump(mode="json")
    body["detail"] = detail_message
    return JSONResponse(status_code=resolved_status, content=body)


@router.get(
    "/jobs",
    response_model=JobListResponse,
    summary="List background PDF processing jobs for the logged-in user",
)
async def list_processing_jobs(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: AuthenticatedUser = Depends(get_current_user),
    job_manager: JobManager = Depends(get_job_manager),
) -> JobListResponse:
    jobs, total = job_manager.list_jobs(
        user_id=current_user.user_id,
        limit=limit,
        offset=offset,
    )
    return JobListResponse(
        jobs=[_job_to_schema(j) for j in jobs],
        total_jobs=total,
        limit=limit,
        offset=offset,
        has_more=(offset + len(jobs)) < total,
    )


@router.get(
    "/jobs/{job_id}",
    response_model=ProcessingJobResponse,
    summary="Check status and progress of a single background PDF processing job",
)
async def get_processing_job(
    job_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
    job_manager: JobManager = Depends(get_job_manager),
) -> ProcessingJobResponse:
    try:
        job = job_manager.get_job(job_id, user_id=current_user.user_id)
        return _job_to_schema(job)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/jobs/{job_id}/retry",
    response_model=ProcessingJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Safely retry a failed background PDF processing job",
)
async def retry_processing_job(
    job_id: str,
    background_tasks: BackgroundTasks,
    current_user: AuthenticatedUser = Depends(get_current_user),
    job_manager: JobManager = Depends(get_job_manager),
) -> ProcessingJobResponse:
    try:
        job = job_manager.prepare_retry(job_id, user_id=current_user.user_id)
        background_tasks.add_task(job_manager.execute_job, job.job_id)
        return _job_to_schema(job)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except JobStateError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List uploaded documents owned by the logged-in user (paginated)",
)
async def list_documents(
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: AuthenticatedUser = Depends(get_current_user),
    manager: DocumentManager = Depends(get_document_manager),
) -> DocumentListResponse:
    return manager.list_documents(
        user_id=current_user.user_id,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentDetailResponse,
    summary="Get document details and text preview (owner only)",
)
async def get_document(
    document_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
    manager: DocumentManager = Depends(get_document_manager),
) -> DocumentDetailResponse:
    try:
        return manager.get_document(document_id, user_id=current_user.user_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/{document_id}/chunks",
    response_model=DocumentChunksResponse,
    summary="Get chunks for an owned document",
)
async def get_document_chunks(
    document_id: str,
    page_number: int | None = Query(default=None, ge=1),
    current_user: AuthenticatedUser = Depends(get_current_user),
    manager: DocumentManager = Depends(get_document_manager),
) -> DocumentChunksResponse:
    try:
        return manager.get_document_chunks(
            document_id,
            page_number=page_number,
            user_id=current_user.user_id,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete(
    "/{document_id}",
    response_model=DeleteDocumentResponse,
    summary="Delete an owned document and all associated processed data & vectors",
)
async def delete_document(
    document_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
    manager: DocumentManager = Depends(get_document_manager),
) -> DeleteDocumentResponse:
    try:
        return manager.delete_document(document_id, user_id=current_user.user_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
