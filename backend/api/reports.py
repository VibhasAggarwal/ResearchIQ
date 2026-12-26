"""Protected FastAPI routes for user-isolated grounded Research Reports."""

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from backend.api.dependencies import get_current_user
from backend.services.auth_service import AuthenticatedUser
from backend.services.document_manager import DocumentNotFoundError
from backend.services.embedding_service import EmbeddingError
from backend.services.gemini_service import GeminiServiceError
from backend.services.report_service import (
    ReportGenerationError,
    ReportNotFoundError,
    ReportService,
    ResearchReportListResponse,
    ResearchReportSchema,
)
from backend.services.vector_store import VectorStoreError

router = APIRouter(prefix="/reports", tags=["Research Reports"])


class GenerateReportRequest(BaseModel):
    topic: str = Field(..., min_length=3, max_length=1000)
    title: str | None = Field(default=None, max_length=160)
    selected_document_ids: list[str] | None = None
    top_k: int = Field(default=8, ge=1, le=20)


class DeleteReportResponse(BaseModel):
    report_id: str
    deleted: bool = True


def get_report_service(request: Request) -> ReportService:
    return request.app.state.report_service


@router.post(
    "/generate",
    response_model=ResearchReportSchema,
    status_code=status.HTTP_201_CREATED,
    summary="Generate and save a grounded research report over owned PDFs",
)
async def generate_report(
    payload: GenerateReportRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ReportService = Depends(get_report_service),
) -> ResearchReportSchema:
    try:
        return await run_in_threadpool(
            service.generate_report,
            user_id=current_user.user_id,
            topic=payload.topic,
            title=payload.title,
            selected_document_ids=payload.selected_document_ids,
            top_k=payload.top_k,
        )
    except ReportGenerationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except GeminiServiceError as exc:
        raise HTTPException(status_code=exc.http_status, detail=str(exc)) from exc
    except EmbeddingError as exc:
        raise HTTPException(status_code=exc.http_status, detail=str(exc)) from exc
    except VectorStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Vector database (ChromaDB) is unavailable: {exc}",
        ) from exc


@router.get(
    "",
    response_model=ResearchReportListResponse,
    summary="List saved research reports owned by the logged-in user",
)
async def list_reports(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ReportService = Depends(get_report_service),
) -> ResearchReportListResponse:
    return service.list_reports(
        user_id=current_user.user_id,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{report_id}",
    response_model=ResearchReportSchema,
    summary="Retrieve a saved research report (owner only)",
)
async def get_report(
    report_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ReportService = Depends(get_report_service),
) -> ResearchReportSchema:
    try:
        return service.get_report(report_id, user_id=current_user.user_id)
    except ReportNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete(
    "/{report_id}",
    response_model=DeleteReportResponse,
    summary="Delete a saved research report (owner only)",
)
async def delete_report(
    report_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: ReportService = Depends(get_report_service),
) -> DeleteReportResponse:
    try:
        service.delete_report(report_id, user_id=current_user.user_id)
        return DeleteReportResponse(report_id=report_id, deleted=True)
    except ReportNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
