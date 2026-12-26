"""Health check API router."""

from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter(tags=["Health"])


class HealthResponse(BaseModel):
    """Schema for the backend health-check response."""

    status: str = Field(..., examples=["ok"])
    service: str = Field(..., examples=["ResearchIQ Backend"])
    version: str = Field(..., examples=["0.1.0"])
    message: str = Field(..., examples=["ResearchIQ backend is running."])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check backend health",
    description="Returns a JSON payload confirming that the ResearchIQ backend is running.",
)
async def health_check() -> HealthResponse:
    """Confirm that the FastAPI backend service is operational."""
    return HealthResponse(
        status="ok",
        service="ResearchIQ Backend",
        version="0.1.0",
        message="ResearchIQ backend is running.",
    )
