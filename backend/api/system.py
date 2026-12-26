"""System health (`GET /system/status`) and operational telemetry (`GET /system/metrics`)."""

from datetime import datetime, timezone
import time
from typing import Any

from fastapi import APIRouter, Depends, Request

from backend.api.dependencies import get_current_user
from backend.evaluation.schemas import SystemStatusResponse
from backend.services.auth_service import AuthenticatedUser

router = APIRouter(prefix="/system", tags=["Monitoring"])


@router.get(
    "/status",
    response_model=SystemStatusResponse,
    summary="Check live operational status of all ResearchIQ components",
)
async def get_system_status(request: Request) -> SystemStatusResponse:
    """Report actual status of FastAPI, Gemini, Embeddings, ChromaDB, Storage, and Auth.

    Never exposes API keys, credentials, host paths, or sensitive user content.
    """
    app_state = request.app.state
    started_perf = getattr(app_state, "started_perf", time.perf_counter())
    uptime_seconds = round(max(0.0, time.perf_counter() - started_perf), 2)

    auth_status = app_state.auth_service.get_status()
    fastapi_status = {
        "status": "ready",
        "version": request.app.version,
        "uptime_seconds": uptime_seconds,
        "auth_store": auth_status.get("status", "ready"),
    }
    gemini_status = app_state.gemini_service.get_status()
    embedding_status = app_state.retrieval_service.embedding_service.get_status()
    chroma_status = app_state.vector_store.get_status()
    doc_storage_status = app_state.document_manager.get_storage_status()
    eval_storage_status = app_state.evaluation_runner.get_storage_status()

    critical_unavailable = (
        chroma_status.get("status") != "ready"
        or doc_storage_status.get("status") != "ready"
        or auth_status.get("status") != "ready"
    )
    degraded = (
        not gemini_status.get("configured")
        or embedding_status.get("status") != "ready"
        or eval_storage_status.get("status") != "ready"
    )

    if critical_unavailable:
        overall = "unhealthy"
    elif degraded:
        overall = "degraded"
    else:
        overall = "healthy"

    return SystemStatusResponse(
        overall_status=overall,  # type: ignore[arg-type]
        checked_at=datetime.now(timezone.utc),
        fastapi=fastapi_status,
        gemini=gemini_status,
        embedding=embedding_status,
        chromadb=chroma_status,
        document_storage=doc_storage_status,
        evaluation_storage=eval_storage_status,
    )


@router.get(
    "/metrics",
    summary="Retrieve live application request, latency, and error telemetry",
)
async def get_system_metrics(
    request: Request,
    _: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    """Return live operational counters and latencies (authenticated; zero user content/secrets)."""
    return request.app.state.metrics_collector.snapshot()
