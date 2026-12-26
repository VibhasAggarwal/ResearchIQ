"""Protected FastAPI route for the multi-agent research workflow (`POST /agents/execute`)."""

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool

from backend.agents.orchestrator import AgentOrchestrator
from backend.agents.schemas import AgentExecuteRequest, FinalAgentResponse
from backend.api.dependencies import get_current_user
from backend.services.auth_service import AuthenticatedUser
from backend.services.document_manager import DocumentNotFoundError
from backend.services.embedding_service import EmbeddingError
from backend.services.gemini_service import GeminiServiceError
from backend.services.retrieval_service import QueryValidationError
from backend.services.vector_store import VectorStoreError

router = APIRouter(prefix="/agents", tags=["Multi-Agent Research"])


def get_agent_orchestrator(request: Request) -> AgentOrchestrator:
    return request.app.state.agent_orchestrator


@router.post(
    "/execute",
    response_model=FinalAgentResponse,
    summary="Execute the multi-agent research workflow scoped strictly to the logged-in user",
)
async def execute_multi_agent(
    payload: AgentExecuteRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
) -> FinalAgentResponse:
    try:
        return await run_in_threadpool(
            orchestrator.execute,
            payload.question,
            document_id=payload.document_id,
            selected_document_ids=payload.selected_document_ids,
            top_k=payload.top_k,
            session_id=payload.session_id,
            similarity_threshold=payload.similarity_threshold,
            user_id=current_user.user_id,
        )
    except QueryValidationError as exc:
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
