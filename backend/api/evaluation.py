"""Protected FastAPI routes for user-scoped RAG & Multi-Agent evaluations."""

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool

from backend.api.dependencies import get_current_user
from backend.evaluation.evaluator import (
    EvaluationNotFoundError,
    EvaluationRunner,
    EvaluationSetupError,
)
from backend.evaluation.schemas import (
    EvaluationRunListResponse,
    EvaluationRunReport,
    EvaluationRunRequest,
)
from backend.services.auth_service import AuthenticatedUser

router = APIRouter(prefix="/evaluation", tags=["Evaluation"])


def get_evaluation_runner(request: Request) -> EvaluationRunner:
    return request.app.state.evaluation_runner


@router.post(
    "/run",
    response_model=EvaluationRunReport,
    status_code=status.HTTP_201_CREATED,
    summary="Run an evaluation suite strictly over the logged-in user's documents",
)
async def run_evaluation(
    payload: EvaluationRunRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    runner: EvaluationRunner = Depends(get_evaluation_runner),
) -> EvaluationRunReport:
    try:
        return await run_in_threadpool(
            runner.run_evaluation,
            mode=payload.mode,
            top_k=payload.top_k,
            similarity_threshold=payload.similarity_threshold,
            cases=payload.cases,
            user_id=current_user.user_id,
        )
    except EvaluationSetupError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get(
    "/results",
    response_model=EvaluationRunListResponse,
    summary="List persisted evaluation run summaries owned by the logged-in user",
)
async def list_evaluation_results(
    current_user: AuthenticatedUser = Depends(get_current_user),
    runner: EvaluationRunner = Depends(get_evaluation_runner),
) -> EvaluationRunListResponse:
    return runner.list_runs(user_id=current_user.user_id)


@router.get(
    "/results/{run_id}",
    response_model=EvaluationRunReport,
    summary="Get full details for one owned evaluation run",
)
async def get_evaluation_result(
    run_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
    runner: EvaluationRunner = Depends(get_evaluation_runner),
) -> EvaluationRunReport:
    try:
        return runner.get_run(run_id, user_id=current_user.user_id)
    except EvaluationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
