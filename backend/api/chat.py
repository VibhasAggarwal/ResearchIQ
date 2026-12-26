"""Protected FastAPI routes for user-isolated RAG Q&A, retrieval, paginated history, and RAG status."""

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.concurrency import run_in_threadpool

from backend.api.dependencies import get_current_user
from backend.models.schemas import (
    ChatAskRequest,
    ChatAskResponse,
    ChatHistoryResponse,
    ClearHistoryResponse,
    RAGStatusResponse,
    RetrieveRequest,
    RetrieveResponse,
)
from backend.services.auth_service import AuthenticatedUser
from backend.services.conversation_manager import ConversationManager
from backend.services.document_manager import DocumentManager, DocumentNotFoundError
from backend.services.embedding_service import EmbeddingError
from backend.services.gemini_service import GeminiService, GeminiServiceError
from backend.services.rag_service import RAGService
from backend.services.retrieval_service import QueryValidationError, RetrievalService
from backend.services.vector_store import VectorStore, VectorStoreError

router = APIRouter(tags=["RAG & Chat"])


def get_rag_service(request: Request) -> RAGService:
    return request.app.state.rag_service


def get_conversation_manager(request: Request) -> ConversationManager:
    return request.app.state.conversation_manager


def get_vector_store(request: Request) -> VectorStore:
    return request.app.state.vector_store


def get_gemini_service(request: Request) -> GeminiService:
    return request.app.state.gemini_service


def get_retrieval_service(request: Request) -> RetrievalService:
    return request.app.state.retrieval_service


def get_document_manager(request: Request) -> DocumentManager:
    return request.app.state.document_manager


@router.post(
    "/chat/ask",
    response_model=ChatAskResponse,
    summary="Ask a question grounded strictly in the logged-in user's PDFs",
)
async def ask_question(
    payload: ChatAskRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    rag_service: RAGService = Depends(get_rag_service),
) -> ChatAskResponse:
    try:
        return await run_in_threadpool(
            rag_service.ask,
            payload.question,
            payload.document_id,
            payload.top_k,
            payload.session_id,
            payload.similarity_threshold,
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


@router.post(
    "/chat/retrieve",
    response_model=RetrieveResponse,
    summary="Retrieve relevant chunks strictly from the logged-in user's PDFs",
)
async def retrieve_chunks(
    payload: RetrieveRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    rag_service: RAGService = Depends(get_rag_service),
) -> RetrieveResponse:
    try:
        return await run_in_threadpool(
            rag_service.retrieve_only,
            payload.question,
            payload.document_id,
            payload.top_k,
            payload.similarity_threshold,
            user_id=current_user.user_id,
        )
    except QueryValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except EmbeddingError as exc:
        raise HTTPException(status_code=exc.http_status, detail=str(exc)) from exc
    except VectorStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Vector database (ChromaDB) is unavailable: {exc}",
        ) from exc


@router.get(
    "/chat/history",
    response_model=ChatHistoryResponse,
    summary="Get paginated conversation history for the logged-in user's session",
)
async def get_chat_history(
    session_id: str = Query(default="default", min_length=1, max_length=128),
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: AuthenticatedUser = Depends(get_current_user),
    conversation_manager: ConversationManager = Depends(get_conversation_manager),
) -> ChatHistoryResponse:
    total = conversation_manager.count_history(session_id, user_id=current_user.user_id)
    messages = conversation_manager.get_history(
        session_id,
        user_id=current_user.user_id,
        limit=limit,
        offset=offset,
    )
    return ChatHistoryResponse(
        session_id=session_id,
        messages=messages,
        total_messages=total,
        limit=limit,
        offset=offset,
        has_more=(offset + len(messages)) < total,
    )


@router.delete(
    "/chat/history",
    response_model=ClearHistoryResponse,
    summary="Clear conversation history for the logged-in user's session",
)
async def clear_chat_history(
    session_id: str = Query(default="default", min_length=1, max_length=128),
    current_user: AuthenticatedUser = Depends(get_current_user),
    conversation_manager: ConversationManager = Depends(get_conversation_manager),
) -> ClearHistoryResponse:
    cleared = conversation_manager.clear_history(session_id, user_id=current_user.user_id)
    return ClearHistoryResponse(
        session_id=session_id,
        cleared_messages=cleared,
        message=f"Cleared {cleared} message(s) for session '{session_id}'.",
    )


@router.get(
    "/rag/status",
    response_model=RAGStatusResponse,
    summary="Inspect user-scoped ChromaDB, embedding, and Gemini readiness",
)
async def get_rag_status(
    current_user: AuthenticatedUser = Depends(get_current_user),
    vector_store: VectorStore = Depends(get_vector_store),
    gemini_service: GeminiService = Depends(get_gemini_service),
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
    document_manager: DocumentManager = Depends(get_document_manager),
) -> RAGStatusResponse:
    chroma_status = dict(vector_store.get_status())
    if chroma_status.get("status") == "ready":
        chroma_status["total_indexed_chunks"] = vector_store.count_filtered(
            user_id=current_user.user_id
        )
    gemini_status = gemini_service.get_status()
    embedding_service = retrieval_service.embedding_service
    docs_summary = document_manager.list_documents(user_id=current_user.user_id)

    overall_status = (
        "ready"
        if chroma_status.get("status") == "ready" and gemini_status.get("configured")
        else "degraded"
    )

    return RAGStatusResponse(
        status=overall_status,
        chromadb=chroma_status,
        embedding={
            "model_name": embedding_service.model_name,
            "expected_dimension": embedding_service.expected_dimension,
            "loaded": embedding_service.is_loaded,
            "batch_size": embedding_service.batch_size,
        },
        gemini=gemini_status,
        retrieval={
            "default_top_k": retrieval_service.default_top_k,
            "similarity_threshold": retrieval_service.similarity_threshold,
            "metric_name": "cosine_similarity",
            "distance_metric": "cosine_distance",
        },
        total_documents=docs_summary.total_documents,
    )
