"""End-to-end Retrieval-Augmented Generation (RAG) orchestration service."""

import logging
import time

from backend.models.schemas import (
    ChatAskResponse,
    ProcessingInfo,
    RetrievalMetadata,
    RetrieveResponse,
    RetrievedChunkSchema,
    SourceCitation,
)
from backend.prompts.rag_prompts import (
    INSUFFICIENT_CONTEXT_MESSAGE,
    RAG_SYSTEM_PROMPT,
    build_rag_user_prompt,
)
from backend.services.conversation_manager import ConversationManager
from backend.services.gemini_service import GeminiService
from backend.services.retrieval_service import RetrievalResult, RetrievalService
from backend.services.vector_store import VectorSearchHit

logger = logging.getLogger(__name__)

EXCERPT_CHAR_LIMIT = 450


def _build_excerpt(text: str, limit: int = EXCERPT_CHAR_LIMIT) -> str:
    """Create a clean preview excerpt from a retrieved chunk without mid-word breaks."""
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    truncated = cleaned[:limit].rsplit(" ", 1)[0].strip()
    return f"{truncated}..."


def build_verified_citations(hits: list[VectorSearchHit]) -> list[SourceCitation]:
    """Build deterministic source citations directly from retrieved ChromaDB metadata.

    Deduplicates by `(document_id, page_number)` while keeping the highest-similarity
    retrieved excerpt per page so citations stay concise and 100% metadata-accurate.
    """
    seen_pages: set[tuple[str, int]] = set()
    citations: list[SourceCitation] = []

    for hit in hits:
        key = (hit.document_id, hit.page_number)
        if key in seen_pages:
            continue
        seen_pages.add(key)

        citations.append(
            SourceCitation(
                document_id=hit.document_id,
                document_name=hit.document_name,
                page_number=hit.page_number,
                chunk_id=hit.chunk_id,
                citation_label=f"{hit.document_name} – Page {hit.page_number}",
                similarity_score=hit.similarity_score,
                distance=hit.distance,
                excerpt=_build_excerpt(hit.text),
            )
        )

    return citations


def _to_chunk_schemas(hits: list[VectorSearchHit]) -> list[RetrievedChunkSchema]:
    return [
        RetrievedChunkSchema(
            chunk_id=hit.chunk_id,
            document_id=hit.document_id,
            document_name=hit.document_name,
            page_number=hit.page_number,
            chunk_index=hit.chunk_index,
            total_chunks=hit.total_chunks,
            token_count=hit.token_count,
            text=hit.text,
            distance=hit.distance,
            similarity_score=hit.similarity_score,
        )
        for hit in hits
    ]


def _to_retrieval_metadata(result: RetrievalResult) -> RetrievalMetadata:
    return RetrievalMetadata(
        top_k=result.top_k,
        similarity_threshold=result.similarity_threshold,
        total_candidates=result.total_candidates,
        retrieved_count=len(result.chunks),
        filtered_out_count=result.filtered_out_count,
        document_id_filter=result.document_id_filter,
        metric_name=result.metric_name,
        metric_interpretation=result.metric_interpretation,
        retrieval_time_ms=result.retrieval_time_ms,
    )


class RAGService:
    """Coordinates retrieval, prompt construction, Gemini generation, verified citations, and history."""

    def __init__(
        self,
        retrieval_service: RetrievalService,
        gemini_service: GeminiService,
        conversation_manager: ConversationManager,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.gemini_service = gemini_service
        self.conversation_manager = conversation_manager

    def retrieve_only(
        self,
        question: str,
        document_id: str | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        *,
        user_id: str | None = None,
    ) -> RetrieveResponse:
        """Perform semantic retrieval scoped strictly to user_id without calling Gemini."""
        result = self.retrieval_service.retrieve(
            question=question,
            document_id=document_id,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            user_id=user_id,
        )
        return RetrieveResponse(
            question=result.question,
            retrieved_chunks=_to_chunk_schemas(result.chunks),
            retrieval_metadata=_to_retrieval_metadata(result),
        )

    def ask(
        self,
        question: str,
        document_id: str | None = None,
        top_k: int | None = None,
        session_id: str = "default",
        similarity_threshold: float | None = None,
        *,
        user_id: str = "default",
    ) -> ChatAskResponse:
        """Execute the complete RAG workflow scoped strictly to user_id."""
        total_started = time.perf_counter()

        # 1. Retrieve relevant chunks from ChromaDB (strictly scoped to user_id)
        retrieval_result = self.retrieval_service.retrieve(
            question=question,
            document_id=document_id,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            user_id=user_id,
        )

        embedding_service = self.retrieval_service.embedding_service
        retrieval_metadata = _to_retrieval_metadata(retrieval_result)
        retrieved_chunk_schemas = _to_chunk_schemas(retrieval_result.chunks)

        # 2. Strict grounding guardrail: never fall back to general LLM knowledge when nothing relevant is retrieved
        if not retrieval_result.chunks:
            total_ms = round((time.perf_counter() - total_started) * 1000.0, 2)
            self.conversation_manager.add_message(
                session_id=session_id,
                role="user",
                content=retrieval_result.question,
                document_id_filter=document_id,
                user_id=user_id,
            )
            self.conversation_manager.add_message(
                session_id=session_id,
                role="assistant",
                content=INSUFFICIENT_CONTEXT_MESSAGE,
                sources=[],
                insufficient_context=True,
                document_id_filter=document_id,
                user_id=user_id,
            )

            logger.info(
                "RAG returned insufficient_context (no relevant chunks above threshold=%.2f)",
                retrieval_result.similarity_threshold,
            )

            return ChatAskResponse(
                question=retrieval_result.question,
                answer=INSUFFICIENT_CONTEXT_MESSAGE,
                sources=[],
                retrieved_chunks=[],
                retrieval_metadata=retrieval_metadata,
                processing_info=ProcessingInfo(
                    model_name=self.gemini_service.model_name,
                    embedding_model=embedding_service.model_name,
                    embedding_dimension=embedding_service.expected_dimension,
                    retrieval_time_ms=retrieval_result.retrieval_time_ms,
                    generation_time_ms=0.0,
                    total_time_ms=total_ms,
                    prompt_tokens=None,
                    output_tokens=None,
                    used_history_turns=0,
                ),
                session_id=session_id,
                insufficient_context=True,
            )

        # 3. Fetch recent session turns ONLY for follow-up pronoun/reference resolution
        recent_history = self.conversation_manager.get_recent_context(
            session_id,
            user_id=user_id,
        )

        # 4. Build grounded prompt from retrieved excerpts + call Gemini API
        user_prompt = build_rag_user_prompt(
            question=retrieval_result.question,
            retrieved_chunks=retrieval_result.chunks,
            history_messages=recent_history,
        )
        generation = self.gemini_service.generate_answer(
            system_prompt=RAG_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        # 5. Construct citations deterministically in application code from retrieved chunk metadata
        citations = build_verified_citations(retrieval_result.chunks)

        # 6. Persist turn in isolated user+session history
        self.conversation_manager.add_message(
            session_id=session_id,
            role="user",
            content=retrieval_result.question,
            document_id_filter=document_id,
            user_id=user_id,
        )
        self.conversation_manager.add_message(
            session_id=session_id,
            role="assistant",
            content=generation.text,
            sources=citations,
            insufficient_context=False,
            document_id_filter=document_id,
            user_id=user_id,
        )

        total_ms = round((time.perf_counter() - total_started) * 1000.0, 2)

        return ChatAskResponse(
            question=retrieval_result.question,
            answer=generation.text,
            sources=citations,
            retrieved_chunks=retrieved_chunk_schemas,
            retrieval_metadata=retrieval_metadata,
            processing_info=ProcessingInfo(
                model_name=generation.model_name,
                embedding_model=embedding_service.model_name,
                embedding_dimension=embedding_service.expected_dimension,
                retrieval_time_ms=retrieval_result.retrieval_time_ms,
                generation_time_ms=generation.latency_ms,
                total_time_ms=total_ms,
                prompt_tokens=generation.prompt_tokens,
                output_tokens=generation.output_tokens,
                used_history_turns=len(recent_history),
            ),
            session_id=session_id,
            insufficient_context=False,
        )
