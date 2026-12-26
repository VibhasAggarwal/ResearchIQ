"""Pydantic schemas for PDF document ingestion, chunking, retrieval, and RAG chat."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Phase 2: Document Ingestion, Chunking & Metadata Schemas
# ---------------------------------------------------------------------------


class PagePreview(BaseModel):
    """Extracted text and metadata for a single PDF page."""

    page_number: int = Field(..., ge=1, description="1-based page number from the source PDF.")
    char_count: int = Field(..., ge=0)
    has_text: bool
    text: str


class ChunkSchema(BaseModel):
    """A single text chunk with full provenance metadata."""

    document_id: str
    document_name: str
    page_number: int = Field(..., ge=1, description="1-based page number where this chunk originated.")
    chunk_id: str
    chunk_index: int = Field(..., ge=0, description="0-based index of the chunk within the document.")
    total_chunks: int = Field(..., ge=1)
    token_count: int = Field(..., ge=1)
    text: str


class DocumentSummary(BaseModel):
    """High-level metadata for an uploaded and processed document."""

    document_id: str
    filename: str
    file_hash: str
    file_size_bytes: int = Field(..., ge=0)
    page_count: int = Field(..., ge=1)
    chunk_count: int = Field(..., ge=0)
    status: Literal["processed", "failed"] = "processed"
    embedding_model: str
    embedding_dimension: int = Field(..., ge=1)
    embeddings_generated: bool = True
    empty_pages: list[int] = Field(default_factory=list)
    uploaded_at: datetime
    owner_id: str | None = None


class DocumentDetailResponse(DocumentSummary):
    """Detailed metadata and extracted text preview for a single document."""

    total_characters: int = Field(..., ge=0)
    chunk_size_config: int = Field(..., ge=1)
    chunk_overlap_config: int = Field(..., ge=0)
    extracted_text_preview: str
    pages: list[PagePreview] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    """Response payload for listing paginated uploaded documents."""

    documents: list[DocumentSummary] = Field(default_factory=list)
    total_documents: int = Field(..., ge=0)
    total_chunks: int = Field(..., ge=0)
    limit: int = Field(default=100, ge=1)
    offset: int = Field(default=0, ge=0)
    has_more: bool = False


class DocumentChunksResponse(BaseModel):
    """Response payload for retrieving chunks of a specific document."""

    document_id: str
    document_name: str
    total_chunks: int = Field(..., ge=0)
    embedding_model: str
    embedding_dimension: int = Field(..., ge=1)
    embeddings_generated: bool = True
    chunks: list[ChunkSchema] = Field(default_factory=list)


class DocumentUploadErrorItem(BaseModel):
    """Structured error entry for an individual failed or duplicate file upload."""

    filename: str
    status: Literal["duplicate", "rejected", "error"]
    error_code: str
    message: str
    existing_document_id: str | None = None


class UploadDocumentsResponse(BaseModel):
    """Response payload for single or batch PDF uploads."""

    documents: list[DocumentSummary] = Field(default_factory=list)
    errors: list[DocumentUploadErrorItem] = Field(default_factory=list)
    total_uploaded: int = Field(..., ge=0)
    total_failed: int = Field(..., ge=0)


class DeleteDocumentResponse(BaseModel):
    """Response payload confirming document deletion."""

    document_id: str
    filename: str
    deleted: bool = True
    message: str


# ---------------------------------------------------------------------------
# Phase 3: Retrieval, Citations, RAG Chat & Session History Schemas
# ---------------------------------------------------------------------------


class RetrievedChunkSchema(BaseModel):
    """Chunk retrieved from ChromaDB with cosine distance and similarity score."""

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    total_chunks: int = Field(..., ge=1)
    token_count: int = Field(..., ge=0)
    text: str
    distance: float = Field(
        ...,
        description="Raw ChromaDB cosine distance (lower means closer semantic match).",
    )
    similarity_score: float = Field(
        ...,
        description="Cosine similarity computed as (1 - distance), higher is more relevant.",
    )


class SourceCitation(BaseModel):
    """Verified source citation constructed strictly from retrieved chunk metadata."""

    document_id: str
    document_name: str
    page_number: int = Field(..., ge=1)
    chunk_id: str
    citation_label: str = Field(..., examples=["Research_Paper.pdf – Page 4"])
    similarity_score: float
    distance: float
    excerpt: str


class RetrievalMetadata(BaseModel):
    """Diagnostics and scoring methodology for semantic retrieval."""

    top_k: int = Field(..., ge=1)
    similarity_threshold: float
    total_candidates: int = Field(..., ge=0)
    retrieved_count: int = Field(..., ge=0)
    filtered_out_count: int = Field(..., ge=0)
    document_id_filter: str | None = None
    metric_name: str
    metric_interpretation: str
    retrieval_time_ms: float = Field(..., ge=0.0)


class ProcessingInfo(BaseModel):
    """Execution timing and model metadata for a RAG request."""

    model_name: str
    embedding_model: str
    embedding_dimension: int = Field(..., ge=1)
    retrieval_time_ms: float = Field(..., ge=0.0)
    generation_time_ms: float = Field(..., ge=0.0)
    total_time_ms: float = Field(..., ge=0.0)
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    used_history_turns: int = Field(default=0, ge=0)


class RetrieveRequest(BaseModel):
    """Request body for retrieval-only semantic search (`POST /chat/retrieve`)."""

    question: str = Field(..., min_length=1, max_length=2000)
    document_id: str | None = Field(
        default=None,
        description="Optional document_id to restrict search to a single PDF.",
    )
    top_k: int = Field(default=5, ge=1, le=20)
    similarity_threshold: float | None = Field(default=None, ge=-1.0, le=1.0)


class RetrieveResponse(BaseModel):
    """Response body for retrieval-only semantic search."""

    question: str
    retrieved_chunks: list[RetrievedChunkSchema] = Field(default_factory=list)
    retrieval_metadata: RetrievalMetadata


class ChatAskRequest(BaseModel):
    """Request body for grounded RAG question answering (`POST /chat/ask`)."""

    question: str = Field(..., min_length=1, max_length=2000)
    document_id: str | None = Field(
        default=None,
        description="Optional document_id to restrict search to a single PDF.",
    )
    top_k: int = Field(default=5, ge=1, le=20)
    session_id: str = Field(
        default="default",
        min_length=1,
        max_length=128,
        description="Session identifier used to isolate conversation history.",
    )
    similarity_threshold: float | None = Field(default=None, ge=-1.0, le=1.0)


class ChatAskResponse(BaseModel):
    """Response body for grounded RAG question answering."""

    question: str
    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunkSchema] = Field(default_factory=list)
    retrieval_metadata: RetrievalMetadata
    processing_info: ProcessingInfo
    session_id: str
    insufficient_context: bool = False


class ChatMessageSchema(BaseModel):
    """Single message stored in a session's conversation history."""

    message_id: str
    role: Literal["user", "assistant"]
    content: str
    timestamp: datetime
    sources: list[SourceCitation] = Field(default_factory=list)
    insufficient_context: bool = False
    document_id_filter: str | None = None
    mode: Literal["standard_rag", "multi_agent"] = "standard_rag"
    agent_details: dict[str, Any] | None = None


class ChatHistoryResponse(BaseModel):
    """Paginated conversation history for a single user session."""

    session_id: str
    messages: list[ChatMessageSchema] = Field(default_factory=list)
    total_messages: int = Field(..., ge=0)
    limit: int = Field(default=100, ge=1)
    offset: int = Field(default=0, ge=0)
    has_more: bool = False


class ClearHistoryResponse(BaseModel):
    """Confirmation payload when clearing a session's conversation history."""

    session_id: str
    cleared_messages: int = Field(..., ge=0)
    message: str


class RAGStatusResponse(BaseModel):
    """Diagnostic status of ChromaDB, embeddings, Gemini configuration, and retrieval defaults."""

    status: Literal["ready", "degraded"]
    chromadb: dict[str, Any]
    embedding: dict[str, Any]
    gemini: dict[str, Any]
    retrieval: dict[str, Any]
    total_documents: int = Field(..., ge=0)
