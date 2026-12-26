"""Document manager enforcing per-user ownership, pagination, progress callbacks, and storage consistency."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any

from backend.models.schemas import (
    ChunkSchema,
    DeleteDocumentResponse,
    DocumentChunksResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentSummary,
    PagePreview,
)
from backend.services.chunking_service import (
    ChunkingService,
    DEFAULT_CHUNK_OVERLAP_TOKENS,
    DEFAULT_CHUNK_SIZE_TOKENS,
)
from backend.services.document_processor import (
    DocumentProcessingError,
    DocumentProcessor,
    compute_sha256,
)
from backend.services.embedding_service import EmbeddingService
from backend.services.vector_store import VectorStore

logger = logging.getLogger(__name__)

DEFAULT_STORAGE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
PREVIEW_CHAR_LIMIT = 4000
DEFAULT_OWNER_ID = "default"

ProgressCallback = Callable[[str, int], None]


class DuplicateDocumentError(DocumentProcessingError):
    """Raised when a user uploads a PDF with the same SHA-256 hash they already own."""

    error_code = "duplicate_document"
    http_status = 409

    def __init__(self, message: str, existing_document_id: str, existing_filename: str) -> None:
        super().__init__(message)
        self.existing_document_id = existing_document_id
        self.existing_filename = existing_filename


class DocumentNotFoundError(Exception):
    """Raised when a requested document ID does not exist or is not owned by the user."""


@dataclass
class StoredDocumentRecord:
    """In-memory and intermediate on-disk representation of a processed document."""

    document_id: str
    filename: str
    file_hash: str
    file_size_bytes: int
    page_count: int
    empty_pages: list[int]
    total_characters: int
    status: str
    embedding_model: str
    embedding_dimension: int
    chunk_size_config: int
    chunk_overlap_config: int
    uploaded_at: str
    pages: list[dict[str, Any]]
    chunks: list[dict[str, Any]]
    embeddings: list[list[float]]
    user_id: str = DEFAULT_OWNER_ID

    def to_summary(self) -> DocumentSummary:
        """Convert to a DocumentSummary API response model."""
        return DocumentSummary(
            document_id=self.document_id,
            filename=self.filename,
            file_hash=self.file_hash,
            file_size_bytes=self.file_size_bytes,
            page_count=self.page_count,
            chunk_count=len(self.chunks),
            status="processed" if self.status == "processed" else "failed",
            embedding_model=self.embedding_model,
            embedding_dimension=self.embedding_dimension,
            embeddings_generated=len(self.embeddings) == len(self.chunks) and len(self.chunks) > 0,
            empty_pages=list(self.empty_pages),
            uploaded_at=datetime.fromisoformat(self.uploaded_at),
            owner_id=self.user_id,
        )

    def to_detail(self) -> DocumentDetailResponse:
        """Convert to a DocumentDetailResponse including page previews."""
        full_text_parts = [
            f"--- Page {page['page_number']} ---\n{page['text']}"
            for page in self.pages
            if page.get("has_text")
        ]
        combined = "\n\n".join(full_text_parts)
        preview = (
            combined[:PREVIEW_CHAR_LIMIT]
            + "\n\n[Preview truncated — inspect individual pages or chunks for full text.]"
            if len(combined) > PREVIEW_CHAR_LIMIT
            else combined
        )

        summary = self.to_summary()
        return DocumentDetailResponse(
            **summary.model_dump(),
            total_characters=self.total_characters,
            chunk_size_config=self.chunk_size_config,
            chunk_overlap_config=self.chunk_overlap_config,
            extracted_text_preview=preview,
            pages=[PagePreview(**page) for page in self.pages],
        )


class DocumentManager:
    """Manages multi-user PDF ingestion, local persistence, orphan recovery, and ChromaDB sync."""

    def __init__(
        self,
        processor: DocumentProcessor | None = None,
        chunker: ChunkingService | None = None,
        embedding_service: EmbeddingService | None = None,
        storage_dir: Path | None = None,
        vector_store: VectorStore | None = None,
        metrics_collector: Any | None = None,
    ) -> None:
        self.processor = processor or DocumentProcessor()
        self.chunker = chunker or ChunkingService()
        self.embedding_service = embedding_service or EmbeddingService()
        self.storage_dir = Path(storage_dir) if storage_dir is not None else DEFAULT_STORAGE_DIR
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store = vector_store
        self.metrics_collector = metrics_collector

        self._lock = threading.RLock()
        self._documents: dict[str, StoredDocumentRecord] = {}
        self._hash_index: dict[tuple[str, str], str] = {}

        self._load_existing_records()

    def _record_path(self, document_id: str) -> Path:
        if (
            not document_id
            or "\x00" in document_id
            or "/" in document_id
            or "\\" in document_id
            or ".." in document_id
        ):
            raise DocumentNotFoundError("Invalid document identifier.")
        base = self.storage_dir.resolve()
        candidate = (base / f"{document_id}.json").resolve()
        if candidate.parent != base:
            raise DocumentNotFoundError("Invalid document identifier.")
        return candidate

    def _load_existing_records(self) -> None:
        """Reload processed JSON documents, clean partial temp files, and reconcile ChromaDB."""
        with self._lock:
            # Clean any leftover partial .tmp files from crashed writes
            for tmp_file in self.storage_dir.glob("*.json.tmp"):
                try:
                    tmp_file.unlink()
                except OSError:
                    pass

            for file_path in sorted(self.storage_dir.glob("*.json")):
                try:
                    raw = json.loads(file_path.read_text(encoding="utf-8"))
                    if "user_id" not in raw:
                        raw["user_id"] = "legacy"
                    record = StoredDocumentRecord(**raw)
                except (OSError, json.JSONDecodeError, TypeError):
                    continue
                self._documents[record.document_id] = record
                self._hash_index[(record.user_id, record.file_hash)] = record.document_id

            self.reconcile_storage()

    def reconcile_storage(self) -> dict[str, int]:
        """Keep disk metadata and ChromaDB vectors strictly consistent (backfill missing, prune orphans)."""
        backfilled = 0
        pruned_orphans = 0
        cleaned_tmp = 0

        with self._lock:
            for tmp_file in self.storage_dir.glob("*.json.tmp"):
                try:
                    tmp_file.unlink()
                    cleaned_tmp += 1
                except OSError:
                    pass

            if self.vector_store is None:
                return {
                    "backfilled_chunks": 0,
                    "pruned_orphan_documents": 0,
                    "cleaned_temp_files": cleaned_tmp,
                }

            # 1. Backfill valid disk documents missing from ChromaDB
            for record in self._documents.values():
                if record.chunks and len(record.embeddings) == len(record.chunks):
                    try:
                        inserted, _ = self.vector_store.add_chunks(
                            record.chunks,
                            record.embeddings,
                            user_id=record.user_id,
                        )
                        backfilled += inserted
                    except Exception as exc:
                        logger.warning(
                            "Could not backfill document '%s' into ChromaDB: %s",
                            record.document_id,
                            exc,
                        )

            # 2. Prune orphaned vectors in ChromaDB that no longer have a valid metadata record
            try:
                stored_doc_ids = self.vector_store.get_stored_document_ids()
                orphan_ids = stored_doc_ids - set(self._documents.keys())
                for orphan_id in orphan_ids:
                    self.vector_store.delete_document(orphan_id)
                    pruned_orphans += 1
                    logger.warning(
                        "Pruned orphaned ChromaDB vectors for missing document_id=%s",
                        orphan_id,
                    )
            except Exception as exc:
                logger.warning("Orphan vector reconciliation skipped due to error: %s", exc)

        return {
            "backfilled_chunks": backfilled,
            "pruned_orphan_documents": pruned_orphans,
            "cleaned_temp_files": cleaned_tmp,
        }

    def _persist_record(self, record: StoredDocumentRecord) -> None:
        """Write processed document metadata, chunks, and embeddings atomically to disk."""
        target = self._record_path(record.document_id)
        tmp_target = target.with_suffix(".json.tmp")
        payload = json.dumps(asdict(record), ensure_ascii=False)
        tmp_target.write_text(payload, encoding="utf-8")
        tmp_target.replace(target)

    def _get_owned_record(
        self,
        document_id: str,
        user_id: str | None = None,
    ) -> StoredDocumentRecord:
        with self._lock:
            record = self._documents.get(document_id)
        if record is None:
            raise DocumentNotFoundError(f"Document '{document_id}' was not found.")
        if user_id is not None and record.user_id != user_id:
            raise DocumentNotFoundError(f"Document '{document_id}' was not found.")
        return record

    def has_document(self, document_id: str, user_id: str | None = None) -> bool:
        """Return True if document_id exists (and belongs to user_id when provided)."""
        with self._lock:
            record = self._documents.get(document_id)
        if record is None:
            return False
        if user_id is not None and record.user_id != user_id:
            return False
        return True

    def find_duplicate_by_hash(
        self,
        file_hash: str,
        *,
        user_id: str = DEFAULT_OWNER_ID,
    ) -> StoredDocumentRecord | None:
        """Check whether the given user already has a processed document matching file_hash."""
        with self._lock:
            existing_id = self._hash_index.get((user_id, file_hash))
            if existing_id is not None:
                return self._documents.get(existing_id)
        return None

    def process_and_store(
        self,
        filename: str,
        file_bytes: bytes,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        *,
        user_id: str = DEFAULT_OWNER_ID,
        progress_callback: ProgressCallback | None = None,
    ) -> DocumentSummary:
        """Validate, deduplicate, extract, chunk, embed, and store one PDF document for user_id."""
        total_started = time.perf_counter()

        def _notify(stage: str, pct: int) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(stage, pct)
                except Exception:
                    pass

        try:
            _notify("validating", 5)
            clean_name = self.processor.validate_upload(filename, file_bytes)
            effective_chunk_size = (
                DEFAULT_CHUNK_SIZE_TOKENS if chunk_size is None else chunk_size
            )
            effective_chunk_overlap = (
                DEFAULT_CHUNK_OVERLAP_TOKENS if chunk_overlap is None else chunk_overlap
            )
            self.chunker.validate_config(
                chunk_size=effective_chunk_size,
                chunk_overlap=effective_chunk_overlap,
            )

            file_hash = compute_sha256(file_bytes)

            # Fast-path per-user duplicate check before extraction or embedding generation
            existing_doc = self.find_duplicate_by_hash(file_hash, user_id=user_id)
            if existing_doc is not None:
                raise DuplicateDocumentError(
                    message=(
                        f"'{clean_name}' is a duplicate of already uploaded document "
                        f"'{existing_doc.filename}' (SHA-256 match). Skipped reprocessing."
                    ),
                    existing_document_id=existing_doc.document_id,
                    existing_filename=existing_doc.filename,
                )

            # 1. Extract text with PyMuPDF (preserving 1-based page numbers)
            _notify("extracting", 20)
            extracted = self.processor.extract_document(filename=clean_name, file_bytes=file_bytes)

            # 2. Split into page-bounded overlapping chunks
            _notify("chunking", 45)
            chunks = self.chunker.chunk_document(
                extracted_doc=extracted,
                chunk_size=effective_chunk_size,
                chunk_overlap=effective_chunk_overlap,
            )

            # 3. Generate batch embeddings for all chunks using Sentence Transformers
            _notify("embedding", 65)
            emb_started = time.perf_counter()
            chunk_texts = [chunk.text for chunk in chunks]
            embeddings = self.embedding_service.embed_texts(chunk_texts)
            emb_ms = round((time.perf_counter() - emb_started) * 1000.0, 2)

            chunk_dicts = [{**asdict(chunk), "user_id": user_id} for chunk in chunks]
            record = StoredDocumentRecord(
                document_id=extracted.document_id,
                filename=extracted.filename,
                file_hash=extracted.file_hash,
                file_size_bytes=extracted.file_size_bytes,
                page_count=extracted.page_count,
                empty_pages=list(extracted.empty_pages),
                total_characters=extracted.total_characters,
                status="processed",
                embedding_model=self.embedding_service.model_name,
                embedding_dimension=self.embedding_service.expected_dimension,
                chunk_size_config=effective_chunk_size,
                chunk_overlap_config=effective_chunk_overlap,
                uploaded_at=datetime.now(timezone.utc).isoformat(),
                pages=[asdict(page) for page in extracted.pages],
                chunks=chunk_dicts,
                embeddings=embeddings,
                user_id=user_id,
            )

            # 4. Atomic multi-store commit with rollback on partial failure
            _notify("indexing", 88)
            with self._lock:
                existing_id = self._hash_index.get((user_id, file_hash))
                if existing_id is not None and existing_id in self._documents:
                    existing_doc = self._documents[existing_id]
                    raise DuplicateDocumentError(
                        message=(
                            f"'{clean_name}' is a duplicate of already uploaded document "
                            f"'{existing_doc.filename}' (SHA-256 match). Skipped reprocessing."
                        ),
                        existing_document_id=existing_doc.document_id,
                        existing_filename=existing_doc.filename,
                    )

                if self.vector_store is not None:
                    self.vector_store.add_chunks(
                        record.chunks,
                        record.embeddings,
                        user_id=user_id,
                    )

                try:
                    self._persist_record(record)
                except Exception:
                    if self.vector_store is not None:
                        try:
                            self.vector_store.delete_document(record.document_id, user_id=user_id)
                        except Exception:
                            logger.exception(
                                "Rollback of ChromaDB chunks failed for document_id=%s",
                                record.document_id,
                            )
                    raise

                self._documents[record.document_id] = record
                self._hash_index[(user_id, record.file_hash)] = record.document_id

            total_ms = round((time.perf_counter() - total_started) * 1000.0, 2)
            if self.metrics_collector is not None:
                self.metrics_collector.record_document_processing(
                    success=True,
                    total_ms=total_ms,
                    embedding_ms=emb_ms,
                )
            _notify("completed", 100)
            return record.to_summary()
        except Exception:
            if self.metrics_collector is not None:
                self.metrics_collector.record_document_processing(
                    success=False,
                    total_ms=round((time.perf_counter() - total_started) * 1000.0, 2),
                )
            raise

    def list_documents(
        self,
        *,
        user_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> DocumentListResponse:
        """Return paginated summaries for stored documents owned by user_id."""
        with self._lock:
            records = [
                record
                for record in self._documents.values()
                if user_id is None or record.user_id == user_id
            ]
        summaries = [record.to_summary() for record in records]
        summaries.sort(key=lambda doc: doc.uploaded_at, reverse=True)

        total_docs = len(summaries)
        total_chunks = sum(doc.chunk_count for doc in summaries)
        page_slice = summaries[offset : offset + limit]

        return DocumentListResponse(
            documents=page_slice,
            total_documents=total_docs,
            total_chunks=total_chunks,
            limit=limit,
            offset=offset,
            has_more=(offset + len(page_slice)) < total_docs,
        )

    def get_document(
        self,
        document_id: str,
        *,
        user_id: str | None = None,
    ) -> DocumentDetailResponse:
        """Return detailed metadata and extracted text preview for one owned document."""
        record = self._get_owned_record(document_id, user_id=user_id)
        return record.to_detail()

    def get_document_chunks(
        self,
        document_id: str,
        page_number: int | None = None,
        *,
        user_id: str | None = None,
    ) -> DocumentChunksResponse:
        """Return chunks for one owned document (optionally filtered by 1-based page)."""
        record = self._get_owned_record(document_id, user_id=user_id)

        chunks = [
            ChunkSchema(
                document_id=chunk["document_id"],
                document_name=chunk["document_name"],
                page_number=chunk["page_number"],
                chunk_id=chunk["chunk_id"],
                chunk_index=chunk["chunk_index"],
                total_chunks=chunk["total_chunks"],
                token_count=chunk["token_count"],
                text=chunk["text"],
            )
            for chunk in record.chunks
        ]
        if page_number is not None:
            chunks = [chunk for chunk in chunks if chunk.page_number == page_number]

        return DocumentChunksResponse(
            document_id=record.document_id,
            document_name=record.filename,
            total_chunks=len(chunks),
            embedding_model=record.embedding_model,
            embedding_dimension=record.embedding_dimension,
            embeddings_generated=len(record.embeddings) == len(record.chunks) and len(record.chunks) > 0,
            chunks=chunks,
        )

    def get_document_embeddings(
        self,
        document_id: str,
        *,
        user_id: str | None = None,
    ) -> list[list[float]]:
        """Return stored embedding vectors for an owned document."""
        record = self._get_owned_record(document_id, user_id=user_id)
        return [list(vec) for vec in record.embeddings]

    def get_storage_status(self) -> dict[str, Any]:
        """Verify local document storage directory accessibility without exposing raw host paths."""
        try:
            exists = self.storage_dir.exists() and self.storage_dir.is_dir()
            writable = False
            if exists:
                probe = self.storage_dir / ".healthcheck.tmp"
                probe.write_text("ok", encoding="utf-8")
                probe.unlink()
                writable = True
            summary = self.list_documents()
            return {
                "status": "ready" if (exists and writable) else "unavailable",
                "writable": writable,
                "total_documents": summary.total_documents,
                "total_chunks": summary.total_chunks,
            }
        except Exception as exc:
            logger.error("Document storage health check failed: %s", exc)
            return {
                "status": "unavailable",
                "writable": False,
                "total_documents": 0,
                "total_chunks": 0,
            }

    def delete_document(
        self,
        document_id: str,
        *,
        user_id: str | None = None,
    ) -> DeleteDocumentResponse:
        """Remove an owned document consistently from ChromaDB, memory, and disk."""
        with self._lock:
            record = self._documents.get(document_id)
            if record is None or (user_id is not None and record.user_id != user_id):
                raise DocumentNotFoundError(f"Document '{document_id}' was not found.")

            if self.vector_store is not None:
                self.vector_store.delete_document(document_id, user_id=record.user_id)

            self._documents.pop(document_id, None)
            if self._hash_index.get((record.user_id, record.file_hash)) == document_id:
                self._hash_index.pop((record.user_id, record.file_hash), None)

            record_path = self._record_path(document_id)
            if record_path.exists():
                record_path.unlink()

        return DeleteDocumentResponse(
            document_id=document_id,
            filename=record.filename,
            deleted=True,
            message=f"Deleted '{record.filename}' and all associated processed data and vector embeddings.",
        )
