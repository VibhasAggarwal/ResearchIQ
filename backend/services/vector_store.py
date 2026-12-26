"""Persistent ChromaDB vector store with strict multi-user filtering and orphan reconciliation."""

from dataclasses import dataclass
import logging
from pathlib import Path
import threading
from typing import Any

import chromadb

logger = logging.getLogger(__name__)

DEFAULT_CHROMA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "chroma_db"
DEFAULT_COLLECTION_NAME = "researchiq_chunks"


class VectorStoreError(Exception):
    """Raised when a ChromaDB persistence or query operation fails."""


@dataclass(frozen=True)
class VectorSearchHit:
    """Raw semantic search result returned by ChromaDB."""

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    chunk_index: int
    total_chunks: int
    token_count: int
    text: str
    distance: float
    similarity_score: float
    user_id: str = "default"


def _build_where_filter(
    *,
    document_id: str | None = None,
    user_id: str | None = None,
) -> dict[str, Any] | None:
    """Build a ChromaDB metadata filter enforcing user and/or document scope."""
    clauses: list[dict[str, Any]] = []
    if user_id is not None:
        clauses.append({"user_id": user_id})
    if document_id is not None:
        clauses.append({"document_id": document_id})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class VectorStore:
    """Thread-safe persistent ChromaDB wrapper for multi-user chunk storage, search, and deletion."""

    def __init__(
        self,
        persist_directory: Path | str | None = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.persist_directory = (
            Path(persist_directory)
            if persist_directory is not None
            else DEFAULT_CHROMA_DIR
        )
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._lock = threading.RLock()

        try:
            self._client = chromadb.PersistentClient(path=str(self.persist_directory))
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to initialize persistent ChromaDB at '{self.persist_directory}': {exc}"
            ) from exc

    def count(self) -> int:
        """Return total number of chunks currently stored in ChromaDB."""
        with self._lock:
            return int(self._collection.count())

    def count_filtered(
        self,
        *,
        document_id: str | None = None,
        user_id: str | None = None,
    ) -> int:
        """Return number of stored chunks matching optional user_id and/or document_id."""
        where_filter = _build_where_filter(document_id=document_id, user_id=user_id)
        if where_filter is None:
            return self.count()
        with self._lock:
            result = self._collection.get(where=where_filter, include=[])
            return len(result.get("ids") or [])

    def count_for_document(self, document_id: str, user_id: str | None = None) -> int:
        """Return number of chunks stored in ChromaDB for a specific document."""
        return self.count_filtered(document_id=document_id, user_id=user_id)

    def has_document(self, document_id: str, user_id: str | None = None) -> bool:
        """Return True if at least one chunk for document_id is present in ChromaDB."""
        return self.count_for_document(document_id, user_id=user_id) > 0

    def get_stored_document_ids(self) -> set[str]:
        """Return all unique document_ids currently present in ChromaDB (for orphan cleanup)."""
        with self._lock:
            if self._collection.count() == 0:
                return set()
            result = self._collection.get(include=["metadatas"])
            metas = result.get("metadatas") or []
            return {
                str(m["document_id"])
                for m in metas
                if isinstance(m, dict) and m.get("document_id")
            }

    def add_chunks(
        self,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
        *,
        user_id: str = "default",
    ) -> tuple[int, int]:
        """Insert document chunks and pre-computed embeddings while preventing duplicates."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return 0, 0

        ids = [str(chunk["chunk_id"]) for chunk in chunks]

        with self._lock:
            try:
                existing = self._collection.get(ids=ids, include=[])
                existing_ids = set(existing.get("ids") or [])

                new_ids: list[str] = []
                new_embeddings: list[list[float]] = []
                new_documents: list[str] = []
                new_metadatas: list[dict[str, Any]] = []

                seen_in_batch: set[str] = set()
                skipped = 0

                for chunk, vector in zip(chunks, embeddings, strict=True):
                    chunk_id = str(chunk["chunk_id"])
                    if chunk_id in existing_ids or chunk_id in seen_in_batch:
                        skipped += 1
                        continue
                    seen_in_batch.add(chunk_id)

                    owner_id = str(chunk.get("user_id") or user_id)
                    new_ids.append(chunk_id)
                    new_embeddings.append(vector)
                    new_documents.append(str(chunk["text"]))
                    new_metadatas.append(
                        {
                            "user_id": owner_id,
                            "document_id": str(chunk["document_id"]),
                            "document_name": str(chunk["document_name"]),
                            "page_number": int(chunk["page_number"]),
                            "chunk_id": chunk_id,
                            "chunk_index": int(chunk["chunk_index"]),
                            "total_chunks": int(chunk["total_chunks"]),
                            "token_count": int(chunk.get("token_count", 0)),
                        }
                    )

                if new_ids:
                    self._collection.add(
                        ids=new_ids,
                        embeddings=new_embeddings,
                        documents=new_documents,
                        metadatas=new_metadatas,
                    )

                logger.info(
                    "ChromaDB insert complete: inserted=%d skipped_duplicates=%d",
                    len(new_ids),
                    skipped,
                )
                return len(new_ids), skipped
            except Exception as exc:
                raise VectorStoreError(f"Failed to store chunks in ChromaDB: {exc}") from exc

    def delete_document(
        self,
        document_id: str,
        *,
        user_id: str | None = None,
    ) -> int:
        """Delete all chunks belonging to document_id (optionally scoped by user_id)."""
        where_filter = _build_where_filter(document_id=document_id, user_id=user_id)
        assert where_filter is not None

        with self._lock:
            try:
                existing = self._collection.get(where=where_filter, include=[])
                ids_to_delete = existing.get("ids") or []
                if not ids_to_delete:
                    return 0

                self._collection.delete(where=where_filter)
                logger.info(
                    "Deleted %d chunk(s) for document_id=%s from ChromaDB",
                    len(ids_to_delete),
                    document_id,
                )
                return len(ids_to_delete)
            except Exception as exc:
                raise VectorStoreError(
                    f"Failed to delete document '{document_id}' from ChromaDB: {exc}"
                ) from exc

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        document_id: str | None = None,
        user_id: str | None = None,
    ) -> list[VectorSearchHit]:
        """Run semantic similarity search against ChromaDB enforcing user and document filters."""
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        where_filter = _build_where_filter(document_id=document_id, user_id=user_id)

        with self._lock:
            available = self.count_filtered(document_id=document_id, user_id=user_id)
            if available == 0:
                return []

            n_results = min(top_k, available)
            query_kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": n_results,
                "include": ["documents", "metadatas", "distances"],
            }
            if where_filter is not None:
                query_kwargs["where"] = where_filter

            try:
                raw = self._collection.query(**query_kwargs)
            except Exception as exc:
                raise VectorStoreError(f"ChromaDB similarity query failed: {exc}") from exc

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        hits: list[VectorSearchHit] = []
        for chunk_id, text, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
            if meta is None:
                continue
            # Defense-in-depth: double-check user ownership on returned metadata
            hit_owner = str(meta.get("user_id", "default"))
            if user_id is not None and hit_owner != user_id:
                continue
            distance = float(dist)
            similarity = max(-1.0, min(1.0, 1.0 - distance))
            hits.append(
                VectorSearchHit(
                    chunk_id=str(meta.get("chunk_id", chunk_id)),
                    document_id=str(meta["document_id"]),
                    document_name=str(meta["document_name"]),
                    page_number=int(meta["page_number"]),
                    chunk_index=int(meta["chunk_index"]),
                    total_chunks=int(meta["total_chunks"]),
                    token_count=int(meta.get("token_count", 0)),
                    text=str(text or ""),
                    distance=round(distance, 6),
                    similarity_score=round(similarity, 6),
                    user_id=hit_owner,
                )
            )

        hits.sort(key=lambda item: item.distance)
        return hits

    def get_status(self) -> dict[str, Any]:
        """Return safe health and diagnostic metadata for ChromaDB without exposing host paths."""
        try:
            with self._lock:
                chunk_count = self.count()
            return {
                "status": "ready",
                "collection_name": self.collection_name,
                "total_indexed_chunks": chunk_count,
                "distance_metric": "cosine",
            }
        except Exception as exc:
            logger.error("ChromaDB status check failed: %s", exc)
            return {
                "status": "unavailable",
                "collection_name": self.collection_name,
                "total_indexed_chunks": 0,
                "distance_metric": "cosine",
            }
