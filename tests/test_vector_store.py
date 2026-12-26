"""Unit tests for persistent ChromaDB storage, deduplication, semantic search, and deletion."""

from pathlib import Path

from backend.services.vector_store import VectorStore


def _unit_vec(axis: int, dim: int = 8) -> list[float]:
    vec = [0.0] * dim
    vec[axis] = 1.0
    return vec


def test_chromadb_insert_deduplication_and_persistence(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma"
    store = VectorStore(persist_directory=chroma_dir)

    chunks = [
        {
            "document_id": "doc-1",
            "document_name": "attention.pdf",
            "page_number": 2,
            "chunk_id": "doc-1_p2_c0",
            "chunk_index": 0,
            "total_chunks": 2,
            "token_count": 120,
            "text": "Self-attention computes weighted sums over value vectors.",
        },
        {
            "document_id": "doc-1",
            "document_name": "attention.pdf",
            "page_number": 5,
            "chunk_id": "doc-1_p5_c1",
            "chunk_index": 1,
            "total_chunks": 2,
            "token_count": 95,
            "text": "Multi-head attention attends to different representation subspaces.",
        },
    ]
    embeddings = [_unit_vec(0), _unit_vec(1)]

    inserted, skipped = store.add_chunks(chunks, embeddings)
    assert inserted == 2
    assert skipped == 0
    assert store.count() == 2

    # Re-inserting the exact same chunk IDs should skip duplicates completely
    inserted_2, skipped_2 = store.add_chunks(chunks, embeddings)
    assert inserted_2 == 0
    assert skipped_2 == 2
    assert store.count() == 2

    # Reopening PersistentClient on the same directory should retain all stored chunks
    reopened = VectorStore(persist_directory=chroma_dir)
    assert reopened.count() == 2
    assert reopened.has_document("doc-1") is True


def test_semantic_retrieval_document_filtering_and_deletion(tmp_path: Path) -> None:
    store = VectorStore(persist_directory=tmp_path / "chroma")

    doc1_chunks = [
        {
            "document_id": "doc-1",
            "document_name": "transformers.pdf",
            "page_number": 3,
            "chunk_id": "doc-1_p3_c0",
            "chunk_index": 0,
            "total_chunks": 1,
            "token_count": 40,
            "text": "Transformers rely on scaled dot-product attention.",
        }
    ]
    doc2_chunks = [
        {
            "document_id": "doc-2",
            "document_name": "climate_models.pdf",
            "page_number": 7,
            "chunk_id": "doc-2_p7_c0",
            "chunk_index": 0,
            "total_chunks": 1,
            "token_count": 42,
            "text": "Oceanic heat uptake moderates global surface warming.",
        }
    ]

    store.add_chunks(doc1_chunks, [_unit_vec(0)])
    store.add_chunks(doc2_chunks, [_unit_vec(1)])

    # Global semantic query near axis 0 should rank doc-1 first with similarity ~1.0
    hits = store.query(query_embedding=_unit_vec(0), top_k=5)
    assert len(hits) == 2
    assert hits[0].document_id == "doc-1"
    assert hits[0].document_name == "transformers.pdf"
    assert hits[0].page_number == 3
    assert hits[0].chunk_id == "doc-1_p3_c0"
    assert hits[0].similarity_score > 0.99
    assert hits[0].distance < 0.01

    # Filtered query restricted to doc-2 must only return doc-2
    filtered = store.query(query_embedding=_unit_vec(0), top_k=5, document_id="doc-2")
    assert len(filtered) == 1
    assert filtered[0].document_id == "doc-2"
    assert filtered[0].document_name == "climate_models.pdf"
    assert filtered[0].page_number == 7

    # Delete doc-1 and confirm it cannot appear in future searches
    deleted_count = store.delete_document("doc-1")
    assert deleted_count == 1
    assert store.has_document("doc-1") is False

    after_delete = store.query(query_embedding=_unit_vec(0), top_k=5)
    assert len(after_delete) == 1
    assert after_delete[0].document_id == "doc-2"


def test_empty_chromadb_query_returns_empty_list(tmp_path: Path) -> None:
    store = VectorStore(persist_directory=tmp_path / "empty_chroma")
    assert store.count() == 0
    assert store.query(query_embedding=_unit_vec(0), top_k=5) == []
