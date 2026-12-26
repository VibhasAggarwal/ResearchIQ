"""End-to-end FastAPI tests for Phase 2 document upload, metadata, chunks, deduplication, and deletion."""

from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pymupdf as fitz

from backend.main import create_app
from backend.services.auth_service import AuthService
from backend.services.chunking_service import ChunkingService
from backend.services.document_manager import DocumentManager
from backend.services.document_processor import DocumentProcessor
from backend.services.embedding_service import EmbeddingService
from backend.services.job_manager import JobManager
from backend.services.vector_store import VectorStore


class StubEmbeddingModel:
    """Fast deterministic 384-d model for isolated API integration tests."""

    def __init__(self) -> None:
        self.encode_call_count = 0

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, sentences, **kwargs):
        self.encode_call_count += 1
        return np.full((len(sentences), 384), 0.25, dtype=np.float32)


def make_pdf_bytes(pages_text: list[str], user_password: str | None = None) -> bytes:
    """Generate a real PDF in memory using PyMuPDF."""
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_textbox(fitz.Rect(50, 50, 540, 760), text, fontsize=11)
    if user_password:
        data = doc.tobytes(
            encryption=fitz.PDF_ENCRYPT_AES_256,
            user_pw=user_password,
            owner_pw=user_password + "_owner",
        )
    else:
        data = doc.tobytes()
    doc.close()
    return data


def _build_test_client(tmp_path: Path) -> tuple[TestClient, DocumentManager, StubEmbeddingModel]:
    stub_model = StubEmbeddingModel()
    embedding_service = EmbeddingService(model=stub_model)
    vector_store = VectorStore(persist_directory=tmp_path / "chroma_db")
    manager = DocumentManager(
        processor=DocumentProcessor(),
        chunker=ChunkingService(chunk_size=40, chunk_overlap=10),
        embedding_service=embedding_service,
        storage_dir=tmp_path / "processed",
        vector_store=vector_store,
    )
    auth_service = AuthService(db_path=tmp_path / "auth.sqlite3", bcrypt_rounds=4)
    job_manager = JobManager(
        document_manager=manager,
        jobs_dir=tmp_path / "jobs",
        staging_dir=tmp_path / "staging",
    )
    app = create_app(
        document_manager=manager,
        vector_store=vector_store,
        auth_service=auth_service,
        job_manager=job_manager,
    )
    client = TestClient(app)
    reg = client.post(
        "/auth/register",
        json={
            "username": "doc_tester",
            "email": "doc_tester@example.com",
            "password": "Password123!",
        },
    )
    assert reg.status_code == 201
    client.headers.update({"Authorization": f"Bearer {reg.json()['access_token']}"})
    return client, manager, stub_model


def test_upload_list_inspect_chunks_and_delete_document(tmp_path: Path) -> None:
    client, manager, stub_model = _build_test_client(tmp_path)

    page1 = " ".join(f"abstractword{i}" for i in range(45))
    page2 = " ".join(f"methodword{i}" for i in range(30))
    pdf_bytes = make_pdf_bytes([page1, page2])

    # 1. Upload valid multi-page PDF
    upload_resp = client.post(
        "/documents/upload",
        params={"chunk_size": 40, "chunk_overlap": 10},
        files=[("files", ("neural_scaling.pdf", pdf_bytes, "application/pdf"))],
    )
    assert upload_resp.status_code == 201
    upload_data = upload_resp.json()
    assert upload_data["total_uploaded"] == 1
    assert upload_data["total_failed"] == 0

    doc_summary = upload_data["documents"][0]
    doc_id = doc_summary["document_id"]
    assert doc_summary["filename"] == "neural_scaling.pdf"
    assert doc_summary["page_count"] == 2
    assert doc_summary["chunk_count"] >= 3
    assert doc_summary["embedding_dimension"] == 384
    assert doc_summary["embeddings_generated"] is True
    assert stub_model.encode_call_count == 1

    # Verify stored embeddings match chunk count and 384 dimensions
    stored_embeddings = manager.get_document_embeddings(doc_id)
    assert len(stored_embeddings) == doc_summary["chunk_count"]
    assert all(len(vec) == 384 for vec in stored_embeddings)

    # 2. List documents
    list_resp = client.get("/documents")
    assert list_resp.status_code == 200
    assert list_resp.json()["total_documents"] == 1
    assert list_resp.json()["documents"][0]["document_id"] == doc_id

    # 3. Get single document detail + extracted text preview
    detail_resp = client.get(f"/documents/{doc_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["filename"] == "neural_scaling.pdf"
    assert "abstractword0" in detail["extracted_text_preview"]
    assert len(detail["pages"]) == 2
    assert [p["page_number"] for p in detail["pages"]] == [1, 2]

    # 4. Get chunks + page filter
    chunks_resp = client.get(f"/documents/{doc_id}/chunks")
    assert chunks_resp.status_code == 200
    chunks_data = chunks_resp.json()
    assert chunks_data["total_chunks"] == doc_summary["chunk_count"]
    assert {c["page_number"] for c in chunks_data["chunks"]} == {1, 2}

    page2_chunks_resp = client.get(f"/documents/{doc_id}/chunks", params={"page_number": 2})
    assert page2_chunks_resp.status_code == 200
    assert all(c["page_number"] == 2 for c in page2_chunks_resp.json()["chunks"])

    # 5. Delete document and confirm data & intermediate file are removed
    delete_resp = client.delete(f"/documents/{doc_id}")
    assert delete_resp.status_code == 200
    assert delete_resp.json()["deleted"] is True
    assert not (tmp_path / "processed" / f"{doc_id}.json").exists()

    # Confirm 404 after deletion
    assert client.get(f"/documents/{doc_id}").status_code == 404
    assert client.get(f"/documents/{doc_id}/chunks").status_code == 404
    assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_duplicate_detection_prevents_reembedding(tmp_path: Path) -> None:
    client, _, stub_model = _build_test_client(tmp_path)
    pdf_bytes = make_pdf_bytes(["Reproducible research paper content."])

    first = client.post(
        "/documents/upload",
        files=[("files", ("paper_v1.pdf", pdf_bytes, "application/pdf"))],
    )
    assert first.status_code == 201
    assert stub_model.encode_call_count == 1

    # Upload identical bytes even under a different filename
    duplicate = client.post(
        "/documents/upload",
        files=[("files", ("paper_copy.pdf", pdf_bytes, "application/pdf"))],
    )
    assert duplicate.status_code == 409
    assert "duplicate" in duplicate.json()["detail"].lower()
    # Embedding model must NOT have been called again
    assert stub_model.encode_call_count == 1


def test_multiple_pdf_upload_and_partial_failure_handling(tmp_path: Path) -> None:
    client, _, _ = _build_test_client(tmp_path)
    pdf_a = make_pdf_bytes(["First unique research document."])
    pdf_b = make_pdf_bytes(["Second unique research document."])

    # Batch upload of two valid PDFs
    resp = client.post(
        "/documents/upload",
        files=[
            ("files", ("doc_a.pdf", pdf_a, "application/pdf")),
            ("files", ("doc_b.pdf", pdf_b, "application/pdf")),
        ],
    )
    assert resp.status_code == 201
    assert resp.json()["total_uploaded"] == 2
    assert resp.json()["total_failed"] == 0

    # Mixed batch: one new valid PDF + one duplicate PDF -> 207 Multi-Status
    pdf_c = make_pdf_bytes(["Third unique research document."])
    mixed = client.post(
        "/documents/upload",
        files=[
            ("files", ("doc_c.pdf", pdf_c, "application/pdf")),
            ("files", ("doc_a_dup.pdf", pdf_a, "application/pdf")),
        ],
    )
    assert mixed.status_code == 207
    assert mixed.json()["total_uploaded"] == 1
    assert mixed.json()["total_failed"] == 1
    assert mixed.json()["errors"][0]["status"] == "duplicate"


def test_invalid_corrupted_encrypted_and_ocr_pdfs_return_clear_errors(tmp_path: Path) -> None:
    client, _, _ = _build_test_client(tmp_path)

    # Corrupted PDF
    corrupted = client.post(
        "/documents/upload",
        files=[("files", ("bad.pdf", b"not-a-pdf", "application/pdf"))],
    )
    assert corrupted.status_code == 400
    assert "corrupted" in corrupted.json()["detail"].lower()

    # Empty 0-byte PDF
    empty = client.post(
        "/documents/upload",
        files=[("files", ("empty.pdf", b"", "application/pdf"))],
    )
    assert empty.status_code == 400
    assert "empty" in empty.json()["detail"].lower()

    # Password-protected PDF
    locked = client.post(
        "/documents/upload",
        files=[("files", ("locked.pdf", make_pdf_bytes(["Secret"], user_password="pw"), "application/pdf"))],
    )
    assert locked.status_code == 400
    assert "password-protected" in locked.json()["detail"].lower()

    # No extractable text (OCR unsupported)
    blank_pages = client.post(
        "/documents/upload",
        files=[("files", ("scan.pdf", make_pdf_bytes([""]), "application/pdf"))],
    )
    assert blank_pages.status_code == 422
    assert "ocr" in blank_pages.json()["detail"].lower()
