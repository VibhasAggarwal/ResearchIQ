"""Unit tests for page-bounded text chunking and chunk metadata preservation."""

import pytest

from backend.services.chunking_service import ChunkingService, count_tokens
from backend.services.document_processor import ExtractedDocument, ExtractedPage


def _build_extracted_doc(pages_text: list[str]) -> ExtractedDocument:
    pages = [
        ExtractedPage(
            page_number=idx + 1,
            text=text,
            char_count=len(text),
            has_text=bool(text.strip()),
        )
        for idx, text in enumerate(pages_text)
    ]
    return ExtractedDocument(
        document_id="doc-123",
        filename="sample_research.pdf",
        file_hash="abc123hash",
        file_size_bytes=2048,
        page_count=len(pages),
        pages=pages,
        empty_pages=[p.page_number for p in pages if not p.has_text],
        total_characters=sum(p.char_count for p in pages),
    )


def test_chunk_size_and_overlap() -> None:
    words = [f"token{i}" for i in range(120)]
    doc = _build_extracted_doc([" ".join(words)])

    chunker = ChunkingService(chunk_size=50, chunk_overlap=10)
    chunks = chunker.chunk_document(doc)

    # 120 tokens, size=50, overlap=10 -> step=40 -> ranges: [0:50], [40:90], [80:120]
    assert len(chunks) == 3
    assert chunks[0].token_count == 50
    assert chunks[1].token_count == 50
    assert chunks[2].token_count == 40

    # Verify exact 10-token overlap between chunk 0 and chunk 1
    c0_tokens = chunks[0].text.split()
    c1_tokens = chunks[1].text.split()
    assert c0_tokens[-10:] == c1_tokens[:10]

    # Verify exact 10-token overlap between chunk 1 and chunk 2
    c2_tokens = chunks[2].text.split()
    assert c1_tokens[-10:] == c2_tokens[:10]


def test_chunks_stay_within_page_boundaries_and_preserve_metadata() -> None:
    page_1 = " ".join(f"p1w{i}" for i in range(30))
    page_2 = ""  # Empty page should produce no chunks
    page_3 = " ".join(f"p3w{i}" for i in range(35))
    doc = _build_extracted_doc([page_1, page_2, page_3])

    chunker = ChunkingService(chunk_size=25, chunk_overlap=5)
    chunks = chunker.chunk_document(doc)

    # Page 1 (30 tokens) -> 2 chunks; Page 2 -> 0 chunks; Page 3 (35 tokens) -> 2 chunks
    assert len(chunks) == 4
    assert [c.page_number for c in chunks] == [1, 1, 3, 3]

    # No chunk from page 1 contains page 3 text and vice versa
    for chunk in chunks:
        assert chunk.document_id == "doc-123"
        assert chunk.document_name == "sample_research.pdf"
        assert chunk.total_chunks == 4
        assert chunk.text.strip() != ""
        assert chunk.token_count == count_tokens(chunk.text)
        assert chunk.chunk_id == f"doc-123_p{chunk.page_number}_c{chunk.chunk_index}"
        if chunk.page_number == 1:
            assert "p3w" not in chunk.text
        else:
            assert "p1w" not in chunk.text

    assert [c.chunk_index for c in chunks] == [0, 1, 2, 3]


def test_invalid_chunking_configuration_rejected() -> None:
    with pytest.raises(ValueError, match="greater than 0"):
        ChunkingService(chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError, match="greater than or equal to 0"):
        ChunkingService(chunk_size=100, chunk_overlap=-5)

    with pytest.raises(ValueError, match="strictly smaller"):
        ChunkingService(chunk_size=100, chunk_overlap=100)
