"""Unit tests for PDF validation, PyMuPDF text extraction, and text normalization."""

import pymupdf as fitz
import pytest

from backend.services.document_processor import (
    CorruptedPDFError,
    DocumentProcessor,
    EmptyPDFError,
    FileTooLargeError,
    InvalidFileTypeError,
    NoExtractableTextError,
    PasswordProtectedPDFError,
    compute_sha256,
    normalize_text,
)


def make_pdf_bytes(
    pages_text: list[str],
    user_password: str | None = None,
) -> bytes:
    """Generate a small real PDF in memory using PyMuPDF."""
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_textbox(fitz.Rect(50, 50, 540, 760), text, fontsize=11)

    if user_password:
        pdf_bytes = doc.tobytes(
            encryption=fitz.PDF_ENCRYPT_AES_256,
            user_pw=user_password,
            owner_pw=user_password + "_owner",
        )
    else:
        pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_valid_single_page_pdf_extraction() -> None:
    processor = DocumentProcessor()
    pdf_bytes = make_pdf_bytes(["Attention Is All You Need. Transformers replace recurrence."])

    extracted = processor.extract_document("paper.pdf", pdf_bytes)

    assert extracted.filename == "paper.pdf"
    assert extracted.file_hash == compute_sha256(pdf_bytes)
    assert extracted.file_size_bytes == len(pdf_bytes)
    assert extracted.page_count == 1
    assert extracted.empty_pages == []
    assert extracted.pages[0].page_number == 1
    assert extracted.pages[0].has_text is True
    assert "Attention Is All You Need" in extracted.pages[0].text


def test_multi_page_pdf_extraction_and_page_number_preservation() -> None:
    processor = DocumentProcessor()
    pdf_bytes = make_pdf_bytes(
        [
            "Page one introduction text.",
            "",  # Blank page with no extractable text
            "Page three experimental results.",
        ]
    )

    extracted = processor.extract_document("multipage.pdf", pdf_bytes)

    assert extracted.page_count == 3
    assert [p.page_number for p in extracted.pages] == [1, 2, 3]
    assert extracted.pages[0].has_text is True
    assert "Page one introduction text." in extracted.pages[0].text
    assert extracted.pages[1].has_text is False
    assert extracted.pages[1].text == ""
    assert extracted.empty_pages == [2]
    assert extracted.pages[2].has_text is True
    assert "Page three experimental results." in extracted.pages[2].text


def test_empty_zero_byte_pdf_rejected() -> None:
    processor = DocumentProcessor()
    with pytest.raises(EmptyPDFError, match="empty"):
        processor.extract_document("empty.pdf", b"")


def test_pdf_with_no_extractable_text_reports_ocr_unsupported() -> None:
    processor = DocumentProcessor()
    blank_pdf = make_pdf_bytes(["", ""])

    with pytest.raises(NoExtractableTextError, match="OCR"):
        processor.extract_document("scanned_blank.pdf", blank_pdf)


def test_corrupted_pdf_rejected() -> None:
    processor = DocumentProcessor()
    with pytest.raises(CorruptedPDFError, match="corrupted"):
        processor.extract_document("broken.pdf", b"%PDF-1.7 this is definitely not valid pdf content")


def test_password_protected_pdf_rejected() -> None:
    processor = DocumentProcessor()
    locked_pdf = make_pdf_bytes(["Confidential research data."], user_password="secret")

    with pytest.raises(PasswordProtectedPDFError, match="password-protected"):
        processor.extract_document("locked.pdf", locked_pdf)


def test_invalid_file_extension_and_oversized_file_rejected() -> None:
    processor = DocumentProcessor(max_file_size_bytes=512)

    with pytest.raises(InvalidFileTypeError, match="Only PDF"):
        processor.extract_document("notes.txt", b"hello world")

    valid_pdf = make_pdf_bytes(["Valid PDF content that exceeds 512 bytes."])
    assert len(valid_pdf) > 512
    with pytest.raises(FileTooLargeError, match="exceeds the maximum allowed size"):
        processor.extract_document("large.pdf", valid_pdf)


def test_text_normalization_preserves_meaning_and_paragraphs() -> None:
    raw = "  Title   of\t\tPaper \r\n\r\n\r\n\r\n  First   paragraph   line.\n   Second line.\x00  "
    normalized = normalize_text(raw)

    assert normalized == "Title of Paper\n\nFirst paragraph line.\nSecond line."
