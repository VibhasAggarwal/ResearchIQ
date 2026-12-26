"""Modular PDF validation and text extraction service powered by PyMuPDF (fitz)."""

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
import uuid

import pymupdf as fitz  # PyMuPDF

DEFAULT_MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB


class DocumentProcessingError(Exception):
    """Base exception for PDF validation and text extraction failures."""

    error_code: str = "processing_error"
    http_status: int = 400


class InvalidFileTypeError(DocumentProcessingError):
    """Raised when the uploaded file does not have a .pdf extension."""

    error_code = "invalid_file_type"
    http_status = 400


class FileTooLargeError(DocumentProcessingError):
    """Raised when the uploaded file exceeds the configured maximum size."""

    error_code = "file_too_large"
    http_status = 413


class EmptyPDFError(DocumentProcessingError):
    """Raised when the uploaded file is 0 bytes or contains no pages."""

    error_code = "empty_pdf"
    http_status = 400


class CorruptedPDFError(DocumentProcessingError):
    """Raised when PyMuPDF cannot open or parse the PDF stream."""

    error_code = "corrupted_pdf"
    http_status = 400


class PasswordProtectedPDFError(DocumentProcessingError):
    """Raised when the PDF requires a password to read its contents."""

    error_code = "password_protected_pdf"
    http_status = 400


class NoExtractableTextError(DocumentProcessingError):
    """Raised when a valid PDF yields no usable text across any page."""

    error_code = "no_extractable_text"
    http_status = 422


class PageExtractionError(DocumentProcessingError):
    """Raised when PyMuPDF fails while extracting text from a specific page."""

    error_code = "page_extraction_error"
    http_status = 500


@dataclass(frozen=True)
class ExtractedPage:
    """Extracted and normalized text for a single PDF page."""

    page_number: int  # 1-based page number
    text: str
    char_count: int
    has_text: bool


@dataclass(frozen=True)
class ExtractedDocument:
    """Result of validating and extracting text from a PDF document."""

    document_id: str
    filename: str
    file_hash: str
    file_size_bytes: int
    page_count: int
    pages: list[ExtractedPage]
    empty_pages: list[int] = field(default_factory=list)
    total_characters: int = 0


def compute_sha256(file_bytes: bytes) -> str:
    """Return the SHA-256 hex digest of the raw file bytes."""
    return hashlib.sha256(file_bytes).hexdigest()


def normalize_text(raw_text: str) -> str:
    """Normalize messy PDF whitespace while preserving paragraph structure and meaning.

    Operations applied:
    - Strip null bytes and non-printable control characters (preserving tabs/newlines).
    - Normalize CRLF / CR line endings to LF.
    - Collapse runs of horizontal whitespace (spaces/tabs) into a single space.
    - Trim leading and trailing whitespace on each line.
    - Collapse 3+ consecutive newlines into a single blank line (two newlines).
    """
    if not raw_text:
        return ""

    # Remove control characters except \n and \t
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", raw_text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    normalized_lines = [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in cleaned.split("\n")
    ]
    joined = "\n".join(normalized_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


MAX_FILENAME_LENGTH = 180
_SAFE_FILENAME_CHARS_RE = re.compile(r"[^A-Za-z0-9._\-() ]+")


def sanitize_filename(raw_filename: str) -> str:
    """Sanitize an uploaded filename and strip any Unix/Windows path traversal components."""
    if not raw_filename or "\x00" in raw_filename:
        raise InvalidFileTypeError("Uploaded file has an invalid filename.")

    # Split on both POSIX and Windows separators so traversal fails on every OS
    parts = [part for part in re.split(r"[/\\]+", raw_filename.strip()) if part]
    if not parts:
        raise InvalidFileTypeError("Uploaded file is missing a valid filename.")

    base = parts[-1].strip()
    if base in {".", ".."} or ".." in base:
        raise InvalidFileTypeError(
            "Uploaded filename contains disallowed path traversal sequences."
        )

    cleaned = _SAFE_FILENAME_CHARS_RE.sub("_", base).strip(" .")
    if not cleaned:
        raise InvalidFileTypeError("Uploaded file is missing a valid filename.")

    if len(cleaned) > MAX_FILENAME_LENGTH:
        suffix = Path(cleaned).suffix
        stem = cleaned[: MAX_FILENAME_LENGTH - len(suffix)]
        cleaned = f"{stem}{suffix}"

    return cleaned


class DocumentProcessor:
    """Validates PDF uploads and extracts page-preserving text with PyMuPDF."""

    def __init__(self, max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES) -> None:
        if max_file_size_bytes <= 0:
            raise ValueError("max_file_size_bytes must be a positive integer.")
        self.max_file_size_bytes = max_file_size_bytes

    def validate_upload(self, filename: str, file_bytes: bytes) -> str:
        """Validate filename extension, path safety, and file size; return sanitized filename."""
        clean_name = sanitize_filename(filename)

        if Path(clean_name).suffix.lower() != ".pdf":
            raise InvalidFileTypeError(
                f"Unsupported file type for '{clean_name}'. Only PDF (.pdf) files are allowed."
            )

        file_size = len(file_bytes)
        if file_size == 0:
            raise EmptyPDFError(
                f"'{clean_name}' is empty (0 bytes). Please upload a valid PDF document."
            )

        if file_size > self.max_file_size_bytes:
            max_mb = self.max_file_size_bytes / (1024 * 1024)
            actual_mb = file_size / (1024 * 1024)
            raise FileTooLargeError(
                f"'{clean_name}' ({actual_mb:.1f} MB) exceeds the maximum allowed size of {max_mb:.1f} MB."
            )

        return clean_name

    def extract_document(
        self,
        filename: str,
        file_bytes: bytes,
        document_id: str | None = None,
    ) -> ExtractedDocument:
        """Validate and extract normalized per-page text from PDF bytes."""
        clean_name = self.validate_upload(filename, file_bytes)
        file_hash = compute_sha256(file_bytes)
        doc_id = document_id or str(uuid.uuid4())

        try:
            pdf_doc = fitz.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            raise CorruptedPDFError(
                f"'{clean_name}' appears to be corrupted or is not a valid PDF file."
            ) from exc

        try:
            if pdf_doc.needs_pass or (pdf_doc.is_encrypted and not pdf_doc.authenticate("")):
                raise PasswordProtectedPDFError(
                    f"'{clean_name}' is password-protected. Please remove password protection before uploading."
                )

            page_count = pdf_doc.page_count
            if page_count == 0:
                raise EmptyPDFError(
                    f"'{clean_name}' contains 0 pages and cannot be processed."
                )

            extracted_pages: list[ExtractedPage] = []
            empty_pages: list[int] = []
            total_characters = 0

            for zero_idx in range(page_count):
                page_number = zero_idx + 1
                try:
                    page = pdf_doc.load_page(zero_idx)
                    raw_text = page.get_text("text")
                except Exception as exc:
                    raise PageExtractionError(
                        f"Failed to extract text from page {page_number} of '{clean_name}': {exc}"
                    ) from exc

                normalized = normalize_text(raw_text)
                has_text = bool(normalized)
                char_count = len(normalized)

                if not has_text:
                    empty_pages.append(page_number)

                total_characters += char_count
                extracted_pages.append(
                    ExtractedPage(
                        page_number=page_number,
                        text=normalized,
                        char_count=char_count,
                        has_text=has_text,
                    )
                )

            if total_characters == 0:
                raise NoExtractableTextError(
                    f"'{clean_name}' contains no extractable text across its {page_count} "
                    f"page(s). Scanned or image-only PDFs require OCR, which is not supported yet."
                )

            return ExtractedDocument(
                document_id=doc_id,
                filename=clean_name,
                file_hash=file_hash,
                file_size_bytes=len(file_bytes),
                page_count=page_count,
                pages=extracted_pages,
                empty_pages=empty_pages,
                total_characters=total_characters,
            )
        finally:
            pdf_doc.close()
