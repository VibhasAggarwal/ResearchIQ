"""Page-bounded text chunking service for extracted PDF documents.

Token Counting Method
---------------------
Tokens are counted using a deterministic regex tokenizer (`\\w+|[^\\w\\s]`), which splits text
into word tokens and individual punctuation tokens while preserving exact character spans.

Why this method:
- Closely approximates WordPiece / BPE token counts on English research prose without
  requiring external tokenizer model downloads or network connectivity.
- Preserves exact character start/end offsets so each chunk slices directly from the
  normalized page text without mangling punctuation, hyphenation, or paragraph breaks.
"""

from dataclasses import dataclass
import re

from backend.services.document_processor import ExtractedDocument

DEFAULT_CHUNK_SIZE_TOKENS = 800
DEFAULT_CHUNK_OVERLAP_TOKENS = 150

_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class TextChunk:
    """Single chunk produced from an extracted document page."""

    document_id: str
    document_name: str
    page_number: int
    chunk_id: str
    chunk_index: int
    total_chunks: int
    token_count: int
    text: str


def count_tokens(text: str) -> int:
    """Count approximate tokens using word-and-punctuation regex units."""
    if not text:
        return 0
    return len(_TOKEN_PATTERN.findall(text))


class ChunkingService:
    """Splits extracted PDF pages into overlapping, page-bounded text chunks."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE_TOKENS,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
    ) -> None:
        self.validate_config(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @staticmethod
    def validate_config(chunk_size: int, chunk_overlap: int) -> None:
        """Ensure chunk size and overlap settings are logically valid."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be greater than or equal to 0.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")

    def chunk_page_text(
        self,
        page_text: str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> list[tuple[str, int]]:
        """Split a single page's text into `(chunk_text, token_count)` tuples.

        Chunks never exceed page boundaries and never contain empty strings.
        """
        effective_size = self.chunk_size if chunk_size is None else chunk_size
        effective_overlap = self.chunk_overlap if chunk_overlap is None else chunk_overlap
        self.validate_config(chunk_size=effective_size, chunk_overlap=effective_overlap)

        cleaned = page_text.strip()
        if not cleaned:
            return []

        token_matches = list(_TOKEN_PATTERN.finditer(cleaned))
        total_tokens = len(token_matches)
        if total_tokens == 0:
            return []

        if total_tokens <= effective_size:
            return [(cleaned, total_tokens)]

        step = effective_size - effective_overlap
        chunks: list[tuple[str, int]] = []
        start_token = 0

        while start_token < total_tokens:
            end_token = min(start_token + effective_size, total_tokens)
            char_start = token_matches[start_token].start()
            char_end = token_matches[end_token - 1].end()
            chunk_text = cleaned[char_start:char_end].strip()

            if chunk_text:
                chunks.append((chunk_text, end_token - start_token))

            if end_token >= total_tokens:
                break

            start_token += step

        return chunks

    def chunk_document(
        self,
        extracted_doc: ExtractedDocument,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> list[TextChunk]:
        """Split all non-empty pages of an ExtractedDocument into metadata-rich chunks.

        Page boundaries are strictly preserved in Phase 2 (no chunk spans multiple pages).
        """
        raw_chunks: list[tuple[int, str, int]] = []

        for page in extracted_doc.pages:
            if not page.has_text or not page.text.strip():
                continue

            page_chunks = self.chunk_page_text(
                page_text=page.text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            for chunk_text, token_count in page_chunks:
                raw_chunks.append((page.page_number, chunk_text, token_count))

        total_chunks = len(raw_chunks)
        chunks: list[TextChunk] = []

        for chunk_index, (page_number, chunk_text, token_count) in enumerate(raw_chunks):
            chunk_id = f"{extracted_doc.document_id}_p{page_number}_c{chunk_index}"
            chunks.append(
                TextChunk(
                    document_id=extracted_doc.document_id,
                    document_name=extracted_doc.filename,
                    page_number=page_number,
                    chunk_id=chunk_id,
                    chunk_index=chunk_index,
                    total_chunks=total_chunks,
                    token_count=token_count,
                    text=chunk_text,
                )
            )

        return chunks
