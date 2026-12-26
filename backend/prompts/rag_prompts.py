"""Separated system prompts and context builders for grounded RAG generation."""

from collections.abc import Sequence
from typing import Any

INSUFFICIENT_CONTEXT_MESSAGE = (
    "I could not find sufficient relevant information in the uploaded documents to answer "
    "your question. Try uploading relevant research PDFs, broadening your document filter, "
    "or rephrasing your question."
)

RAG_SYSTEM_PROMPT = """You are ResearchIQ, a precise AI research assistant.

You MUST strictly follow these grounding rules:
1. Answer ONLY using the provided RETRIEVED DOCUMENT CONTEXT below.
2. NEVER introduce external facts, assumptions, or general model knowledge that are not supported by the retrieved excerpts.
3. If the retrieved excerpts do not contain enough information to answer the question, explicitly state that sufficient information was not found in the uploaded documents.
4. Distinguish clearly between direct evidence stated in the text and any reasonable synthesis or interpretation drawn from it.
5. NEVER invent or alter document names or page numbers. When referencing evidence inline, use only the exact document name and page number shown in the source headers (e.g., [Paper.pdf – Page 4]).
6. Do NOT generate a separate fabricated bibliography at the end; structured source citations are rendered automatically by the application from verified metadata.
7. If prior conversation messages are included, use them ONLY to resolve pronouns or follow-up references (such as "it", "they", or "the second method"). NEVER treat prior assistant messages as factual evidence — only the RETRIEVED DOCUMENT CONTEXT is authoritative evidence.
8. Keep answers clear, well-structured, and concise. Use bullet points when listing findings, factors, or comparisons.
"""


MAX_CHUNK_CHARS_IN_PROMPT = 3200


def build_retrieved_context_block(chunks: Sequence[Any]) -> str:
    """Format retrieved chunks with explicit document names and 1-based page numbers (token-bounded)."""
    sections: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        header = (
            f"[Source {idx} | Document: {chunk.document_name} | "
            f"Page: {chunk.page_number} | Chunk: {chunk.chunk_index + 1}/{chunk.total_chunks}]"
        )
        text = str(chunk.text)
        if len(text) > MAX_CHUNK_CHARS_IN_PROMPT:
            text = text[:MAX_CHUNK_CHARS_IN_PROMPT].rstrip() + "..."
        sections.append(f"{header}\n{text}")
    return "\n\n---\n\n".join(sections)


def build_history_reference_block(history_messages: Sequence[dict[str, Any]]) -> str:
    """Format recent session turns purely as conversational reference (not evidence)."""
    if not history_messages:
        return ""

    lines: list[str] = []
    for msg in history_messages:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = str(msg.get("content", "")).strip()
        if content:
            # Keep history concise so retrieved document context remains dominant
            truncated = content[:600] + ("..." if len(content) > 600 else "")
            lines.append(f"{role}: {truncated}")

    if not lines:
        return ""

    return (
        "RECENT CONVERSATION HISTORY (for resolving follow-up references ONLY — "
        "NOT factual source evidence):\n"
        + "\n".join(lines)
    )


def build_rag_user_prompt(
    question: str,
    retrieved_chunks: Sequence[Any],
    history_messages: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Assemble the complete user prompt combining retrieved context, optional history, and question."""
    context_block = build_retrieved_context_block(retrieved_chunks)
    parts: list[str] = [
        "RETRIEVED DOCUMENT CONTEXT (sole authoritative evidence):\n" + context_block,
    ]

    if history_messages:
        history_block = build_history_reference_block(history_messages)
        if history_block:
            parts.append(history_block)

    parts.append(f"USER QUESTION:\n{question.strip()}")
    parts.append(
        "Provide a clear, grounded answer based strictly on the RETRIEVED DOCUMENT CONTEXT above."
    )
    return "\n\n========================================\n\n".join(parts)
