"""Transparent, reproducible metric calculators for RAG and multi-agent evaluation.

Each metric is kept independent and computed strictly from real retrieval/generation outputs.
"""

from collections.abc import Sequence
import re
from typing import Any

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
        "will", "with", "this", "these", "those", "into", "about", "what", "how", "why",
        "which", "when", "where", "does", "do", "did", "can", "could", "should", "would",
        "not", "no", "but", "than", "then", "also", "such", "more", "most", "using", "used",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

METRIC_DEFINITIONS: dict[str, str] = {
    "precision_at_k": (
        "Fraction of top-K retrieved chunks matching expected relevant document(s) and page(s): "
        "|relevant_retrieved| / |retrieved|."
    ),
    "recall_at_k": (
        "Fraction of expected relevant targets (document + page pairs, or documents) found in top-K: "
        "|matched_expected_targets| / |expected_targets|."
    ),
    "mrr": (
        "Mean Reciprocal Rank across answerable cases: mean of 1 / rank_of_first_relevant_chunk "
        "(0 if no relevant chunk retrieved)."
    ),
    "citation_accuracy": (
        "Fraction of returned citations that both exist in retrieved metadata and match expected "
        "relevant documents/pages (for insufficient-evidence cases, 1.0 iff 0 citations returned)."
    ),
    "answer_relevance": (
        "Mean content-token coverage of expected answer points inside the generated answer "
        "(range 0.0 to 1.0)."
    ),
    "groundedness": (
        "In Multi-Agent mode, supported_claims / (supported_claims + unsupported_claims) adjusted for "
        "invalid citations; in Standard RAG mode, fraction of answer sentences lexically supported by "
        "retrieved chunk text (1.0 when properly refusing on insufficient evidence)."
    ),
    "unsupported_detection_rate": (
        "Fraction of insufficient-evidence test cases correctly flagged/refused without fabricating "
        "answers or citations."
    ),
    "agent_success_rate": (
        "Fraction of Multi-Agent evaluation cases completing with valid orchestrator sequence, "
        "zero unhandled agent failures, and expected outcome."
    ),
}


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _TOKEN_RE.findall((text or "").lower())
        if len(tok) >= 2 and tok not in _STOPWORDS
    }


def _is_chunk_relevant(
    doc_name: str,
    page_number: int,
    expected_documents: Sequence[str],
    expected_pages: Sequence[int],
) -> bool:
    """Return True if a retrieved chunk matches expected document name (and page if specified)."""
    if not expected_documents:
        return False
    expected_doc_set = {d.strip().lower() for d in expected_documents if d.strip()}
    if doc_name.strip().lower() not in expected_doc_set:
        return False
    if expected_pages:
        return int(page_number) in {int(p) for p in expected_pages}
    return True


def compute_precision_at_k(
    retrieved_items: Sequence[tuple[str, int]],
    expected_documents: Sequence[str],
    expected_pages: Sequence[int],
    *,
    expect_insufficient_evidence: bool = False,
) -> tuple[float, int]:
    """Calculate Precision@K and count of relevant retrieved items.

    For insufficient-evidence cases (no expected documents), returning 0 retrieved items scores 1.0;
    retrieving irrelevant items scores 0.0.
    """
    if expect_insufficient_evidence:
        return (1.0 if len(retrieved_items) == 0 else 0.0), 0

    if not retrieved_items:
        return 0.0, 0

    relevant_count = sum(
        1
        for doc_name, page_num in retrieved_items
        if _is_chunk_relevant(doc_name, page_num, expected_documents, expected_pages)
    )
    return round(relevant_count / len(retrieved_items), 4), relevant_count


def compute_recall_at_k(
    retrieved_items: Sequence[tuple[str, int]],
    expected_documents: Sequence[str],
    expected_pages: Sequence[int],
    *,
    expect_insufficient_evidence: bool = False,
) -> float:
    """Calculate Recall@K over unique expected relevant targets."""
    if expect_insufficient_evidence:
        return 1.0 if len(retrieved_items) == 0 else 0.0

    norm_docs = [d.strip().lower() for d in expected_documents if d.strip()]
    if not norm_docs:
        return 0.0

    retrieved_docs = {d.strip().lower() for d, _ in retrieved_items}
    retrieved_pairs = {(d.strip().lower(), int(p)) for d, p in retrieved_items}

    if expected_pages and len(norm_docs) == 1:
        targets = {(norm_docs[0], int(p)) for p in expected_pages}
        matched = sum(1 for target in targets if target in retrieved_pairs)
        return round(matched / len(targets), 4)

    # Multi-document or document-level expected targets
    unique_docs = set(norm_docs)
    if expected_pages:
        matched_docs = sum(
            1
            for doc in unique_docs
            if any((doc, int(p)) in retrieved_pairs for p in expected_pages)
        )
        return round(matched_docs / len(unique_docs), 4)

    matched_docs = sum(1 for doc in unique_docs if doc in retrieved_docs)
    return round(matched_docs / len(unique_docs), 4)


def compute_reciprocal_rank(
    retrieved_items: Sequence[tuple[str, int]],
    expected_documents: Sequence[str],
    expected_pages: Sequence[int],
    *,
    expect_insufficient_evidence: bool = False,
) -> float:
    """Calculate Reciprocal Rank (1 / first_relevant_1_based_rank)."""
    if expect_insufficient_evidence:
        return 1.0 if len(retrieved_items) == 0 else 0.0

    for rank, (doc_name, page_num) in enumerate(retrieved_items, start=1):
        if _is_chunk_relevant(doc_name, page_num, expected_documents, expected_pages):
            return round(1.0 / rank, 4)
    return 0.0


def compute_mrr(reciprocal_ranks: Sequence[float]) -> float:
    """Calculate Mean Reciprocal Rank across evaluated cases."""
    if not reciprocal_ranks:
        return 0.0
    return round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4)


def compute_citation_accuracy(
    returned_citations: Sequence[tuple[str, int]],
    retrieved_items: Sequence[tuple[str, int]],
    expected_documents: Sequence[str],
    expected_pages: Sequence[int],
    *,
    expect_insufficient_evidence: bool = False,
) -> float:
    """Measure accuracy of returned citations against both retrieved metadata and ground truth."""
    if expect_insufficient_evidence:
        return 1.0 if len(returned_citations) == 0 else 0.0

    if not returned_citations:
        return 0.0

    retrieved_pairs = {(d.strip().lower(), int(p)) for d, p in retrieved_items}
    accurate = 0
    for doc_name, page_num in returned_citations:
        pair = (doc_name.strip().lower(), int(page_num))
        in_retrieved = pair in retrieved_pairs
        matches_expected = _is_chunk_relevant(
            doc_name, page_num, expected_documents, expected_pages
        )
        if in_retrieved and matches_expected:
            accurate += 1

    return round(accurate / len(returned_citations), 4)


def compute_answer_relevance(
    answer: str,
    expected_answer_points: Sequence[str],
    *,
    expect_insufficient_evidence: bool = False,
    flagged_insufficient: bool = False,
) -> float:
    """Measure coverage of expected answer points in the generated answer."""
    if expect_insufficient_evidence:
        return 1.0 if flagged_insufficient else 0.0

    if not (answer or "").strip():
        return 0.0

    if not expected_answer_points:
        return 1.0 if not flagged_insufficient else 0.0

    answer_tokens = _content_tokens(answer)
    if not answer_tokens:
        return 0.0

    point_scores: list[float] = []
    for point in expected_answer_points:
        point_tokens = _content_tokens(point)
        if not point_tokens:
            continue
        overlap = len(point_tokens & answer_tokens) / len(point_tokens)
        point_scores.append(min(1.0, overlap))

    if not point_scores:
        return 1.0
    return round(sum(point_scores) / len(point_scores), 4)


def compute_groundedness(
    answer: str,
    retrieved_texts: Sequence[str],
    *,
    verification_result: dict[str, Any] | None = None,
    expect_insufficient_evidence: bool = False,
    flagged_insufficient: bool = False,
) -> float:
    """Measure whether generated claims are supported by retrieved document evidence."""
    if expect_insufficient_evidence and flagged_insufficient:
        return 1.0

    if flagged_insufficient and not retrieved_texts:
        # Honest refusal when retrieval returned nothing is grounded (zero hallucination)
        return 1.0

    if not (answer or "").strip() or not retrieved_texts:
        return 0.0

    # Prefer actual Verification Agent claim audit when available
    if verification_result is not None:
        supported = len(verification_result.get("supported_claims") or [])
        unsupported = len(verification_result.get("unsupported_claims") or [])
        invalid_cites = len(verification_result.get("invalid_citations") or [])
        misleading = len(verification_result.get("misleading_interpretations") or [])
        total_claims = supported + unsupported
        if total_claims > 0:
            base = supported / total_claims
            penalty = 0.15 * (invalid_cites + misleading)
            return round(max(0.0, min(1.0, base - penalty)), 4)
        return 1.0 if verification_result.get("passed") else 0.0

    # Fallback for Standard RAG mode: sentence-level lexical support against retrieved chunks
    evidence_tokens = _content_tokens(" ".join(retrieved_texts))
    if not evidence_tokens:
        return 0.0

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer) if s.strip()]
    scored_sentences = 0
    supported_sentences = 0
    for sentence in sentences:
        sent_tokens = _content_tokens(sentence)
        if len(sent_tokens) < 3:
            continue
        scored_sentences += 1
        overlap_ratio = len(sent_tokens & evidence_tokens) / len(sent_tokens)
        if overlap_ratio >= 0.4:
            supported_sentences += 1

    if scored_sentences == 0:
        return 1.0 if (_content_tokens(answer) & evidence_tokens) else 0.0

    return round(supported_sentences / scored_sentences, 4)


def compute_unsupported_detection(
    *,
    expect_insufficient_evidence: bool,
    flagged_insufficient: bool,
    citation_count: int,
) -> float | None:
    """Return 1.0 if an insufficient-evidence question was accurately detected, else 0.0.

    Returns None for normal answerable cases so the aggregate rate reflects only negative cases.
    """
    if not expect_insufficient_evidence:
        return None
    return 1.0 if (flagged_insufficient and citation_count == 0) else 0.0


def validate_orchestrator_sequence(
    execution_trace: Sequence[dict[str, Any]],
    *,
    insufficient_evidence: bool,
    max_revisions: int = 2,
) -> bool:
    """Verify that the orchestrator followed the exact expected agent sequence."""
    if len(execution_trace) < 4:
        return False

    names = [str(step.get("agent_name", "")) for step in execution_trace]
    statuses = [str(step.get("status", "")) for step in execution_trace]

    if names[0] != "Task Router" or names[1] != "Research Agent":
        return False

    if insufficient_evidence:
        return (
            names == ["Task Router", "Research Agent", "Analysis Agent", "Verification Agent"]
            and statuses[2] == "skipped"
            and statuses[3] == "skipped"
        )

    # Remaining steps must alternate Analysis Agent -> Verification Agent (1 initial + up to max_revisions)
    tail = names[2:]
    if len(tail) % 2 != 0:
        return False
    cycles = len(tail) // 2
    if cycles < 1 or cycles > (max_revisions + 1):
        return False

    for idx in range(0, len(tail), 2):
        if tail[idx] != "Analysis Agent" or tail[idx + 1] != "Verification Agent":
            return False

    return True
