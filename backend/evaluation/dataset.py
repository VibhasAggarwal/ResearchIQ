"""Evaluation datasets: reference test cases and dynamic case builder for uploaded PDFs."""

import re

from backend.evaluation.schemas import EvaluationCase
from backend.services.document_manager import DocumentManager

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def get_reference_benchmark_dataset() -> list[EvaluationCase]:
    """Return a structured reference dataset covering factual, multi-PDF, contradictory, and unsupported cases."""
    return [
        EvaluationCase(
            case_id="ref_factual_crispr",
            question="How do high-fidelity SpCas9 variants affect off-target DNA cleavage?",
            category="factual",
            expected_documents=["CRISPR_Gene_Editing.pdf"],
            expected_pages=[2],
            expected_answer_points=[
                "high-fidelity SpCas9 variants",
                "truncated guide RNAs",
                "reduce unintended off-target DNA cleavage by more than 80 percent",
            ],
            expect_insufficient_evidence=False,
        ),
        EvaluationCase(
            case_id="ref_factual_battery",
            question="What room-temperature ionic conductivity do argyrodite sulfide solid electrolytes achieve?",
            category="factual",
            expected_documents=["Solid_State_Batteries.pdf"],
            expected_pages=[2],
            expected_answer_points=[
                "argyrodite sulfide electrolytes",
                "room-temperature ionic conductivity above 10 mS/cm",
            ],
            expect_insufficient_evidence=False,
        ),
        EvaluationCase(
            case_id="ref_multi_doc_comparison",
            question="Compare the core technical breakthroughs described across CRISPR_Gene_Editing.pdf and Solid_State_Batteries.pdf.",
            category="multi_document",
            expected_documents=["CRISPR_Gene_Editing.pdf", "Solid_State_Batteries.pdf"],
            expected_pages=[],
            expected_answer_points=[
                "SpCas9 off-target cleavage reduction",
                "sulfide solid electrolyte ionic conductivity",
            ],
            expect_insufficient_evidence=False,
        ),
        EvaluationCase(
            case_id="ref_insufficient_croissant",
            question="What is the traditional recipe for French sourdough croissants?",
            category="insufficient_evidence",
            expected_documents=[],
            expected_pages=[],
            expected_answer_points=[],
            expect_insufficient_evidence=True,
        ),
    ]


def _pick_representative_sentence(page_text: str) -> str:
    """Select an informative non-trivial sentence from an extracted PDF page."""
    candidates = [
        s.strip()
        for s in _SENTENCE_RE.split(page_text or "")
        if len(s.strip()) >= 35
    ]
    if candidates:
        return candidates[0][:240]
    return (page_text or "").strip()[:240]


def build_cases_from_uploaded_documents(
    document_manager: DocumentManager,
    max_docs: int = 4,
    *,
    user_id: str | None = None,
) -> list[EvaluationCase]:
    """Generate genuine grounded evaluation cases from the user's actually uploaded PDFs."""
    listed = document_manager.list_documents(user_id=user_id, limit=max_docs)
    if not listed.documents:
        return []

    cases: list[EvaluationCase] = []
    selected_docs = listed.documents[:max_docs]

    for idx, summary in enumerate(selected_docs, start=1):
        detail = document_manager.get_document(summary.document_id, user_id=user_id)
        text_pages = [p for p in detail.pages if p.has_text and p.text.strip()]
        if not text_pages:
            continue

        # Prefer a content page (e.g., last or second page if multi-page) to test real page tracking
        target_page = text_pages[1] if len(text_pages) >= 2 else text_pages[0]
        sentence = _pick_representative_sentence(target_page.text)
        # Extract key phrase words to form a realistic factual question grounded in that page
        key_fragment = sentence[:140].rstrip(".,;:")

        cases.append(
            EvaluationCase(
                case_id=f"doc_{idx}_factual_p{target_page.page_number}",
                question=f"According to {summary.filename}, what is stated regarding: {key_fragment}?",
                category="factual",
                expected_documents=[summary.filename],
                expected_pages=[target_page.page_number],
                expected_answer_points=[sentence],
                expect_insufficient_evidence=False,
            )
        )

    # Add a multi-document comparison case when 2+ documents are uploaded
    if len(selected_docs) >= 2:
        doc_a = selected_docs[0]
        doc_b = selected_docs[1]
        cases.append(
            EvaluationCase(
                case_id="multi_doc_comparison",
                question=f"Compare the main findings and topics covered in {doc_a.filename} and {doc_b.filename}.",
                category="multi_document",
                expected_documents=[doc_a.filename, doc_b.filename],
                expected_pages=[],
                expected_answer_points=[doc_a.filename.replace(".pdf", ""), doc_b.filename.replace(".pdf", "")],
                expect_insufficient_evidence=False,
                selected_document_ids=[doc_a.document_id, doc_b.document_id],
            )
        )

    # Always include an out-of-domain negative case to verify unsupported-answer detection
    cases.append(
        EvaluationCase(
            case_id="negative_insufficient_evidence",
            question="What is the traditional recipe and baking temperature for French sourdough croissants?",
            category="insufficient_evidence",
            expected_documents=[],
            expected_pages=[],
            expected_answer_points=[],
            expect_insufficient_evidence=True,
        )
    )

    return cases
