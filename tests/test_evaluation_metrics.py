"""Unit tests verifying exact mathematical accuracy of all Phase 5 evaluation metrics."""

from backend.evaluation.metrics import (
    compute_answer_relevance,
    compute_citation_accuracy,
    compute_groundedness,
    compute_mrr,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
    compute_unsupported_detection,
    validate_orchestrator_sequence,
)


def test_retrieval_precision_recall_and_mrr_known_values() -> None:
    retrieved = [
        ("Other.pdf", 1),
        ("PaperA.pdf", 4),
        ("Other.pdf", 2),
        ("PaperA.pdf", 7),
    ]
    # Expected PaperA.pdf pages [4, 7] -> 2 of 4 retrieved are relevant -> P@4 = 0.5, R@4 = 1.0, RR = 1/2 = 0.5
    precision, rel_count = compute_precision_at_k(retrieved, ["PaperA.pdf"], [4, 7])
    recall = compute_recall_at_k(retrieved, ["PaperA.pdf"], [4, 7])
    rr = compute_reciprocal_rank(retrieved, ["PaperA.pdf"], [4, 7])

    assert rel_count == 2
    assert precision == 0.5
    assert recall == 1.0
    assert rr == 0.5

    # Missing second expected page (page 9) -> Recall = 1/2 = 0.5
    recall_partial = compute_recall_at_k(retrieved, ["PaperA.pdf"], [4, 9])
    assert recall_partial == 0.5

    # MRR across [1.0, 0.5, 0.0] = 0.5
    assert compute_mrr([1.0, 0.5, 0.0]) == 0.5

    # Insufficient-evidence case: 0 retrieved chunks scores 1.0; non-empty scores 0.0
    assert compute_precision_at_k([], [], [], expect_insufficient_evidence=True) == (1.0, 0)
    assert compute_recall_at_k([], [], [], expect_insufficient_evidence=True) == 1.0
    assert compute_precision_at_k([("PaperA.pdf", 1)], [], [], expect_insufficient_evidence=True) == (0.0, 0)


def test_citation_accuracy_validation() -> None:
    retrieved = [("PaperA.pdf", 4), ("PaperB.pdf", 2)]

    # 1 valid & expected, 1 unretrieved/hallucinated -> 0.5
    acc = compute_citation_accuracy(
        returned_citations=[("PaperA.pdf", 4), ("Fake.pdf", 99)],
        retrieved_items=retrieved,
        expected_documents=["PaperA.pdf"],
        expected_pages=[4],
    )
    assert acc == 0.5

    # Perfect citation match -> 1.0
    assert (
        compute_citation_accuracy(
            returned_citations=[("PaperA.pdf", 4)],
            retrieved_items=retrieved,
            expected_documents=["PaperA.pdf"],
            expected_pages=[4],
        )
        == 1.0
    )

    # Unsupported case: 0 citations -> 1.0; any citation -> 0.0
    assert compute_citation_accuracy([], [], [], [], expect_insufficient_evidence=True) == 1.0
    assert compute_citation_accuracy([("PaperA.pdf", 4)], retrieved, [], [], expect_insufficient_evidence=True) == 0.0


def test_answer_relevance_groundedness_and_unsupported_detection() -> None:
    # Answer relevance covers expected points
    rel = compute_answer_relevance(
        answer="High-fidelity SpCas9 variants reduce off-target DNA cleavage by 80 percent.",
        expected_answer_points=["high-fidelity SpCas9 variants", "off-target DNA cleavage 80 percent"],
    )
    assert rel == 1.0

    # Groundedness from VerificationResult: 3 supported, 1 unsupported -> 0.75
    g_ver = compute_groundedness(
        answer="Claim 1. Claim 2. Claim 3. Unsupported claim.",
        retrieved_texts=["Evidence text"],
        verification_result={
            "passed": False,
            "supported_claims": ["c1", "c2", "c3"],
            "unsupported_claims": ["u1"],
            "invalid_citations": [],
            "misleading_interpretations": [],
        },
    )
    assert g_ver == 0.75

    # Groundedness fallback for Standard RAG (lexical sentence support)
    g_rag = compute_groundedness(
        answer="Sulfide solid electrolytes achieve 10 mS/cm conductivity. Elephants fly to Mars daily.",
        retrieved_texts=["Argyrodite sulfide solid electrolytes achieve 10 mS/cm ionic conductivity."],
    )
    assert g_rag == 0.5

    # Unsupported detection
    assert compute_unsupported_detection(expect_insufficient_evidence=False, flagged_insufficient=False, citation_count=1) is None
    assert compute_unsupported_detection(expect_insufficient_evidence=True, flagged_insufficient=True, citation_count=0) == 1.0
    assert compute_unsupported_detection(expect_insufficient_evidence=True, flagged_insufficient=False, citation_count=1) == 0.0


def test_orchestrator_sequence_validator() -> None:
    valid_standard = [
        {"agent_name": "Task Router", "status": "completed"},
        {"agent_name": "Research Agent", "status": "completed"},
        {"agent_name": "Analysis Agent", "status": "completed"},
        {"agent_name": "Verification Agent", "status": "completed"},
    ]
    assert validate_orchestrator_sequence(valid_standard, insufficient_evidence=False) is True

    valid_with_revision = [
        {"agent_name": "Task Router", "status": "completed"},
        {"agent_name": "Research Agent", "status": "completed"},
        {"agent_name": "Analysis Agent", "status": "completed"},
        {"agent_name": "Verification Agent", "status": "revision_requested"},
        {"agent_name": "Analysis Agent", "status": "completed"},
        {"agent_name": "Verification Agent", "status": "completed"},
    ]
    assert validate_orchestrator_sequence(valid_with_revision, insufficient_evidence=False) is True

    valid_insufficient = [
        {"agent_name": "Task Router", "status": "completed"},
        {"agent_name": "Research Agent", "status": "completed"},
        {"agent_name": "Analysis Agent", "status": "skipped"},
        {"agent_name": "Verification Agent", "status": "skipped"},
    ]
    assert validate_orchestrator_sequence(valid_insufficient, insufficient_evidence=True) is True

    invalid_order = [
        {"agent_name": "Analysis Agent", "status": "completed"},
        {"agent_name": "Research Agent", "status": "completed"},
        {"agent_name": "Verification Agent", "status": "completed"},
        {"agent_name": "Task Router", "status": "completed"},
    ]
    assert validate_orchestrator_sequence(invalid_order, insufficient_evidence=False) is False
