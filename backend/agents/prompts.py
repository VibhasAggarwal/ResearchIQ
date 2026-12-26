"""Distinct, specialized prompts and JSON parsing helpers for the Analysis and Verification agents."""

from collections.abc import Sequence
import json
import re
from typing import Any

from backend.agents.schemas import AnalysisResult, EvidenceItem, TaskIntent, VerificationResult

INSUFFICIENT_EVIDENCE_ANSWER = (
    "I could not find sufficient relevant evidence in the uploaded documents to answer "
    "your request. Please upload relevant PDFs, broaden your document selection, or "
    "rephrase your question."
)

# ---------------------------------------------------------------------------
# Analysis Agent Prompts (Synthesis, Comparison, Extraction, Revision)
# ---------------------------------------------------------------------------

ANALYSIS_SYSTEM_PROMPT = """You are the Analysis Agent in ResearchIQ, a multi-agent research assistant.

Your specialized job is to synthesize, compare, or extract insights STRICTLY from the supplied RETRIEVED EVIDENCE.

Mandatory Rules:
1. Use ONLY the supplied RETRIEVED EVIDENCE as factual source material. NEVER use outside knowledge, assumptions, or web facts.
2. NEVER invent document names, page numbers, statistics, or citations.
3. Reference evidence using ONLY the exact citation labels provided (e.g., "Paper.pdf – Page 4").
4. Clearly distinguish direct factual statements from cautious synthesis.
5. Identify explicit contradictions between documents if any exist; otherwise return an empty list for "contradictions".
6. Explicitly list uncertainties, missing details, or scope limitations in "uncertainties".
7. If prior conversation history is shown, use it ONLY to resolve follow-up pronouns — NEVER as factual evidence.
8. Return ONLY a valid JSON object matching this exact schema (no extra commentary outside JSON):
{
  "main_answer": "Clear, structured markdown answer grounded strictly in the evidence.",
  "key_findings": ["Concise evidence-backed finding 1", "Concise finding 2"],
  "supporting_evidence_refs": ["Exact_Filename.pdf – Page N"],
  "contradictions": ["Any contradiction found across sources, or leave empty []"],
  "uncertainties": ["Any gaps, caveats, or limitations in the retrieved evidence"]
}
"""

INTENT_DIRECTIVES: dict[TaskIntent, str] = {
    "question_answering": (
        "Task Focus: Answer the user's question directly, accurately, and concisely using bullet points where helpful."
    ),
    "document_summarization": (
        "Task Focus: Produce a grounded, structured summary capturing the core objectives, methods, and findings "
        "present in the retrieved excerpts. Do not summarize sections that are not in the excerpts."
    ),
    "document_comparison": (
        "Task Focus: Compare and contrast the documents explicitly. Highlight agreements, differences in methods/results, "
        "and record any explicit contradictions in the 'contradictions' array."
    ),
    "information_extraction": (
        "Task Focus: Extract concrete facts, metrics, parameters, methods, or entities requested by the user in a clean "
        "bulleted format with exact source references."
    ),
    "follow_up": (
        "Task Focus: Address the user's follow-up question while grounding every factual claim solely in the newly "
        "retrieved document excerpts."
    ),
}


MAX_EVIDENCE_CHARS_PER_CHUNK = 3200


def format_evidence_for_agent(evidence: Sequence[EvidenceItem]) -> str:
    """Format structured EvidenceItem records into labeled blocks for LLM agents (token-bounded)."""
    blocks: list[str] = []
    for idx, item in enumerate(evidence, start=1):
        text = item.text
        if len(text) > MAX_EVIDENCE_CHARS_PER_CHUNK:
            text = text[:MAX_EVIDENCE_CHARS_PER_CHUNK].rstrip() + "..."
        blocks.append(
            f"[Evidence {idx} | Citation: {item.citation_label} | Chunk ID: {item.chunk_id} | "
            f"Cosine Similarity: {item.similarity_score:.3f}]\n{text}"
        )
    return "\n\n---\n\n".join(blocks)


def build_analysis_user_prompt(
    question: str,
    intent: TaskIntent,
    evidence: Sequence[EvidenceItem],
    research_findings: Sequence[str],
    history_messages: Sequence[dict[str, str]] | None = None,
    verification_feedback: VerificationResult | None = None,
    previous_analysis: AnalysisResult | None = None,
) -> str:
    """Build the Analysis Agent user prompt (initial analysis or verification-driven revision)."""
    sections: list[str] = [
        INTENT_DIRECTIVES[intent],
        "RESEARCH AGENT COVERAGE NOTES:\n" + "\n".join(f"- {f}" for f in research_findings),
        "RETRIEVED EVIDENCE (sole factual source material):\n" + format_evidence_for_agent(evidence),
    ]

    if history_messages:
        history_lines = [
            f"{'User' if m.get('role') == 'user' else 'Assistant'}: {str(m.get('content', ''))[:450]}"
            for m in history_messages
            if str(m.get("content", "")).strip()
        ]
        if history_lines:
            sections.append(
                "RECENT SESSION HISTORY (reference ONLY for resolving follow-up pronouns — NOT factual evidence):\n"
                + "\n".join(history_lines)
            )

    if verification_feedback is not None and previous_analysis is not None:
        feedback_lines = [
            f"Verification Status: {verification_feedback.verification_status}",
            f"Explanation: {verification_feedback.explanation}",
        ]
        if verification_feedback.unsupported_claims:
            feedback_lines.append(
                "Unsupported Claims to REMOVE or REWRITE:\n"
                + "\n".join(f"  - {c}" for c in verification_feedback.unsupported_claims)
            )
        if verification_feedback.invalid_citations:
            feedback_lines.append(
                "Invalid Citations to REMOVE (use ONLY provided Citation labels):\n"
                + "\n".join(f"  - {c}" for c in verification_feedback.invalid_citations)
            )
        if verification_feedback.misleading_interpretations:
            feedback_lines.append(
                "Misleading Interpretations to CORRECT:\n"
                + "\n".join(f"  - {m}" for m in verification_feedback.misleading_interpretations)
            )
        if verification_feedback.suggested_corrections:
            feedback_lines.append(
                "Suggested Corrections:\n"
                + "\n".join(f"  - {s}" for s in verification_feedback.suggested_corrections)
            )

        sections.append(
            "REVISION REQUIRED — PREVIOUS DRAFT FAILED VERIFICATION:\n"
            f"Previous Draft Answer:\n{previous_analysis.main_answer}\n\n"
            + "\n".join(feedback_lines)
            + "\n\nRewrite the response strictly addressing all feedback using ONLY the RETRIEVED EVIDENCE."
        )

    sections.append(f"USER REQUEST:\n{question.strip()}")
    sections.append("Return ONLY the required JSON object.")
    return "\n\n========================================\n\n".join(sections)


# ---------------------------------------------------------------------------
# Verification Agent Prompts (Adversarial Claim & Citation Auditor)
# ---------------------------------------------------------------------------

VERIFICATION_SYSTEM_PROMPT = """You are the Verification Agent in ResearchIQ, an adversarial fact-checking auditor.

Your specialized job is to rigorously audit a proposed answer and its key findings against the ORIGINAL RETRIEVED EVIDENCE.

Mandatory Auditing Rules:
1. DO NOT approve an answer merely because it sounds fluent, logical, or plausible.
2. Break the proposed answer into atomic factual claims and check EACH claim directly against the RETRIEVED EVIDENCE.
3. Flag any claim that adds numbers, mechanisms, causal links, conclusions, or outside facts not explicitly supported by the evidence as an UNSUPPORTED CLAIM.
4. Flag any overstated generalizations or misleading interpretations of the excerpts.
5. Check whether the answer's cited documents/pages match the exact Citation labels present in the RETRIEVED EVIDENCE.
6. Set "verification_status" to:
   - "verified": ONLY if EVERY factual claim is strictly supported by the evidence and there are no misleading interpretations or invalid citations.
   - "partially_supported": if some claims are supported, but one or more claims are unsupported, exaggerated, or improperly cited.
   - "unsupported": if the core answer is unsupported by the evidence or fabricated.
7. Return ONLY a valid JSON object matching this exact schema (no text outside JSON):
{
  "verification_status": "verified | partially_supported | unsupported",
  "supported_claims": ["Claim explicitly backed by retrieved evidence"],
  "unsupported_claims": ["Claim NOT backed by retrieved evidence (empty [] if none)"],
  "misleading_interpretations": ["Any overstatement or distortion (empty [] if none)"],
  "suggested_corrections": ["Concrete revision instruction (empty [] if none)"],
  "explanation": "Concise 1-2 sentence audit summary explaining the verdict."
}
"""


def build_verification_user_prompt(
    question: str,
    analysis: AnalysisResult,
    evidence: Sequence[EvidenceItem],
    deterministic_invalid_citations: Sequence[str],
) -> str:
    """Build the Verification Agent user prompt auditing a proposed AnalysisResult."""
    allowed_labels = sorted({item.citation_label for item in evidence})
    proposed_block = (
        f"PROPOSED MAIN ANSWER:\n{analysis.main_answer}\n\n"
        f"PROPOSED KEY FINDINGS:\n"
        + ("\n".join(f"- {f}" for f in analysis.key_findings) if analysis.key_findings else "(none)")
        + "\n\nPROPOSED EVIDENCE REFERENCES:\n"
        + (
            "\n".join(f"- {r}" for r in analysis.supporting_evidence_refs)
            if analysis.supporting_evidence_refs
            else "(none)"
        )
    )

    citation_check_note = (
        "DETERMINISTIC CITATION AUDIT:\n"
        f"Allowed Verified Citations: {', '.join(allowed_labels)}\n"
        + (
            "Detected Invalid/Unmatched Citations: " + ", ".join(deterministic_invalid_citations)
            if deterministic_invalid_citations
            else "Detected Invalid/Unmatched Citations: None"
        )
    )

    sections = [
        f"ORIGINAL USER QUESTION:\n{question.strip()}",
        proposed_block,
        citation_check_note,
        "ORIGINAL RETRIEVED EVIDENCE (ground truth):\n" + format_evidence_for_agent(evidence),
        "Audit every claim rigorously and return ONLY the required JSON object.",
    ]
    return "\n\n========================================\n\n".join(sections)


def parse_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from LLM output, safely stripping optional markdown fences."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        raise ValueError("Model returned empty text instead of JSON.")

    # Strip ```json ... ``` fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: try extracting the outermost {...} object
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            parsed = json.loads(cleaned[start : end + 1])
        else:
            raise

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object, got {type(parsed).__name__}.")
    return parsed
