"""Verification Agent: audits factual claims and validates citations strictly against retrieved evidence."""

import logging
import re

from backend.agents.prompts import (
    VERIFICATION_SYSTEM_PROMPT,
    build_verification_user_prompt,
    parse_json_object,
)
from backend.agents.schemas import (
    AnalysisResult,
    EvidenceItem,
    ResearchResult,
    VerificationResult,
)
from backend.services.gemini_service import GeminiService

logger = logging.getLogger(__name__)

VERIFICATION_MAX_OUTPUT_TOKENS = 1536
VERIFICATION_TEMPERATURE = 0.0

# Matches inline or reference citations like "Paper.pdf – Page 4", "Paper.pdf - page 12", "(Paper.pdf, Page 3)"
_CITATION_PATTERN = re.compile(
    r"([A-Za-z0-9_.\- ]+\.pdf)\s*(?:[–—\-,|:]|\s)+\s*[Pp](?:age|g\.?)\s*(\d+)",
    re.IGNORECASE,
)


class VerificationAgentError(Exception):
    """Raised when the Verification Agent fails to audit a proposed analysis."""


def _as_str_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def audit_citations_against_evidence(
    analysis: AnalysisResult,
    evidence: list[EvidenceItem],
) -> tuple[list[str], list[str]]:
    """Deterministically validate all cited document/page references against retrieved metadata.

    Returns:
        `(valid_source_references, invalid_citations)`
    """
    allowed_pairs: set[tuple[str, int]] = {
        (item.document_name.strip().lower(), int(item.page_number)) for item in evidence
    }
    valid_labels = sorted({item.citation_label for item in evidence})

    invalid_citations: list[str] = []
    seen_invalid: set[str] = set()

    # 1. Check explicit supporting_evidence_refs array
    for ref in analysis.supporting_evidence_refs:
        cleaned_ref = ref.strip()
        if not cleaned_ref:
            continue
        matches = list(_CITATION_PATTERN.finditer(cleaned_ref))
        if not matches:
            # Non-matching format or invented reference label
            if cleaned_ref.lower() not in {lbl.lower() for lbl in valid_labels}:
                if cleaned_ref not in seen_invalid:
                    seen_invalid.add(cleaned_ref)
                    invalid_citations.append(cleaned_ref)
            continue

        for match in matches:
            doc_name = match.group(1).strip()
            page_num = int(match.group(2))
            if (doc_name.lower(), page_num) not in allowed_pairs:
                bad_label = f"{doc_name} – Page {page_num}"
                if bad_label not in seen_invalid:
                    seen_invalid.add(bad_label)
                    invalid_citations.append(bad_label)

    # 2. Scan inline PDF/page citations inside main_answer and key_findings
    text_to_scan = "\n".join([analysis.main_answer, *analysis.key_findings])
    for match in _CITATION_PATTERN.finditer(text_to_scan):
        doc_name = match.group(1).strip()
        page_num = int(match.group(2))
        if (doc_name.lower(), page_num) not in allowed_pairs:
            bad_label = f"{doc_name} – Page {page_num}"
            if bad_label not in seen_invalid:
                seen_invalid.add(bad_label)
                invalid_citations.append(bad_label)

    return valid_labels, invalid_citations


class VerificationAgent:
    """Specialized adversarial verification agent that checks claims and citations against evidence."""

    name = "Verification Agent"

    def __init__(
        self,
        gemini_service: GeminiService,
        max_output_tokens: int = VERIFICATION_MAX_OUTPUT_TOKENS,
    ) -> None:
        self.gemini_service = gemini_service
        self.max_output_tokens = max_output_tokens

    def run(
        self,
        question: str,
        analysis_result: AnalysisResult,
        research_result: ResearchResult,
    ) -> VerificationResult:
        """Verify factual claims and citations in AnalysisResult against original ResearchResult."""
        if not research_result.evidence:
            return VerificationResult(
                verification_status="unsupported",
                passed=False,
                supported_claims=[],
                unsupported_claims=["Answer was proposed without supporting retrieved evidence."],
                invalid_citations=[],
                misleading_interpretations=[],
                valid_source_references=[],
                suggested_corrections=["Refuse to answer when no relevant evidence exists."],
                explanation="Verification failed because no retrieved evidence supports the answer.",
            )

        # Layer 1: Deterministic metadata citation validation (cannot be bypassed by LLM)
        valid_refs, invalid_citations = audit_citations_against_evidence(
            analysis=analysis_result,
            evidence=research_result.evidence,
        )

        # Layer 2: Claim-by-claim adversarial verification via Gemini
        user_prompt = build_verification_user_prompt(
            question=question,
            analysis=analysis_result,
            evidence=research_result.evidence,
            deterministic_invalid_citations=invalid_citations,
        )

        generation = self.gemini_service.generate_answer(
            system_prompt=VERIFICATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=VERIFICATION_TEMPERATURE,
            max_output_tokens=self.max_output_tokens,
            response_mime_type="application/json",
        )

        try:
            payload = parse_json_object(generation.text)
        except Exception as exc:
            raise VerificationAgentError(
                f"Verification Agent received malformed structured JSON from Gemini: {exc}"
            ) from exc

        raw_status = str(payload.get("verification_status", "")).strip().lower()
        if raw_status not in {"verified", "partially_supported", "unsupported"}:
            raw_status = "partially_supported"

        supported_claims = _as_str_list(payload.get("supported_claims"))
        unsupported_claims = _as_str_list(payload.get("unsupported_claims"))
        misleading = _as_str_list(payload.get("misleading_interpretations"))
        suggested_corrections = _as_str_list(payload.get("suggested_corrections"))
        explanation = str(payload.get("explanation", "")).strip()

        if invalid_citations:
            suggested_corrections.append(
                "Remove invalid citations not present in retrieved evidence: "
                + ", ".join(invalid_citations)
            )

        # Strict enforcement policy: NEVER approve if any unsupported claim, misleading interpretation, or bad citation exists
        has_violations = bool(unsupported_claims or invalid_citations or misleading)

        if has_violations:
            passed = False
            if raw_status == "unsupported" or (not supported_claims and unsupported_claims):
                final_status = "unsupported"
            else:
                final_status = "partially_supported"
        elif raw_status == "verified":
            passed = True
            final_status = "verified"
        else:
            passed = False
            final_status = raw_status

        if not explanation:
            if passed:
                explanation = (
                    f"All {len(supported_claims)} audited claim(s) and citations are grounded "
                    "in the retrieved document evidence."
                )
            else:
                explanation = (
                    f"Verification flagged {len(unsupported_claims)} unsupported claim(s), "
                    f"{len(invalid_citations)} invalid citation(s), and "
                    f"{len(misleading)} misleading interpretation(s)."
                )

        logger.info(
            "VerificationAgent complete: status=%s passed=%s supported=%d unsupported=%d invalid_citations=%d",
            final_status,
            passed,
            len(supported_claims),
            len(unsupported_claims),
            len(invalid_citations),
        )

        return VerificationResult(
            verification_status=final_status,
            passed=passed,
            supported_claims=supported_claims,
            unsupported_claims=unsupported_claims,
            invalid_citations=invalid_citations,
            misleading_interpretations=misleading,
            valid_source_references=valid_refs,
            suggested_corrections=suggested_corrections,
            explanation=explanation,
        )
