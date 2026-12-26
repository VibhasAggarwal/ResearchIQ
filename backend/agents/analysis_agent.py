"""Analysis Agent: synthesizes grounded answers, patterns, contradictions, and revisions from retrieved evidence."""

from collections.abc import Sequence
import logging

from backend.agents.prompts import (
    ANALYSIS_SYSTEM_PROMPT,
    build_analysis_user_prompt,
    parse_json_object,
)
from backend.agents.schemas import AnalysisResult, ResearchResult, VerificationResult
from backend.services.gemini_service import GeminiService

logger = logging.getLogger(__name__)

ANALYSIS_MAX_OUTPUT_TOKENS = 2048
ANALYSIS_TEMPERATURE = 0.15


class AnalysisAgentError(Exception):
    """Raised when the Analysis Agent cannot produce a valid structured analysis."""


def _as_str_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


class AnalysisAgent:
    """Specialized analytical agent that reasons strictly over curated ResearchResult evidence."""

    name = "Analysis Agent"

    def __init__(
        self,
        gemini_service: GeminiService,
        max_output_tokens: int = ANALYSIS_MAX_OUTPUT_TOKENS,
    ) -> None:
        self.gemini_service = gemini_service
        self.max_output_tokens = max_output_tokens

    def run(
        self,
        question: str,
        research_result: ResearchResult,
        *,
        history_messages: Sequence[dict[str, str]] | None = None,
        verification_feedback: VerificationResult | None = None,
        previous_analysis: AnalysisResult | None = None,
        revision_number: int = 0,
    ) -> AnalysisResult:
        """Analyze retrieved evidence using Gemini and return a structured AnalysisResult."""
        if not research_result.evidence:
            raise AnalysisAgentError(
                "Analysis Agent cannot run without retrieved document evidence."
            )

        user_prompt = build_analysis_user_prompt(
            question=question,
            intent=research_result.intent,
            evidence=research_result.evidence,
            research_findings=research_result.findings,
            history_messages=history_messages,
            verification_feedback=verification_feedback,
            previous_analysis=previous_analysis,
        )

        generation = self.gemini_service.generate_answer(
            system_prompt=ANALYSIS_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=ANALYSIS_TEMPERATURE,
            max_output_tokens=self.max_output_tokens,
            response_mime_type="application/json",
        )

        try:
            payload = parse_json_object(generation.text)
        except Exception as exc:
            raise AnalysisAgentError(
                f"Analysis Agent received malformed structured JSON from Gemini: {exc}"
            ) from exc

        main_answer = str(payload.get("main_answer", "")).strip()
        if not main_answer:
            raise AnalysisAgentError("Analysis Agent returned an empty 'main_answer'.")

        result = AnalysisResult(
            main_answer=main_answer,
            key_findings=_as_str_list(payload.get("key_findings")),
            supporting_evidence_refs=_as_str_list(payload.get("supporting_evidence_refs")),
            contradictions=_as_str_list(payload.get("contradictions")),
            uncertainties=_as_str_list(payload.get("uncertainties")),
            revision_number=revision_number,
        )

        logger.info(
            "AnalysisAgent complete: revision=%d findings=%d contradictions=%d",
            revision_number,
            len(result.key_findings),
            len(result.contradictions),
        )
        return result
