"""Lightweight deterministic rule-based task router for the multi-agent workflow."""

from dataclasses import dataclass
import re

from backend.agents.schemas import TaskIntent

_COMPARISON_PATTERNS = (
    re.compile(r"\b(compare|comparison|contrast|differ|differences|similarities)\b", re.IGNORECASE),
    re.compile(r"\b(versus|vs\.?|contradict|contradictions|disagree)\b", re.IGNORECASE),
    re.compile(r"\bacross\s+(both|all|the|these|multiple)\s+(papers|documents|studies|reports|pdfs)\b", re.IGNORECASE),
)

_SUMMARIZATION_PATTERNS = (
    re.compile(r"\b(summarize|summary|summarise|overview|tl;?dr|recap)\b", re.IGNORECASE),
    re.compile(r"\b(main\s+points|key\s+takeaways|high[- ]level\s+summary|executive\s+summary)\b", re.IGNORECASE),
)

_EXTRACTION_PATTERNS = (
    re.compile(r"\b(extract|enumerate|list\s+all|list\s+the|identify\s+all|find\s+all)\b", re.IGNORECASE),
    re.compile(r"\b(what\s+metrics|what\s+parameters|what\s+numbers|what\s+datasets|extract\s+key)\b", re.IGNORECASE),
)

_FOLLOW_UP_PATTERNS = (
    re.compile(r"\b(elaborate|expand\s+on|tell\s+me\s+more|explain\s+that|clarify\s+that)\b", re.IGNORECASE),
    re.compile(r"\b(what\s+about\s+(it|them|that|those)|can\s+you\s+go\s+deeper|follow[- ]?up)\b", re.IGNORECASE),
    re.compile(r"^(and\s+|also\s+|what\s+else|why\s+is\s+that|how\s+does\s+it)\b", re.IGNORECASE),
)


@dataclass(frozen=True)
class RoutingDecision:
    """Result of classifying a user's research request."""

    intent: TaskIntent
    reason: str


def classify_task(
    question: str,
    *,
    has_history: bool = False,
    selected_document_count: int = 0,
) -> RoutingDecision:
    """Classify user intent deterministically without making an LLM call."""
    text = (question or "").strip()

    for pattern in _COMPARISON_PATTERNS:
        if pattern.search(text):
            return RoutingDecision(
                intent="document_comparison",
                reason="Detected comparison/contrast phrasing in query.",
            )

    for pattern in _SUMMARIZATION_PATTERNS:
        if pattern.search(text):
            return RoutingDecision(
                intent="document_summarization",
                reason="Detected summarization/overview phrasing in query.",
            )

    for pattern in _EXTRACTION_PATTERNS:
        if pattern.search(text):
            return RoutingDecision(
                intent="information_extraction",
                reason="Detected structured extraction/listing phrasing in query.",
            )

    if has_history:
        for pattern in _FOLLOW_UP_PATTERNS:
            if pattern.search(text):
                return RoutingDecision(
                    intent="follow_up",
                    reason="Detected follow-up reference with active session history.",
                )

    if selected_document_count >= 2 and re.search(r"\b(both|each|between)\b", text, re.IGNORECASE):
        return RoutingDecision(
            intent="document_comparison",
            reason="Multiple documents explicitly selected with multi-document phrasing.",
        )

    return RoutingDecision(
        intent="question_answering",
        reason="Defaulted to grounded question answering.",
    )
