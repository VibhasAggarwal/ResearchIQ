"""Research Agent: retrieves, curates, and evaluates evidence sufficiency via the existing RAG retrieval service."""

from collections import defaultdict
import logging
import math
from typing import Any

from backend.agents.schemas import EvidenceItem, ResearchResult, TaskIntent
from backend.services.document_manager import DocumentManager, DocumentNotFoundError
from backend.services.rag_service import build_verified_citations
from backend.services.retrieval_service import RetrievalService
from backend.services.vector_store import VectorSearchHit

logger = logging.getLogger(__name__)

MAX_COMPARISON_DOCS = 5
SUMMARIZATION_MIN_TOP_K = 8
SUMMARIZATION_MAX_TOP_K = 12


def _hit_to_evidence(hit: VectorSearchHit) -> EvidenceItem:
    return EvidenceItem(
        chunk_id=hit.chunk_id,
        document_id=hit.document_id,
        document_name=hit.document_name,
        page_number=hit.page_number,
        chunk_index=hit.chunk_index,
        total_chunks=hit.total_chunks,
        text=hit.text,
        similarity_score=hit.similarity_score,
        distance=hit.distance,
        citation_label=f"{hit.document_name} – Page {hit.page_number}",
    )


class ResearchAgent:
    """Specialized retrieval & evidence curation agent built on top of RetrievalService."""

    name = "Research Agent"

    def __init__(
        self,
        retrieval_service: RetrievalService,
        document_manager: DocumentManager | None = None,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.document_manager = document_manager or retrieval_service.document_manager

    def _resolve_target_documents(
        self,
        document_id: str | None,
        selected_document_ids: list[str] | None,
        intent: TaskIntent,
        *,
        user_id: str | None = None,
    ) -> list[str]:
        """Resolve and validate the list of target document IDs owned by user_id."""
        explicit_ids: list[str] = []
        if selected_document_ids:
            for doc_id in selected_document_ids:
                cleaned = (doc_id or "").strip()
                if cleaned and cleaned not in explicit_ids:
                    explicit_ids.append(cleaned)
        if document_id:
            cleaned = document_id.strip()
            if cleaned and cleaned not in explicit_ids:
                explicit_ids.append(cleaned)

        # Validate explicitly requested document IDs belong to this user
        if explicit_ids and self.document_manager is not None:
            for doc_id in explicit_ids:
                if not self.document_manager.has_document(doc_id, user_id=user_id):
                    raise DocumentNotFoundError(f"Document '{doc_id}' was not found.")

        if explicit_ids:
            return explicit_ids

        # For comparison queries with no explicit selection, compare across this user's uploaded documents
        if intent == "document_comparison" and self.document_manager is not None:
            listed = self.document_manager.list_documents(user_id=user_id, limit=MAX_COMPARISON_DOCS)
            return [doc.document_id for doc in listed.documents]

        return []

    def run(
        self,
        question: str,
        *,
        intent: TaskIntent = "question_answering",
        document_id: str | None = None,
        selected_document_ids: list[str] | None = None,
        top_k: int = 5,
        similarity_threshold: float | None = None,
        user_id: str | None = None,
    ) -> ResearchResult:
        """Retrieve relevant document chunks scoped strictly to user_id."""
        cleaned_question = self.retrieval_service.validate_question(question)
        target_doc_ids = self._resolve_target_documents(
            document_id=document_id,
            selected_document_ids=selected_document_ids,
            intent=intent,
            user_id=user_id,
        )

        effective_top_k = top_k
        if intent == "document_summarization":
            effective_top_k = min(max(top_k, SUMMARIZATION_MIN_TOP_K), SUMMARIZATION_MAX_TOP_K)

        all_hits: list[VectorSearchHit] = []
        total_candidates = 0
        filtered_out = 0
        retrieval_time_ms = 0.0
        used_threshold = (
            self.retrieval_service.similarity_threshold
            if similarity_threshold is None
            else similarity_threshold
        )
        missing_comparison_docs: list[str] = []

        if len(target_doc_ids) >= 2:
            # Multi-document retrieval (especially for document comparison): ensure each doc is queried
            per_doc_k = max(2, math.ceil(effective_top_k / len(target_doc_ids)))
            seen_chunk_ids: set[str] = set()

            for doc_id in target_doc_ids:
                res = self.retrieval_service.retrieve(
                    question=cleaned_question,
                    document_id=doc_id,
                    top_k=per_doc_k,
                    similarity_threshold=similarity_threshold,
                    user_id=user_id,
                )
                # For broad document-level comparison/summarization queries (e.g. "Compare these two papers"),
                # fall back to representative top chunks from each target doc when meta-phrasing scores below QA threshold.
                if (
                    not res.chunks
                    and intent in ("document_comparison", "document_summarization")
                    and similarity_threshold is None
                ):
                    res = self.retrieval_service.retrieve(
                        question=cleaned_question,
                        document_id=doc_id,
                        top_k=per_doc_k,
                        similarity_threshold=-1.0,
                        user_id=user_id,
                    )

                total_candidates += res.total_candidates
                filtered_out += res.filtered_out_count
                retrieval_time_ms += res.retrieval_time_ms
                used_threshold = res.similarity_threshold

                if not res.chunks:
                    doc_label = doc_id
                    if self.document_manager is not None:
                        try:
                            doc_label = self.document_manager.get_document(
                                doc_id, user_id=user_id
                            ).filename
                        except DocumentNotFoundError:
                            pass
                    missing_comparison_docs.append(doc_label)

                for hit in res.chunks:
                    if hit.chunk_id not in seen_chunk_ids:
                        seen_chunk_ids.add(hit.chunk_id)
                        all_hits.append(hit)

            all_hits.sort(key=lambda item: item.distance)
            if intent != "document_comparison":
                all_hits = all_hits[:effective_top_k]
        else:
            single_doc_id = target_doc_ids[0] if len(target_doc_ids) == 1 else None
            res = self.retrieval_service.retrieve(
                question=cleaned_question,
                document_id=single_doc_id,
                top_k=effective_top_k,
                similarity_threshold=similarity_threshold,
                user_id=user_id,
            )
            if (
                not res.chunks
                and intent == "document_summarization"
                and similarity_threshold is None
            ):
                res = self.retrieval_service.retrieve(
                    question=cleaned_question,
                    document_id=single_doc_id,
                    top_k=effective_top_k,
                    similarity_threshold=-1.0,
                    user_id=user_id,
                )
            all_hits = list(res.chunks)
            total_candidates = res.total_candidates
            filtered_out = res.filtered_out_count
            retrieval_time_ms = res.retrieval_time_ms
            used_threshold = res.similarity_threshold

        # For summarization, preserve natural page reading order per document
        if intent == "document_summarization" and all_hits:
            all_hits.sort(key=lambda h: (h.document_name, h.page_number, h.chunk_index))

        evidence_items = [_hit_to_evidence(hit) for hit in all_hits]
        sources = build_verified_citations(all_hits)

        # Aggregate per-document coverage metadata
        by_doc: dict[str, list[EvidenceItem]] = defaultdict(list)
        for item in evidence_items:
            by_doc[item.document_name].append(item)

        source_metadata: list[dict[str, Any]] = []
        findings: list[str] = []
        for doc_name, items in by_doc.items():
            pages = sorted({item.page_number for item in items})
            best_sim = max(item.similarity_score for item in items)
            source_metadata.append(
                {
                    "document_id": items[0].document_id,
                    "document_name": doc_name,
                    "chunk_count": len(items),
                    "pages": pages,
                    "top_similarity": round(best_sim, 4),
                }
            )
            page_str = ", ".join(str(p) for p in pages)
            findings.append(
                f"Retrieved {len(items)} relevant chunk(s) from {doc_name} "
                f"(Page(s): {page_str}; top cosine similarity: {best_sim:.2f})."
            )

        if missing_comparison_docs:
            findings.append(
                "No relevant passages above the similarity threshold were found in: "
                + ", ".join(missing_comparison_docs)
                + "."
            )

        # Assess sufficiency and confidence strictly from actual retrieved similarity scores
        if not evidence_items:
            evidence_sufficient = False
            confidence = "insufficient"
            sufficiency_reason = (
                f"No chunks met the cosine similarity threshold ({used_threshold:.2f}) "
                f"out of {total_candidates} candidate(s)."
            )
            findings.append(sufficiency_reason)
            top_similarity = 0.0
            avg_similarity = 0.0
        else:
            evidence_sufficient = True
            top_similarity = max(item.similarity_score for item in evidence_items)
            avg_similarity = sum(item.similarity_score for item in evidence_items) / len(evidence_items)

            if intent == "document_comparison" and len(target_doc_ids) >= 2 and len(by_doc) < 2:
                confidence = "low"
                sufficiency_reason = (
                    f"Only {len(by_doc)} of {len(target_doc_ids)} compared documents yielded "
                    "relevant passages; cross-document comparison will be limited."
                )
            elif top_similarity >= 0.60:
                confidence = "high"
                sufficiency_reason = (
                    f"Found {len(evidence_items)} high-relevance chunk(s) across "
                    f"{len(by_doc)} document(s) (top similarity {top_similarity:.2f})."
                )
            elif top_similarity >= 0.40:
                confidence = "medium"
                sufficiency_reason = (
                    f"Found {len(evidence_items)} moderately relevant chunk(s) across "
                    f"{len(by_doc)} document(s) (top similarity {top_similarity:.2f})."
                )
            else:
                confidence = "low"
                sufficiency_reason = (
                    f"Found {len(evidence_items)} borderline chunk(s) above threshold "
                    f"{used_threshold:.2f} (top similarity {top_similarity:.2f})."
                )

        retrieval_relevance = {
            "metric_name": "cosine_similarity",
            "distance_metric": "cosine_distance",
            "similarity_threshold": used_threshold,
            "top_similarity": round(top_similarity, 4),
            "average_similarity": round(avg_similarity, 4),
            "total_candidates": total_candidates,
            "retrieved_count": len(evidence_items),
            "filtered_out_count": filtered_out,
            "retrieval_time_ms": round(retrieval_time_ms, 2),
        }

        logger.info(
            "ResearchAgent complete: intent=%s chunks=%d docs=%d confidence=%s",
            intent,
            len(evidence_items),
            len(by_doc),
            confidence,
        )

        return ResearchResult(
            query=cleaned_question,
            intent=intent,
            findings=findings,
            evidence=evidence_items,
            sources=sources,
            source_metadata=source_metadata,
            retrieval_relevance=retrieval_relevance,
            evidence_sufficient=evidence_sufficient,
            confidence=confidence,
            sufficiency_reason=sufficiency_reason,
        )
