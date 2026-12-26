"""Interactive Document Library component for the ResearchIQ Streamlit dashboard."""

import html
from typing import Any

import streamlit as st

from frontend.components.api_client import ResearchIQApiClient


def format_file_size(num_bytes: int) -> str:
    """Format byte counts into clean human-readable labels."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _render_empty_library() -> None:
    """Render the polished Phase 1 empty-state card when no documents exist."""
    st.markdown(
        """
        <div class="rq-empty-state">
            <div class="rq-empty-icon" aria-hidden="true">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none"
                     xmlns="http://www.w3.org/2000/svg">
                    <path d="M14 2H6C4.89543 2 4 2.89543 4 4V20C4 21.1046 4.89543 22 6 22H18C19.1046 22 20 21.1046 20 20V8L14 2Z"
                          stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M14 2V8H20"
                          stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M9 13H15M9 17H13"
                          stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
                </svg>
            </div>
            <div class="rq-empty-title">No documents indexed yet</div>
            <p class="rq-empty-copy">
                Your document library is currently empty. Upload one or more research PDFs
                on the left to extract text, generate chunks, and compute embeddings.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_document_inspector(
    client: ResearchIQApiClient,
    doc: dict[str, Any],
) -> None:
    """Render expandable document metadata, extracted text preview, and chunk inspector."""
    doc_id = doc["document_id"]
    detail_res = client.get_document(doc_id)
    if not detail_res.ok or not detail_res.data:
        st.error(detail_res.error or "Could not load document details.")
        return

    detail = detail_res.data
    short_hash = detail.get("file_hash", "")[:12]
    empty_pages = detail.get("empty_pages") or []
    empty_pages_label = ", ".join(str(p) for p in empty_pages) if empty_pages else "None"

    st.markdown(
        f"""
        <div class="rq-meta-grid">
            <div class="rq-meta-item">
                <div class="rq-meta-label">Document ID</div>
                <div class="rq-meta-value"><code>{html.escape(doc_id[:16])}...</code></div>
            </div>
            <div class="rq-meta-item">
                <div class="rq-meta-label">SHA-256</div>
                <div class="rq-meta-value"><code>{html.escape(short_hash)}</code></div>
            </div>
            <div class="rq-meta-item">
                <div class="rq-meta-label">Embedding Model</div>
                <div class="rq-meta-value">{html.escape(detail.get("embedding_model", ""))} ({detail.get("embedding_dimension", 0)}d)</div>
            </div>
            <div class="rq-meta-item">
                <div class="rq-meta-label">Empty Pages</div>
                <div class="rq-meta-value">{html.escape(empty_pages_label)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_preview, tab_chunks = st.tabs(["Extracted Text Preview", "Chunks & Page Numbers"])

    with tab_preview:
        pages = detail.get("pages") or []
        if pages:
            page_options = ["Full Document Preview"] + [
                f"Page {p['page_number']} ({p['char_count']:,} chars)" for p in pages
            ]
            selected_view = st.selectbox(
                "View scope",
                options=page_options,
                key=f"preview_page_{doc_id}",
                label_visibility="collapsed",
            )
            if selected_view == "Full Document Preview":
                preview_text = detail.get("extracted_text_preview", "")
            else:
                selected_idx = page_options.index(selected_view) - 1
                page_obj = pages[selected_idx]
                preview_text = (
                    page_obj["text"]
                    if page_obj.get("has_text")
                    else f"[Page {page_obj['page_number']} has no extractable text.]"
                )
        else:
            preview_text = detail.get("extracted_text_preview", "")

        st.markdown(
            f'<div class="rq-text-preview">{html.escape(preview_text)}</div>',
            unsafe_allow_html=True,
        )

    with tab_chunks:
        chunks_res = client.get_document_chunks(doc_id)
        if not chunks_res.ok or not chunks_res.data:
            st.error(chunks_res.error or "Could not load document chunks.")
            return

        all_chunks = chunks_res.data.get("chunks") or []
        if not all_chunks:
            st.info("No chunks available for this document.")
            return

        available_pages = sorted({chunk["page_number"] for chunk in all_chunks})
        filter_options = ["All Pages"] + [f"Page {p}" for p in available_pages]
        selected_filter = st.selectbox(
            "Filter chunks by page",
            options=filter_options,
            key=f"chunk_page_filter_{doc_id}",
        )

        if selected_filter == "All Pages":
            filtered_chunks = all_chunks
        else:
            page_num = int(selected_filter.replace("Page ", ""))
            filtered_chunks = [c for c in all_chunks if c["page_number"] == page_num]

        st.caption(
            f"Showing {len(filtered_chunks)} of {len(all_chunks)} chunk(s) "
            f"(~{detail.get('chunk_size_config', 800)} tokens / "
            f"{detail.get('chunk_overlap_config', 150)} overlap)"
        )

        for chunk in filtered_chunks:
            safe_chunk_id = html.escape(chunk["chunk_id"])
            safe_text = html.escape(chunk["text"])
            st.markdown(
                f"""
                <div class="rq-chunk-card">
                    <div class="rq-chunk-header">
                        <span class="rq-chunk-pill">Chunk #{chunk['chunk_index'] + 1} / {chunk['total_chunks']}</span>
                        <span class="rq-chunk-pill rq-chunk-pill-page">Page {chunk['page_number']}</span>
                        <span class="rq-chunk-meta">{chunk['token_count']} tokens &middot; <code>{safe_chunk_id}</code></span>
                    </div>
                    <div class="rq-chunk-body">{safe_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_document_library_section(
    client: ResearchIQApiClient,
    documents: list[dict[str, Any]],
    total_chunks: int,
    backend_online: bool,
) -> None:
    """Render the Document Library card with document cards, details, chunk inspector, and delete."""
    doc_count = len(documents)
    doc_label = "1 document" if doc_count == 1 else f"{doc_count} documents"
    badge_text = f"{doc_label} · {total_chunks} chunks" if doc_count > 0 else "0 documents"

    with st.container(border=True):
        st.markdown(
            f"""
            <div class="rq-card-header">
                <h2 class="rq-card-title">Document Library</h2>
                <span class="rq-badge">{html.escape(badge_text)}</span>
            </div>
            <p class="rq-card-desc">
                Inspect extracted pages, review page-bounded chunks, and manage processed PDFs.
            </p>
            """,
            unsafe_allow_html=True,
        )

        if not backend_online:
            st.warning(
                "FastAPI backend is offline. Start the backend server to upload and inspect documents."
            )
            _render_empty_library()
            return

        if not documents:
            _render_empty_library()
            return

        for doc in documents:
            doc_id = doc["document_id"]
            safe_name = html.escape(doc["filename"])
            size_str = format_file_size(int(doc["file_size_bytes"]))
            page_count = int(doc["page_count"])
            chunk_count = int(doc["chunk_count"])
            page_word = "page" if page_count == 1 else "pages"
            chunk_word = "chunk" if chunk_count == 1 else "chunks"
            status_text = doc.get("status", "processed").capitalize()
            dim = int(doc.get("embedding_dimension", 384))

            header_col, action_col = st.columns([4.2, 1.0], vertical_alignment="center")
            with header_col:
                st.markdown(
                    f"""
                    <div class="rq-doc-card">
                        <div class="rq-doc-top">
                            <span class="rq-doc-name" title="{safe_name}">{safe_name}</span>
                            <span class="rq-status-badge rq-status-processed">{html.escape(status_text)}</span>
                        </div>
                        <div class="rq-doc-stats">
                            <span>{page_count} {page_word}</span>
                            <span>&middot;</span>
                            <span>{size_str}</span>
                            <span>&middot;</span>
                            <span>{chunk_count} {chunk_word}</span>
                            <span>&middot;</span>
                            <span>{dim}d embeddings</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with action_col:
                if st.button(
                    "Delete",
                    key=f"delete_doc_{doc_id}",
                    use_container_width=True,
                    help=f"Delete {doc['filename']} and its processed chunks and embeddings",
                ):
                    delete_res = client.delete_document(doc_id)
                    notifications = st.session_state.setdefault("notifications", [])
                    if delete_res.ok:
                        notifications.append(
                            ("success", f"Removed '{doc['filename']}' and its processed data.")
                        )
                    else:
                        notifications.append(
                            ("error", delete_res.error or f"Failed to delete '{doc['filename']}'.")
                        )
                    st.rerun()

            with st.expander(f"Inspect details, extracted text & chunks — {doc['filename']}", expanded=False):
                _render_document_inspector(client, doc)
