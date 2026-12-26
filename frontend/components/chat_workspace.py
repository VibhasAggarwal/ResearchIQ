"""Interactive Research Assistant workspace supporting Standard RAG and Multi-Agent Research modes."""

import html
from typing import Any

import streamlit as st

from frontend.components.api_client import ResearchIQApiClient

MODE_MULTI_AGENT = "Multi-Agent Research"
MODE_STANDARD_RAG = "Standard RAG"


def build_suggested_questions(
    documents: list[dict[str, Any]],
    selected_documents: list[dict[str, Any]],
) -> list[str]:
    """Generate dynamic suggested prompts grounded solely in actually uploaded documents."""
    if not documents:
        return []

    if len(selected_documents) == 1:
        name = selected_documents[0]["filename"]
        return [
            f"What are the main findings presented in {name}?",
            f"Summarize the methodology and key takeaways in {name}.",
            f"Extract the key metrics or experimental results reported in {name}.",
        ]

    if len(selected_documents) >= 2:
        names = [d["filename"] for d in selected_documents[:2]]
        return [
            f"Compare the methods and findings between {names[0]} and {names[1]}.",
            f"What contradictions or differences exist across the selected documents?",
            f"Summarize the main conclusions across the selected documents.",
        ]

    first_name = documents[0]["filename"]
    suggestions = [
        f"What are the key takeaways from {first_name}?",
        f"Summarize the core methodology described in {first_name}.",
    ]
    if len(documents) >= 2:
        suggestions.append(
            "Compare the main conclusions and evidence across the uploaded documents."
        )
    else:
        suggestions.append(f"Extract the main findings reported in {first_name}.")

    return suggestions


def _render_source_citations(sources: list[dict[str, Any]], message_key: str) -> None:
    """Render verified source citation cards and expandable source excerpts below an AI answer."""
    if not sources:
        return

    pills_html = "".join(
        f"""
        <div class="rq-citation-card">
            <span class="rq-citation-label">{html.escape(src['citation_label'])}</span>
            <span class="rq-citation-score">sim {src['similarity_score']:.2f}</span>
        </div>
        """
        for src in sources
    )

    st.markdown(
        f"""
        <div class="rq-sources-block">
            <div class="rq-sources-title">Verified Sources</div>
            <div class="rq-citations-grid">{pills_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    noun = "excerpt" if len(sources) == 1 else "excerpts"
    with st.expander(f"Inspect source {noun} ({len(sources)})", expanded=False):
        for idx, src in enumerate(sources, start=1):
            label = html.escape(src["citation_label"])
            excerpt = html.escape(src.get("excerpt", ""))
            chunk_id = html.escape(src.get("chunk_id", ""))
            st.markdown(
                f"""
                <div class="rq-excerpt-card" data-key="{html.escape(message_key)}_{idx}">
                    <div class="rq-chunk-header">
                        <span class="rq-chunk-pill">Source {idx}</span>
                        <span class="rq-chunk-pill rq-chunk-pill-page">{label}</span>
                        <span class="rq-chunk-meta">
                            cosine similarity: {src['similarity_score']:.3f}
                            &middot; distance: {src['distance']:.3f}
                            &middot; <code>{chunk_id}</code>
                        </span>
                    </div>
                    <div class="rq-chunk-body">{excerpt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _status_badge_meta(overall_status: str, revision_count: int) -> tuple[str, str]:
    """Map real orchestrator status to a UI badge label and CSS class."""
    if overall_status == "verified":
        return "Verified", "rq-ver-verified"
    if overall_status == "verified_after_revision":
        noun = "revision" if revision_count == 1 else "revisions"
        return f"Verified ({revision_count} {noun})", "rq-ver-verified"
    if overall_status == "partially_verified":
        return "Partially Verified", "rq-ver-warn"
    if overall_status == "insufficient_evidence":
        return "Insufficient Evidence", "rq-ver-warn"
    return "Failed", "rq-ver-fail"


def _trace_status_meta(step_status: str) -> tuple[str, str]:
    """Map actual AgentExecutionTrace status to display label and badge class."""
    mapping = {
        "completed": ("Completed", "rq-trace-ok"),
        "revision_requested": ("Revision Requested", "rq-trace-rev"),
        "skipped": ("Skipped", "rq-trace-skip"),
        "failed": ("Failed", "rq-trace-fail"),
    }
    return mapping.get(step_status, (step_status.capitalize(), "rq-trace-skip"))


def _render_multi_agent_panel(agent_details: dict[str, Any], message_key: str) -> None:
    """Render verification status bar, analysis highlights, and expandable agent activity panel."""
    overall_status = str(agent_details.get("overall_status", ""))
    intent = str(agent_details.get("intent", "question_answering")).replace("_", " ").title()
    revision_count = int(agent_details.get("revision_count", 0))
    warning = agent_details.get("warning")

    badge_label, badge_cls = _status_badge_meta(overall_status, revision_count)
    research = agent_details.get("research") or {}
    analysis = agent_details.get("analysis") or {}
    verification = agent_details.get("verification") or {}
    traces = agent_details.get("execution_trace") or []

    confidence = str(research.get("confidence", "insufficient")).capitalize()
    rev_chip = (
        f'<span class="rq-agent-chip">Revisions: {revision_count}</span>'
        if revision_count > 0
        else ""
    )

    st.markdown(
        f"""
        <div class="rq-agent-banner" data-msg="{html.escape(message_key)}">
            <span class="rq-ver-badge {badge_cls}">{html.escape(badge_label)}</span>
            <span class="rq-agent-chip">Intent: {html.escape(intent)}</span>
            <span class="rq-agent-chip">Evidence Confidence: {html.escape(confidence)}</span>
            {rev_chip}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if warning:
        st.warning(warning)

    # Render concise structured analysis highlights when present
    key_findings = analysis.get("key_findings") or []
    contradictions = analysis.get("contradictions") or []
    uncertainties = analysis.get("uncertainties") or []

    if key_findings or contradictions or uncertainties:
        blocks: list[str] = []
        if key_findings:
            items = "".join(f"<li>{html.escape(f)}</li>" for f in key_findings)
            blocks.append(f"<div class='rq-sub-title'>Key Findings</div><ul class='rq-sub-list'>{items}</ul>")
        if contradictions:
            items = "".join(f"<li>{html.escape(c)}</li>" for c in contradictions)
            blocks.append(f"<div class='rq-sub-title rq-sub-warn'>Identified Contradictions</div><ul class='rq-sub-list'>{items}</ul>")
        if uncertainties:
            items = "".join(f"<li>{html.escape(u)}</li>" for u in uncertainties)
            blocks.append(f"<div class='rq-sub-title'>Uncertainties &amp; Limitations</div><ul class='rq-sub-list'>{items}</ul>")
        st.markdown(
            f"<div class='rq-analysis-highlights'>{''.join(blocks)}</div>",
            unsafe_allow_html=True,
        )

    # Expandable Agent Execution & Findings Panel distinguishing Retrieval, Analysis, and Verification
    step_count = len(traces)
    with st.expander(f"Agent Execution & Research Breakdown ({step_count} steps)", expanded=False):
        tab_trace, tab_research, tab_verify = st.tabs(
            ["Agent Activity", "1. Retrieved Evidence", "3. Verification Audit"]
        )

        with tab_trace:
            if not traces:
                st.caption("No agent execution trace recorded.")
            else:
                for step in traces:
                    st_label, st_cls = _trace_status_meta(str(step.get("status", "")))
                    agent_name = html.escape(str(step.get("agent_name", "Agent")))
                    task = html.escape(str(step.get("task_performed", "")))
                    summary = html.escape(str(step.get("output_summary", "")))
                    dur = float(step.get("duration_ms", 0.0))
                    err = step.get("error")
                    err_html = (
                        f"<div class='rq-trace-error'>Error: {html.escape(str(err))}</div>"
                        if err
                        else ""
                    )
                    st.markdown(
                        f"""
                        <div class="rq-trace-row">
                            <div class="rq-trace-top">
                                <span class="rq-trace-agent">{step.get('step_index', '')}. {agent_name}</span>
                                <span class="rq-trace-pill {st_cls}">{html.escape(st_label)}</span>
                                <span class="rq-trace-dur">{dur:.1f} ms</span>
                            </div>
                            <div class="rq-trace-task">{task}</div>
                            <div class="rq-trace-summary">{summary}</div>
                            {err_html}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        with tab_research:
            findings = research.get("findings") or []
            suff_reason = research.get("sufficiency_reason") or ""
            if suff_reason:
                st.markdown(f"**Evidence Sufficiency:** {suff_reason}")
            if findings:
                for finding in findings:
                    st.markdown(f"- {finding}")
            else:
                st.caption("No research findings recorded.")

        with tab_verify:
            if not verification:
                st.caption("Verification Agent did not run for this response.")
            else:
                v_status = str(verification.get("verification_status", "")).replace("_", " ").title()
                st.markdown(f"**Status:** `{v_status}` &nbsp;|&nbsp; **Passed:** `{verification.get('passed')}`")
                if verification.get("explanation"):
                    st.markdown(f"**Audit Summary:** {verification['explanation']}")

                sup = verification.get("supported_claims") or []
                unsup = verification.get("unsupported_claims") or []
                bad_cites = verification.get("invalid_citations") or []
                corrections = verification.get("suggested_corrections") or []

                if sup:
                    st.markdown("**Supported Claims:**")
                    for claim in sup:
                        st.markdown(f"- {claim}")
                if unsup:
                    st.markdown("**Unsupported Claims Flagged:**")
                    for claim in unsup:
                        st.markdown(f"- {claim}")
                if bad_cites:
                    st.markdown("**Invalid Citations Caught:**")
                    for cite in bad_cites:
                        st.markdown(f"- `{cite}`")
                if corrections:
                    st.markdown("**Suggested Corrections:**")
                    for corr in corrections:
                        st.markdown(f"- {corr}")


def _submit_question(
    client: ResearchIQApiClient,
    session_id: str,
    question: str,
    mode: str,
    selected_doc_ids: list[str],
    top_k: int,
) -> None:
    """Send a question to either POST /agents/execute or POST /chat/ask."""
    cleaned = question.strip()
    if not cleaned:
        st.session_state["chat_error"] = "Please enter a question before sending."
        return

    single_doc_id = selected_doc_ids[0] if len(selected_doc_ids) == 1 else None

    if mode == MODE_MULTI_AGENT:
        spinner_text = "Running Multi-Agent Research (Research → Analysis → Verification)..."
        with st.spinner(spinner_text):
            result = client.execute_multi_agent(
                question=cleaned,
                session_id=session_id,
                document_id=single_doc_id,
                selected_document_ids=selected_doc_ids if len(selected_doc_ids) >= 2 else None,
                top_k=top_k,
            )
    else:
        spinner_text = "Searching documents in ChromaDB and generating grounded answer..."
        with st.spinner(spinner_text):
            result = client.ask_question(
                question=cleaned,
                session_id=session_id,
                document_id=single_doc_id,
                top_k=top_k,
            )

    if not result.ok:
        st.session_state["chat_error"] = (
            result.error or "Failed to generate an answer from the backend."
        )
    else:
        st.session_state.pop("chat_error", None)
        st.session_state["chat_input_counter"] = (
            st.session_state.get("chat_input_counter", 0) + 1
        )


def render_chat_workspace(
    client: ResearchIQApiClient,
    documents: list[dict[str, Any]],
    backend_online: bool,
    rag_status: dict[str, Any] | None,
    session_id: str,
) -> None:
    """Render the Research Assistant supporting both Multi-Agent Research and Standard RAG."""
    gemini_ready = bool((rag_status or {}).get("gemini", {}).get("configured"))
    indexed_chunks = int((rag_status or {}).get("chromadb", {}).get("total_indexed_chunks", 0))

    if not backend_online:
        badge_label = "Backend Offline"
    elif not gemini_ready:
        badge_label = "API Key Needed"
    elif indexed_chunks == 0:
        badge_label = "Awaiting PDFs"
    else:
        badge_label = f"Ready · {indexed_chunks} chunks"

    with st.container(border=True):
        st.markdown(
            f"""
            <div class="rq-card-header">
                <h2 class="rq-card-title">Research Assistant</h2>
                <span class="rq-badge">{html.escape(badge_label)}</span>
            </div>
            <p class="rq-card-desc">
                Choose <strong>Multi-Agent Research</strong> (Research → Analysis → Verification with
                claim auditing) or <strong>Standard RAG</strong> for fast grounded Q&amp;A.
            </p>
            """,
            unsafe_allow_html=True,
        )

        # Row 1: Mode selector + Top-K + Clear Chat
        mode_col, topk_col, clear_col = st.columns([2.4, 1.0, 1.0], vertical_alignment="bottom")
        with mode_col:
            selected_mode = st.radio(
                "Execution mode",
                options=[MODE_MULTI_AGENT, MODE_STANDARD_RAG],
                horizontal=True,
                key="assistant_mode",
            )
        with topk_col:
            top_k = st.selectbox(
                "Top-K chunks",
                options=[3, 5, 8, 10],
                index=1,
                key="rag_top_k",
            )
        with clear_col:
            if st.button(
                "Clear Chat",
                key="clear_chat_btn",
                use_container_width=True,
                disabled=not backend_online,
            ):
                clear_res = client.clear_chat_history(session_id)
                if clear_res.ok:
                    st.session_state.pop("chat_error", None)
                    st.session_state.setdefault("notifications", []).append(
                        ("info", "Cleared conversation history for this session.")
                    )
                    st.rerun()
                else:
                    st.session_state["chat_error"] = (
                        clear_res.error or "Failed to clear chat history."
                    )

        # Row 2: Document selection filter (supports multi-document selection in Multi-Agent mode)
        doc_lookup = {doc["filename"]: doc for doc in documents}
        selected_docs: list[dict[str, Any]] = []
        if selected_mode == MODE_MULTI_AGENT:
            selected_names = st.multiselect(
                "Document scope (leave empty to search all uploaded PDFs, or pick 2+ to compare)",
                options=list(doc_lookup.keys()),
                key="multi_agent_doc_scope",
                disabled=not documents,
                placeholder="All Uploaded Documents",
            )
            selected_docs = [doc_lookup[name] for name in selected_names if name in doc_lookup]
        else:
            scope_options = ["All Uploaded Documents"] + list(doc_lookup.keys())
            selected_scope = st.selectbox(
                "Search scope",
                options=scope_options,
                key="rag_doc_scope",
                disabled=not documents,
            )
            if selected_scope in doc_lookup:
                selected_docs = [doc_lookup[selected_scope]]

        selected_doc_ids = [d["document_id"] for d in selected_docs]

        if backend_online and not gemini_ready:
            st.warning(
                "Gemini API key is not configured on the backend. Add `GEMINI_API_KEY` to `.env` "
                "and restart FastAPI to run Analysis and Verification agents (ChromaDB retrieval is ready)."
            )

        chat_error = st.session_state.pop("chat_error", None)
        if chat_error:
            st.error(chat_error)

        # Dynamic suggested questions based strictly on uploaded documents
        suggestions = build_suggested_questions(documents, selected_docs)
        if suggestions and backend_online:
            st.markdown(
                '<div class="rq-suggested-label">Suggested questions from your uploaded PDFs</div>',
                unsafe_allow_html=True,
            )
            sug_cols = st.columns(len(suggestions))
            for idx, suggestion in enumerate(suggestions):
                with sug_cols[idx]:
                    if st.button(
                        suggestion,
                        key=f"suggested_q_{idx}",
                        use_container_width=True,
                    ):
                        _submit_question(
                            client=client,
                            session_id=session_id,
                            question=suggestion,
                            mode=selected_mode,
                            selected_doc_ids=selected_doc_ids,
                            top_k=int(top_k),
                        )
                        st.rerun()

        # Load and render session conversation history from FastAPI backend
        history_messages: list[dict[str, Any]] = []
        if backend_online:
            history_res = client.get_chat_history(session_id)
            if history_res.ok and history_res.data:
                history_messages = history_res.data.get("messages") or []

        if history_messages:
            st.markdown('<div class="rq-chat-divider"></div>', unsafe_allow_html=True)
            for msg in history_messages:
                role = msg.get("role", "assistant")
                msg_id = msg.get("message_id", "msg")
                with st.chat_message(role):
                    if role == "assistant" and msg.get("mode") == "multi_agent" and msg.get("agent_details"):
                        _render_multi_agent_panel(msg["agent_details"], message_key=msg_id)

                    st.markdown(msg.get("content", ""))

                    if role == "assistant":
                        sources = msg.get("sources") or []
                        if sources:
                            _render_source_citations(sources, message_key=msg_id)
                        elif msg.get("insufficient_context"):
                            st.caption("No matching passages passed the relevance threshold.")
        elif documents:
            st.markdown(
                """
                <div class="rq-chat-empty">
                    Ask a question below or pick a suggested prompt above to query your indexed PDFs.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="rq-chat-empty">
                    Upload at least one PDF above to enable grounded Q&amp;A and multi-agent research.
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Chat input field + explicit Send button
        input_key = f"rag_question_input_{st.session_state.setdefault('chat_input_counter', 0)}"
        with st.form(key="rag_chat_form", clear_on_submit=False):
            input_col, send_col = st.columns([5.2, 1.0], vertical_alignment="bottom")
            with input_col:
                question_text = st.text_input(
                    "Ask a research question",
                    placeholder="Ask, summarize, extract, or compare across your uploaded research PDFs...",
                    key=input_key,
                    label_visibility="collapsed",
                    disabled=not backend_online,
                )
            with send_col:
                submitted = st.form_submit_button(
                    "Send",
                    type="primary",
                    use_container_width=True,
                    disabled=not backend_online,
                )

            if submitted:
                _submit_question(
                    client=client,
                    session_id=session_id,
                    question=question_text,
                    mode=selected_mode,
                    selected_doc_ids=selected_doc_ids,
                    top_k=int(top_k),
                )
                st.rerun()
