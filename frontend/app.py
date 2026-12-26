"""ResearchIQ – Authenticated Streamlit Research Workspace (Phase 8)."""

import html
import sys
from pathlib import Path
from typing import Any
import uuid

from dotenv import load_dotenv
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.components.api_client import ResearchIQApiClient  # noqa: E402
from frontend.components.auth_ui import (  # noqa: E402
    clear_auth_session,
    require_authenticated_client,
)
from frontend.components.chat_workspace import render_chat_workspace  # noqa: E402
from frontend.components.config import get_frontend_config  # noqa: E402
from frontend.components.document_library import (  # noqa: E402
    format_file_size,
    render_document_library_section,
)
from frontend.components.sidebar import render_sidebar  # noqa: E402
from frontend.components.styles import inject_custom_css  # noqa: E402

load_dotenv()


def render_hero(username: str) -> None:
    """Render the main workspace heading and subtitle."""
    safe_user = html.escape(username)
    st.markdown(
        f"""
        <div class="rq-hero">
            <div class="rq-eyebrow">Research Workspace &middot; {safe_user}</div>
            <h1 class="rq-title">Your AI Research Workspace</h1>
            <p class="rq-subtitle">
                Upload PDFs with non-blocking background processing, inspect page-accurate chunks,
                ask grounded multi-agent questions, and generate verified research reports.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_notifications() -> None:
    """Display and clear queued success, warning, and error notifications."""
    notifications = st.session_state.pop("notifications", [])
    for level, message in notifications:
        if level == "success":
            st.success(message)
        elif level == "warning":
            st.warning(message)
        elif level == "error":
            st.error(message)
        else:
            st.info(message)


def _render_processing_jobs(
    client: ResearchIQApiClient,
    jobs: list[dict[str, Any]],
) -> None:
    """Display real background PDF processing job statuses with Retry and Refresh controls."""
    if not jobs:
        return

    active_count = sum(1 for j in jobs if j.get("status") in ("pending", "processing"))
    header_col, refresh_col = st.columns([3.2, 1.0], vertical_alignment="center")
    with header_col:
        st.markdown(
            f"<div class='rq-suggested-label' style='margin-top:0.85rem;'>Processing Queue "
            f"({active_count} active · {len(jobs)} recent)</div>",
            unsafe_allow_html=True,
        )
    with refresh_col:
        if st.button("Refresh", key="refresh_jobs_btn", use_container_width=True):
            st.rerun()

    for job in jobs[:5]:
        status_str = str(job.get("status", "pending"))
        stage = str(job.get("stage", ""))
        pct = int(job.get("progress_percent", 0))
        safe_name = html.escape(str(job.get("filename", "")))
        job_id = str(job.get("job_id", ""))
        err = job.get("error")

        cls = {
            "completed": "rq-trace-ok",
            "processing": "rq-trace-rev",
            "pending": "rq-trace-skip",
            "failed": "rq-trace-fail",
        }.get(status_str, "rq-trace-skip")

        st.markdown(
            f"""
            <div class="rq-trace-row">
                <div class="rq-trace-top">
                    <span class="rq-trace-agent">{safe_name}</span>
                    <span class="rq-trace-pill {cls}">{html.escape(status_str.capitalize())}</span>
                    <span class="rq-trace-dur">{pct}% &middot; {html.escape(stage)}</span>
                </div>
                {f"<div class='rq-trace-error'>{html.escape(str(err))}</div>" if err else ""}
            </div>
            """,
            unsafe_allow_html=True,
        )
        if status_str in ("pending", "processing"):
            st.progress(max(0.0, min(1.0, pct / 100.0)))
        elif status_str == "failed":
            if st.button(f"Retry {job.get('filename', '')}", key=f"retry_job_{job_id}"):
                retry_res = client.retry_job(job_id)
                if retry_res.ok:
                    st.session_state.setdefault("notifications", []).append(
                        ("info", f"Re-queued '{job.get('filename')}' for background processing.")
                    )
                    st.rerun()
                else:
                    st.error(retry_res.error or "Could not retry job.")


def render_pdf_upload_section(
    client: ResearchIQApiClient,
    backend_online: bool,
    max_pdf_size_mb: float,
    jobs: list[dict[str, Any]],
) -> None:
    """Render the drag-and-drop PDF upload card supporting background processing."""
    uploader_key = f"pdf_uploader_{st.session_state.setdefault('uploader_counter', 0)}"

    with st.container(border=True):
        st.markdown(
            f"""
            <div class="rq-card-header">
                <h2 class="rq-card-title">Upload PDF Documents</h2>
                <span class="rq-badge">PDF &middot; max {max_pdf_size_mb:.0f} MB</span>
            </div>
            <p class="rq-card-desc">
                Drag and drop PDFs to extract text, chunk, embed, and index privately in ChromaDB.
            </p>
            """,
            unsafe_allow_html=True,
        )

        uploaded_files = st.file_uploader(
            label="Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            key=uploader_key,
            help="Uploaded PDFs are isolated to your account and deduplicated via SHA-256.",
        )

        use_background = st.checkbox(
            "Process in background (non-blocking)",
            value=True,
            key="upload_background_toggle",
        )

        if uploaded_files:
            total_bytes = sum(len(f.getvalue()) for f in uploaded_files)
            noun = "file" if len(uploaded_files) == 1 else "files"
            st.caption(
                f"Ready to process {len(uploaded_files)} PDF {noun} ({format_file_size(total_bytes)})."
            )

            btn_label = "Queue Background Processing" if use_background else "Process & Index Now"
            process_clicked = st.button(
                btn_label,
                type="primary",
                use_container_width=True,
                disabled=not backend_online,
            )

            if process_clicked and backend_online:
                notifications: list[tuple[str, str]] = []
                total_files = len(uploaded_files)
                progress_bar = st.progress(0.0, text="Uploading PDFs...")

                for idx, uploaded_file in enumerate(uploaded_files):
                    filename = uploaded_file.name
                    file_bytes = uploaded_file.getvalue()

                    if use_background:
                        res = client.upload_document_async(filename=filename, file_bytes=file_bytes)
                        if res.ok and res.data and res.data.get("jobs"):
                            job_info = res.data["jobs"][0]
                            notifications.append(
                                (
                                    "success",
                                    f"Queued '{filename}' for background processing (Job `{job_info['job_id']}`).",
                                )
                            )
                        else:
                            err_msg = res.error or f"Failed to queue '{filename}'."
                            level = "warning" if res.status_code == 409 else "error"
                            notifications.append((level, err_msg))
                    else:
                        res = client.upload_document(filename=filename, file_bytes=file_bytes)
                        if res.ok and res.data and res.data.get("documents"):
                            doc_info = res.data["documents"][0]
                            notifications.append(
                                (
                                    "success",
                                    f"Processed & indexed '{filename}' — {doc_info['page_count']} page(s), "
                                    f"{doc_info['chunk_count']} chunk(s).",
                                )
                            )
                        else:
                            err_msg = res.error or f"Failed to process '{filename}'."
                            level = "warning" if res.status_code == 409 else "error"
                            notifications.append((level, err_msg))

                    progress_bar.progress(
                        (idx + 1) / total_files,
                        text=f"Submitted {idx + 1} of {total_files} file(s)",
                    )

                st.session_state["notifications"] = notifications
                st.session_state["uploader_counter"] += 1
                st.rerun()

        _render_processing_jobs(client, jobs)


def render_reports_section(
    client: ResearchIQApiClient,
    documents: list[dict[str, Any]],
    backend_online: bool,
) -> None:
    """Render user-isolated grounded Research Report generator and saved reports viewer."""
    with st.container(border=True):
        st.markdown(
            """
            <div class="rq-card-header">
                <h2 class="rq-card-title">Grounded Research Reports</h2>
                <span class="rq-badge">Multi-Agent Synthesis</span>
            </div>
            <p class="rq-card-desc">
                Generate a structured, citation-verified research brief across your uploaded PDFs.
                Reports are private to your account.
            </p>
            """,
            unsafe_allow_html=True,
        )

        with st.form("generate_report_form"):
            topic_col, btn_col = st.columns([4.2, 1.3], vertical_alignment="bottom")
            with topic_col:
                report_topic = st.text_input(
                    "Report topic",
                    placeholder="e.g., Key findings, methodologies, and limitations across my uploaded papers",
                    label_visibility="collapsed",
                    disabled=not (backend_online and documents),
                )
            with btn_col:
                gen_clicked = st.form_submit_button(
                    "Generate Report",
                    type="primary",
                    use_container_width=True,
                    disabled=not (backend_online and documents),
                )

        if gen_clicked:
            if not report_topic.strip():
                st.warning("Enter a report topic before generating.")
            else:
                with st.spinner("Generating verified research report via multi-agent pipeline..."):
                    res = client.generate_report(topic=report_topic.strip())
                if res.ok and res.data:
                    st.session_state.setdefault("notifications", []).append(
                        ("success", f"Generated research report '{res.data['title']}'.")
                    )
                    st.rerun()
                else:
                    st.error(res.error or "Failed to generate report.")

        reports_res = client.list_reports() if backend_online else None
        reports = (
            reports_res.data.get("reports", [])
            if (reports_res and reports_res.ok and reports_res.data)
            else []
        )
        if not reports:
            st.caption("No research reports saved for your account yet.")
            return

        for item in reports:
            rid = item["report_id"]
            label = f"{item['title']}  —  {item['overall_status']} ({item['source_count']} sources)"
            with st.expander(label, expanded=False):
                detail_res = client.get_report(rid)
                if detail_res.ok and detail_res.data:
                    rep = detail_res.data
                    st.markdown(rep.get("executive_summary", ""))
                    if rep.get("key_findings"):
                        st.markdown("**Key Findings:**")
                        for kf in rep["key_findings"]:
                            st.markdown(f"- {kf}")
                    if rep.get("sources"):
                        st.markdown("**Sources:**")
                        for src in rep["sources"]:
                            st.markdown(f"- `{src['citation_label']}`")
                    if st.button("Delete Report", key=f"del_rep_{rid}"):
                        del_res = client.delete_report(rid)
                        if del_res.ok:
                            st.rerun()
                        else:
                            st.error(del_res.error or "Failed to delete report.")


def main() -> None:
    """Configure and render the authenticated ResearchIQ Streamlit application."""
    st.set_page_config(
        page_title="ResearchIQ — Your AI Research Workspace",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()
    cfg = get_frontend_config()

    if cfg.config_warning:
        render_sidebar(cfg.backend_url, document_count=0, chunk_count=0, rag_status=None)
        st.error(cfg.config_warning)
        return

    auth_bundle = require_authenticated_client(cfg.backend_url)
    if auth_bundle is None:
        render_sidebar(cfg.backend_url, document_count=0, chunk_count=0, rag_status=None)
        return

    client, user = auth_bundle
    session_id = st.session_state.setdefault("session_id", str(uuid.uuid4()))

    docs_result = client.list_documents()
    if docs_result.status_code == 401:
        clear_auth_session()
        st.rerun()

    if docs_result.ok and docs_result.data:
        documents = docs_result.data.get("documents", [])
        total_chunks = int(docs_result.data.get("total_chunks", 0))
    else:
        documents = []
        total_chunks = 0

    jobs_result = client.list_jobs(limit=10)
    jobs = jobs_result.data.get("jobs", []) if (jobs_result.ok and jobs_result.data) else []

    rag_status_result = client.get_rag_status()
    rag_status = rag_status_result.data if rag_status_result.ok else None

    backend_online = render_sidebar(
        cfg.backend_url,
        document_count=len(documents),
        chunk_count=total_chunks,
        rag_status=rag_status,
        user=user,
        client=client,
    )

    render_hero(str(user.get("username", "Researcher")))
    render_notifications()

    left_col, right_col = st.columns([0.95, 1.35], gap="large")
    with left_col:
        render_pdf_upload_section(
            client=client,
            backend_online=backend_online,
            max_pdf_size_mb=cfg.max_pdf_size_mb,
            jobs=jobs,
        )
    with right_col:
        render_document_library_section(
            client=client,
            documents=documents,
            total_chunks=total_chunks,
            backend_online=backend_online,
        )

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)
    render_chat_workspace(
        client=client,
        documents=documents,
        backend_online=backend_online,
        rag_status=rag_status,
        session_id=session_id,
    )

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)
    render_reports_section(
        client=client,
        documents=documents,
        backend_online=backend_online,
    )


if __name__ == "__main__":
    main()
