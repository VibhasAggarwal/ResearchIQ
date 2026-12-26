"""Sidebar branding, user session controls (logout), live backend status, and RAG diagnostics."""

import html
from typing import Any

import requests
import streamlit as st

from frontend.components.api_client import ResearchIQApiClient
from frontend.components.auth_ui import clear_auth_session


def check_backend_health(backend_url: str, timeout: float = 2.0) -> tuple[bool, str]:
    """Query the FastAPI /health endpoint and return live connectivity status."""
    if not backend_url or not backend_url.strip():
        return False, "Backend Unconfigured"
    health_endpoint = f"{backend_url.rstrip('/')}/health"
    try:
        response = requests.get(health_endpoint, timeout=timeout)
        if response.status_code == 200:
            payload = response.json()
            if payload.get("status") == "ok":
                return True, "Backend Online"
        return False, f"Backend Error ({response.status_code})"
    except requests.RequestException:
        return False, "Backend Offline"


def render_sidebar(
    backend_url: str,
    document_count: int = 0,
    chunk_count: int = 0,
    rag_status: dict[str, Any] | None = None,
    user: dict[str, Any] | None = None,
    client: ResearchIQApiClient | None = None,
) -> bool:
    """Render the ResearchIQ branded sidebar with account controls and live health."""
    with st.sidebar:
        st.markdown(
            """
            <div class="rq-brand">
                <div class="rq-logo-mark" aria-hidden="true">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none"
                         xmlns="http://www.w3.org/2000/svg">
                        <path d="M12 3L4 7.5V16.5L12 21L20 16.5V7.5L12 3Z"
                              stroke="white" stroke-width="2" stroke-linejoin="round"/>
                        <path d="M12 12L20 7.5M12 12V21M12 12L4 7.5"
                              stroke="white" stroke-width="1.75" stroke-linejoin="round"/>
                    </svg>
                </div>
                <div>
                    <div class="rq-brand-name">ResearchIQ</div>
                    <div class="rq-brand-tag">AI Research Assistant</div>
                </div>
            </div>
            <div class="rq-sidebar-divider"></div>
            """,
            unsafe_allow_html=True,
        )

        if user:
            safe_user = html.escape(str(user.get("username", "User")))
            safe_email = html.escape(str(user.get("email", "")))
            st.markdown(
                f"""
                <div class="rq-sidebar-label">Account</div>
                <div class="rq-sidebar-card">
                    <div style="font-size: 0.88rem; font-weight: 600; color: #F3F4F6;">{safe_user}</div>
                    <div class="rq-sidebar-meta" style="margin-top: 0.15rem;">{safe_email}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Log Out", key="sidebar_logout_btn", use_container_width=True):
                if client is not None:
                    client.logout()
                clear_auth_session()
                st.rerun()
            st.markdown('<div class="rq-sidebar-divider"></div>', unsafe_allow_html=True)

        is_healthy, status_label = check_backend_health(backend_url)
        dot_class = "rq-dot-online" if is_healthy else "rq-dot-offline"
        status_note = (
            "Connected to FastAPI backend."
            if is_healthy
            else f"Start FastAPI at <code>{html.escape(backend_url)}</code> to connect."
        )

        st.markdown(
            f"""
            <div class="rq-sidebar-label">System Status</div>
            <div class="rq-sidebar-card">
                <div class="rq-status-row">
                    <span class="rq-status-pill">
                        <span class="rq-dot {dot_class}"></span>
                        {html.escape(status_label)}
                    </span>
                </div>
                <div class="rq-sidebar-meta">{status_note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        chroma_chunks = int(
            (rag_status or {}).get("chromadb", {}).get("total_indexed_chunks", chunk_count)
        )
        gemini_info = (rag_status or {}).get("gemini", {})
        gemini_ready = bool(gemini_info.get("configured"))
        gemini_model = html.escape(str(gemini_info.get("model_name", "gemini-3.5-flash-lite")))
        gemini_dot = "rq-dot-online" if gemini_ready else "rq-dot-offline"
        gemini_label = "Gemini Ready" if gemini_ready else "Gemini Key Missing"

        st.markdown(
            f"""
            <div class="rq-sidebar-label">Multi-Agent &amp; RAG</div>
            <div class="rq-sidebar-card">
                <div style="font-size: 0.85rem; font-weight: 600; color: #F3F4F6; margin-bottom: 0.45rem;">
                    Production Hardened
                </div>
                <div class="rq-status-row" style="margin-bottom: 0.45rem;">
                    <span class="rq-status-pill" style="font-size: 0.76rem;">
                        <span class="rq-dot {gemini_dot}"></span>
                        {gemini_label}
                    </span>
                </div>
                <div class="rq-sidebar-meta" style="margin-top: 0;">
                    <strong>{document_count}</strong> document(s) &middot;
                    <strong>{chroma_chunks}</strong> ChromaDB chunk(s)<br/>
                    Agents: Research &rarr; Analysis &rarr; Verify<br/>
                    Embeddings: <code>all-MiniLM-L6-v2</code> (384d)<br/>
                    LLM: <code>{gemini_model}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        return is_healthy
