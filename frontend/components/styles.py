"""Custom dark-themed AI SaaS styles for the ResearchIQ Streamlit dashboard."""

import streamlit as st

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg-canvas: #090B10;
    --bg-surface: #111520;
    --bg-surface-elevated: #161B29;
    --border-subtle: rgba(148, 163, 184, 0.14);
    --border-accent: rgba(99, 102, 241, 0.42);
    --text-primary: #F3F4F6;
    --text-secondary: #9CA3AF;
    --text-muted: #6B7280;
    --accent-indigo: #6366F1;
    --accent-cyan: #38BDF8;
    --status-green: #10B981;
    --status-amber: #F59E0B;
}

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    background-color: var(--bg-canvas);
    color: var(--text-primary);
}

/* Subtle top radial glow for SaaS depth */
.stApp {
    background-image:
        radial-gradient(ellipse 70% 40% at 50% -10%, rgba(99, 102, 241, 0.14), transparent 70%),
        radial-gradient(ellipse 40% 30% at 85% 0%, rgba(56, 189, 248, 0.08), transparent 70%);
}

/* Clean container sizing and spacing */
.block-container {
    max-width: 1120px;
    padding-top: 2.75rem;
    padding-bottom: 6.5rem;
    padding-left: 2.25rem;
    padding-right: 2.25rem;
}

/* Hide default Streamlit clutter while keeping sidebar toggle */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stDeployButton {display: none;}
header[data-testid="stHeader"] {
    background: transparent;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background-color: #0C0F17;
    border-right: 1px solid var(--border-subtle);
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.75rem;
    padding-left: 1.25rem;
    padding-right: 1.25rem;
}

.rq-brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.25rem 0 1.25rem 0;
}

.rq-logo-mark {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: linear-gradient(135deg, #6366F1 0%, #38BDF8 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 4px 16px rgba(99, 102, 241, 0.35);
    flex-shrink: 0;
}

.rq-brand-name {
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text-primary);
    line-height: 1.2;
}

.rq-brand-tag {
    font-size: 0.72rem;
    font-weight: 500;
    color: var(--text-secondary);
    letter-spacing: 0.01em;
}

.rq-sidebar-divider {
    height: 1px;
    background: var(--border-subtle);
    margin: 0.75rem 0 1.25rem 0;
}

.rq-sidebar-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    margin-bottom: 0.65rem;
}

.rq-sidebar-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.9rem 1rem;
    margin-bottom: 1rem;
}

.rq-status-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
}

.rq-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.8rem;
    font-weight: 500;
    color: var(--text-primary);
}

.rq-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
}

.rq-dot-online {
    background-color: var(--status-green);
    box-shadow: 0 0 8px rgba(16, 185, 129, 0.7);
}

.rq-dot-offline {
    background-color: var(--status-amber);
    box-shadow: 0 0 8px rgba(245, 158, 11, 0.5);
}

.rq-sidebar-meta {
    font-size: 0.76rem;
    color: var(--text-secondary);
    margin-top: 0.5rem;
    line-height: 1.45;
}

/* Hero Header */
.rq-hero {
    margin-bottom: 2.25rem;
}

.rq-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
    background: rgba(99, 102, 241, 0.12);
    border: 1px solid rgba(99, 102, 241, 0.28);
    color: #A5B4FC;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 0.95rem;
}

.rq-title {
    font-size: 2.35rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.18;
    color: #F9FAFB;
    margin: 0 0 0.65rem 0;
}

.rq-subtitle {
    font-size: 1rem;
    font-weight: 400;
    color: var(--text-secondary);
    line-height: 1.6;
    max-width: 660px;
    margin: 0;
}

/* Section cards via native Streamlit bordered containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(180deg, rgba(22, 27, 41, 0.78) 0%, rgba(17, 21, 32, 0.92) 100%) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 16px !important;
    padding: 0.65rem 0.75rem !important;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.24) !important;
}

.rq-card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.45rem;
}

.rq-card-title {
    font-size: 1.02rem;
    font-weight: 600;
    color: var(--text-primary);
    letter-spacing: -0.01em;
    margin: 0;
}

.rq-badge {
    font-size: 0.72rem;
    font-weight: 500;
    color: var(--text-secondary);
    background: rgba(148, 163, 184, 0.1);
    border: 1px solid var(--border-subtle);
    border-radius: 999px;
    padding: 0.18rem 0.65rem;
}

.rq-card-desc {
    font-size: 0.86rem;
    color: var(--text-secondary);
    line-height: 1.5;
    margin: 0 0 1.25rem 0;
}

/* Empty library state */
.rq-empty-state {
    border: 1px dashed rgba(148, 163, 184, 0.2);
    border-radius: 12px;
    background: rgba(9, 11, 16, 0.48);
    padding: 2.35rem 1.5rem;
    text-align: center;
}

.rq-empty-icon {
    width: 44px;
    height: 44px;
    margin: 0 auto 0.9rem auto;
    border-radius: 12px;
    background: rgba(99, 102, 241, 0.1);
    border: 1px solid rgba(99, 102, 241, 0.22);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #818CF8;
}

.rq-empty-title {
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--text-primary);
    margin: 0 0 0.35rem 0;
}

.rq-empty-copy {
    font-size: 0.83rem;
    color: var(--text-secondary);
    line-height: 1.5;
    max-width: 320px;
    margin: 0 auto;
}

/* File uploader polish */
div[data-testid="stFileUploaderDropzone"] {
    background-color: rgba(9, 11, 16, 0.55) !important;
    border: 1px dashed rgba(99, 102, 241, 0.38) !important;
    border-radius: 12px !important;
    padding: 1.35rem 1rem !important;
    transition: border-color 0.2s ease, background-color 0.2s ease;
}

div[data-testid="stFileUploaderDropzone"]:hover {
    border-color: rgba(99, 102, 241, 0.72) !important;
    background-color: rgba(99, 102, 241, 0.06) !important;
}

/* Chat section header */
.rq-chat-panel {
    margin-top: 2rem;
    background: rgba(17, 21, 32, 0.65);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 1.4rem 1.5rem;
}

/* Docked chat input polish */
div[data-testid="stChatInput"] {
    background-color: transparent !important;
}

div[data-testid="stChatInput"] > div {
    background-color: #111520 !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    border-radius: 14px !important;
}

div[data-testid="stChatInput"] > div:focus-within {
    border-color: rgba(99, 102, 241, 0.75) !important;
    box-shadow: 0 0 0 1px rgba(99, 102, 241, 0.35) !important;
}

/* Phase 2: Document Library cards, metadata grid, text preview & chunk inspector */
.rq-doc-card {
    background: rgba(9, 11, 16, 0.58);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.35rem;
}

.rq-doc-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    margin-bottom: 0.35rem;
}

.rq-doc-name {
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--text-primary);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.rq-status-badge {
    font-size: 0.7rem;
    font-weight: 600;
    padding: 0.16rem 0.58rem;
    border-radius: 999px;
    letter-spacing: 0.02em;
    flex-shrink: 0;
}

.rq-status-processed {
    color: #34D399;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.32);
}

.rq-doc-stats {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.78rem;
    color: var(--text-secondary);
}

.rq-meta-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.65rem;
    margin-bottom: 0.9rem;
}

.rq-meta-item {
    background: rgba(9, 11, 16, 0.55);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 0.6rem 0.75rem;
}

.rq-meta-label {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin-bottom: 0.2rem;
}

.rq-meta-value {
    font-size: 0.8rem;
    color: var(--text-primary);
    word-break: break-word;
}

.rq-text-preview {
    background: rgba(9, 11, 16, 0.72);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 0.95rem 1rem;
    max-height: 320px;
    overflow-y: auto;
    font-size: 0.82rem;
    line-height: 1.6;
    color: #D1D5DB;
    white-space: pre-wrap;
    word-break: break-word;
}

.rq-chunk-card {
    background: rgba(9, 11, 16, 0.68);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 0.8rem 0.95rem;
    margin-bottom: 0.65rem;
}

.rq-chunk-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    margin-bottom: 0.55rem;
}

.rq-chunk-pill {
    font-size: 0.72rem;
    font-weight: 600;
    color: #C7D2FE;
    background: rgba(99, 102, 241, 0.16);
    border: 1px solid rgba(99, 102, 241, 0.32);
    border-radius: 999px;
    padding: 0.12rem 0.55rem;
}

.rq-chunk-pill-page {
    color: #7DD3FC;
    background: rgba(56, 189, 248, 0.14);
    border-color: rgba(56, 189, 248, 0.3);
}

.rq-chunk-meta {
    font-size: 0.74rem;
    color: var(--text-muted);
}

.rq-chunk-body {
    font-size: 0.82rem;
    line-height: 1.55;
    color: #D1D5DB;
    white-space: pre-wrap;
    word-break: break-word;
    max-height: 200px;
    overflow-y: auto;
}

/* Phase 3: RAG Chat Workspace, Citations & Excerpts */
.rq-suggested-label {
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin: 0.65rem 0 0.45rem 0;
}

.rq-chat-divider {
    height: 1px;
    background: var(--border-subtle);
    margin: 0.9rem 0 1rem 0;
}

.rq-chat-empty {
    border: 1px dashed rgba(148, 163, 184, 0.2);
    border-radius: 12px;
    background: rgba(9, 11, 16, 0.45);
    padding: 1.25rem 1rem;
    text-align: center;
    font-size: 0.85rem;
    color: var(--text-secondary);
    margin: 0.85rem 0 1rem 0;
}

.rq-sources-block {
    margin-top: 0.75rem;
    padding-top: 0.65rem;
    border-top: 1px solid var(--border-subtle);
}

.rq-sources-title {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--text-muted);
    margin-bottom: 0.45rem;
}

.rq-citations-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-bottom: 0.55rem;
}

.rq-citation-card {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: rgba(99, 102, 241, 0.12);
    border: 1px solid rgba(99, 102, 241, 0.3);
    border-radius: 999px;
    padding: 0.24rem 0.7rem;
    font-size: 0.76rem;
}

.rq-citation-label {
    font-weight: 600;
    color: #E0E7FF;
}

.rq-citation-score {
    font-size: 0.7rem;
    color: #7DD3FC;
}

.rq-excerpt-card {
    background: rgba(9, 11, 16, 0.72);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 0.75rem 0.9rem;
    margin-bottom: 0.55rem;
}

/* Phase 4: Multi-Agent Verification Banner, Highlights & Trace Panel */
.rq-agent-banner {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    margin-bottom: 0.65rem;
}

.rq-ver-badge {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.18rem 0.62rem;
    border-radius: 999px;
    letter-spacing: 0.02em;
}

.rq-ver-verified {
    color: #34D399;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.35);
}

.rq-ver-warn {
    color: #FBBF24;
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.35);
}

.rq-ver-fail {
    color: #F87171;
    background: rgba(239, 68, 68, 0.14);
    border: 1px solid rgba(239, 68, 68, 0.35);
}

.rq-agent-chip {
    font-size: 0.72rem;
    color: var(--text-secondary);
    background: rgba(148, 163, 184, 0.1);
    border: 1px solid var(--border-subtle);
    border-radius: 999px;
    padding: 0.16rem 0.58rem;
}

.rq-analysis-highlights {
    background: rgba(9, 11, 16, 0.52);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 0.7rem 0.9rem;
    margin: 0.55rem 0 0.7rem 0;
}

.rq-sub-title {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #A5B4FC;
    margin: 0.35rem 0 0.25rem 0;
}

.rq-sub-warn {
    color: #FBBF24;
}

.rq-sub-list {
    margin: 0 0 0.45rem 1.15rem;
    padding: 0;
    font-size: 0.82rem;
    color: #D1D5DB;
    line-height: 1.5;
}

.rq-trace-row {
    background: rgba(9, 11, 16, 0.72);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 0.65rem 0.85rem;
    margin-bottom: 0.5rem;
}

.rq-trace-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.25rem;
}

.rq-trace-agent {
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--text-primary);
}

.rq-trace-pill {
    font-size: 0.68rem;
    font-weight: 600;
    padding: 0.1rem 0.5rem;
    border-radius: 999px;
}

.rq-trace-ok {
    color: #34D399;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.3);
}

.rq-trace-rev {
    color: #FBBF24;
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.3);
}

.rq-trace-skip {
    color: var(--text-secondary);
    background: rgba(148, 163, 184, 0.12);
    border: 1px solid var(--border-subtle);
}

.rq-trace-fail {
    color: #F87171;
    background: rgba(239, 68, 68, 0.14);
    border: 1px solid rgba(239, 68, 68, 0.3);
}

.rq-trace-dur {
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-left: auto;
}

.rq-trace-task {
    font-size: 0.76rem;
    color: #A5B4FC;
    margin-bottom: 0.15rem;
}

.rq-trace-summary {
    font-size: 0.8rem;
    color: var(--text-secondary);
    line-height: 1.45;
}

.rq-trace-error {
    font-size: 0.78rem;
    color: #FCA5A5;
    margin-top: 0.25rem;
}

/* Phase 5: Evaluation Dashboard KPI & System Status Cards */
.rq-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.75rem 0 1.25rem 0;
}

.rq-kpi-card {
    background: linear-gradient(180deg, rgba(22, 27, 41, 0.82) 0%, rgba(17, 21, 32, 0.95) 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 0.95rem 1.05rem;
}

.rq-kpi-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin-bottom: 0.35rem;
}

.rq-kpi-value {
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text-primary);
}

.rq-kpi-sub {
    font-size: 0.74rem;
    color: var(--text-secondary);
    margin-top: 0.2rem;
}

.rq-sys-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.65rem;
    margin-top: 0.6rem;
}

.rq-sys-pill {
    background: rgba(9, 11, 16, 0.62);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 0.65rem 0.75rem;
}

.rq-sys-name {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-muted);
    margin-bottom: 0.25rem;
}

.rq-sys-state {
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--text-primary);
}
</style>
"""


def inject_custom_css() -> None:
    """Inject the ResearchIQ dark SaaS stylesheet into the Streamlit page."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
