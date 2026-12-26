"""ResearchIQ – Evaluation Dashboard (Phase 5)."""

import html
import os
import sys
from pathlib import Path
from typing import Any

import altair as alt
from dotenv import load_dotenv
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.components.api_client import ResearchIQApiClient  # noqa: E402
from frontend.components.auth_ui import (  # noqa: E402
    clear_auth_session,
    require_authenticated_client,
)
from frontend.components.config import get_frontend_config  # noqa: E402
from frontend.components.sidebar import render_sidebar  # noqa: E402
from frontend.components.styles import inject_custom_css  # noqa: E402

load_dotenv()


def _render_telemetry_panel(telemetry: dict[str, Any] | None) -> None:
    """Render live application observability metrics from GET /system/metrics."""
    if not telemetry:
        return
    api = telemetry.get("api") or {}
    docs = telemetry.get("documents") or {}
    ret = telemetry.get("retrieval") or {}
    gem = telemetry.get("gemini") or {}
    agents = telemetry.get("agents") or {}

    with st.container(border=True):
        st.markdown(
            f"""
            <div class="rq-card-header">
                <h2 class="rq-card-title">Live Application Telemetry</h2>
                <span class="rq-badge">Real-Time Counters</span>
            </div>
            <div class="rq-kpi-grid">
                <div class="rq-kpi-card">
                    <div class="rq-kpi-label">API Requests</div>
                    <div class="rq-kpi-value">{api.get('total_requests', 0)}</div>
                    <div class="rq-kpi-sub">{api.get('failed_requests', 0)} failed &middot; p95 {api.get('p95_response_time_ms', 0.0):.0f} ms</div>
                </div>
                <div class="rq-kpi-card">
                    <div class="rq-kpi-label">PDF Ingestion</div>
                    <div class="rq-kpi-value">{docs.get('processed_success', 0)}</div>
                    <div class="rq-kpi-sub">{docs.get('processing_failures', 0)} failed &middot; avg {docs.get('avg_processing_time_ms', 0.0):.0f} ms</div>
                </div>
                <div class="rq-kpi-card">
                    <div class="rq-kpi-label">Retrieval &amp; Cache</div>
                    <div class="rq-kpi-value">{ret.get('total_queries', 0)}</div>
                    <div class="rq-kpi-sub">{ret.get('errors', 0)} err &middot; {ret.get('query_cache_hits', 0)} cache hits &middot; {ret.get('avg_latency_ms', 0.0):.0f} ms</div>
                </div>
                <div class="rq-kpi-card">
                    <div class="rq-kpi-label">Gemini &amp; Agents</div>
                    <div class="rq-kpi-value">{gem.get('total_calls', 0)} / {agents.get('total_executions', 0)}</div>
                    <div class="rq-kpi-sub">LLM err: {gem.get('failures', 0)} &middot; Agent err: {agents.get('failures', 0)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%"


def _render_system_status_panel(system_status: dict[str, Any] | None) -> None:
    """Render live service health cards from GET /system/status."""
    with st.container(border=True):
        if not system_status:
            st.markdown(
                """
                <div class="rq-card-header">
                    <h2 class="rq-card-title">System Health Monitor</h2>
                    <span class="rq-badge">Unavailable</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.warning("Cannot reach `GET /system/status`. Ensure the FastAPI backend is running.")
            return

        overall = str(system_status.get("overall_status", "degraded")).capitalize()
        services = [
            ("FastAPI", system_status.get("fastapi", {}).get("status", "unknown")),
            ("ChromaDB", system_status.get("chromadb", {}).get("status", "unknown")),
            ("Embeddings", system_status.get("embedding", {}).get("status", "unknown")),
            ("Gemini API", system_status.get("gemini", {}).get("status", "unknown")),
            ("Doc Storage", system_status.get("document_storage", {}).get("status", "unknown")),
        ]

        pills = []
        for name, state in services:
            dot = "rq-dot-online" if state == "ready" else "rq-dot-offline"
            label = str(state).replace("_", " ").title()
            pills.append(
                f"""
                <div class="rq-sys-pill">
                    <div class="rq-sys-name">{html.escape(name)}</div>
                    <div class="rq-sys-state">
                        <span class="rq-dot {dot}" style="margin-right: 0.35rem;"></span>
                        {html.escape(label)}
                    </div>
                </div>
                """
            )

        st.markdown(
            f"""
            <div class="rq-card-header">
                <h2 class="rq-card-title">System Health Monitor</h2>
                <span class="rq-badge">Overall: {html.escape(overall)}</span>
            </div>
            <div class="rq-sys-grid">{''.join(pills)}</div>
            """,
            unsafe_allow_html=True,
        )


def _render_evaluation_report(report: dict[str, Any]) -> None:
    """Render KPI cards, charts, per-case table, and failed-case inspector from real run data."""
    metrics = report.get("metrics") or {}
    case_results = report.get("case_results") or []
    failed_cases = report.get("failed_cases") or []
    mode_label = str(report.get("mode", "")).replace("_", " ").title()

    st.markdown(
        f"""
        <div class="rq-kpi-grid">
            <div class="rq-kpi-card">
                <div class="rq-kpi-label">Total Questions</div>
                <div class="rq-kpi-value">{metrics.get('total_questions', 0)}</div>
                <div class="rq-kpi-sub">{metrics.get('passed_cases', 0)} passed &middot; {metrics.get('failed_cases', 0)} failed</div>
            </div>
            <div class="rq-kpi-card">
                <div class="rq-kpi-label">Precision@{report.get('top_k', 5)}</div>
                <div class="rq-kpi-value">{_fmt_pct(metrics.get('precision_at_k'))}</div>
                <div class="rq-kpi-sub">Retrieval precision</div>
            </div>
            <div class="rq-kpi-card">
                <div class="rq-kpi-label">Recall@{report.get('top_k', 5)}</div>
                <div class="rq-kpi-value">{_fmt_pct(metrics.get('recall_at_k'))}</div>
                <div class="rq-kpi-sub">Expected target coverage</div>
            </div>
            <div class="rq-kpi-card">
                <div class="rq-kpi-label">MRR</div>
                <div class="rq-kpi-value">{_fmt_pct(metrics.get('mrr'))}</div>
                <div class="rq-kpi-sub">Mean Reciprocal Rank</div>
            </div>
            <div class="rq-kpi-card">
                <div class="rq-kpi-label">Citation Accuracy</div>
                <div class="rq-kpi-value">{_fmt_pct(metrics.get('citation_accuracy'))}</div>
                <div class="rq-kpi-sub">Verified source match</div>
            </div>
            <div class="rq-kpi-card">
                <div class="rq-kpi-label">Groundedness</div>
                <div class="rq-kpi-value">{_fmt_pct(metrics.get('groundedness'))}</div>
                <div class="rq-kpi-sub">Relevance: {_fmt_pct(metrics.get('answer_relevance'))}</div>
            </div>
            <div class="rq-kpi-card">
                <div class="rq-kpi-label">Avg Response Time</div>
                <div class="rq-kpi-value">{metrics.get('avg_response_time_ms', 0.0):.0f} ms</div>
                <div class="rq-kpi-sub">Mode: {html.escape(mode_label)}</div>
            </div>
            <div class="rq-kpi-card">
                <div class="rq-kpi-label">Agent Success Rate</div>
                <div class="rq-kpi-value">{_fmt_pct(metrics.get('agent_success_rate'))}</div>
                <div class="rq-kpi-sub">Revisions: {metrics.get('total_revisions', 0)} &middot; Failed steps: {metrics.get('total_failed_agent_attempts', 0)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Chart 1: Aggregate Evaluation Scores (only plotting metrics that were actually evaluated)
    chart_col, table_col = st.columns([1.05, 1.25], gap="large")
    with chart_col:
        with st.container(border=True):
            st.markdown(
                """
                <div class="rq-card-header">
                    <h2 class="rq-card-title">Score Breakdown</h2>
                    <span class="rq-badge">0 – 100%</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            metric_rows = [
                ("Precision@K", metrics.get("precision_at_k")),
                ("Recall@K", metrics.get("recall_at_k")),
                ("MRR", metrics.get("mrr")),
                ("Citation Accuracy", metrics.get("citation_accuracy")),
                ("Answer Relevance", metrics.get("answer_relevance")),
                ("Groundedness", metrics.get("groundedness")),
                ("Unsupported Detection", metrics.get("unsupported_detection_rate")),
                ("Agent Success", metrics.get("agent_success_rate")),
            ]
            plotted = [
                {"Metric": name, "Score (%)": round(float(val) * 100.0, 1)}
                for name, val in metric_rows
                if val is not None
            ]
            if plotted:
                df_scores = pd.DataFrame(plotted)
                bar_chart = (
                    alt.Chart(df_scores)
                    .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#6366F1")
                    .encode(
                        x=alt.X("Score (%):Q", scale=alt.Scale(domain=[0, 100])),
                        y=alt.Y("Metric:N", sort=None, title=None),
                        tooltip=["Metric", "Score (%)"],
                    )
                    .properties(height=280)
                    .configure_view(strokeWidth=0, fill="transparent")
                    .configure(background="transparent")
                    .configure_axis(
                        labelColor="#D1D5DB",
                        titleColor="#9CA3AF",
                        gridColor="rgba(148,163,184,0.12)",
                    )
                )
                st.altair_chart(bar_chart, width="stretch")
            else:
                st.info("No numeric metrics available for this run.")

    with table_col:
        with st.container(border=True):
            st.markdown(
                """
                <div class="rq-card-header">
                    <h2 class="rq-card-title">Per-Case Results</h2>
                    <span class="rq-badge">Real Run Data</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if case_results:
                rows = []
                for item in case_results:
                    rm = item.get("retrieval_metrics") or {}
                    am = item.get("answer_metrics") or {}
                    rows.append(
                        {
                            "Case ID": item.get("case_id", ""),
                            "Category": item.get("category", ""),
                            "Passed": "Pass" if item.get("passed") else "Fail",
                            "P@K": rm.get("precision_at_k"),
                            "R@K": rm.get("recall_at_k"),
                            "RR": rm.get("reciprocal_rank"),
                            "Citation": am.get("citation_accuracy"),
                            "Grounded": am.get("groundedness"),
                            "Latency (ms)": item.get("latency_ms"),
                        }
                    )
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    # Failed Test Cases Inspector
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="rq-card-header">
                <h2 class="rq-card-title">Failed Test Cases Inspector</h2>
                <span class="rq-badge">{len(failed_cases)} failed</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if not failed_cases:
            st.success("All test cases in this evaluation run passed.")
        else:
            for fc in failed_cases:
                header = f"Failed: {fc.get('case_id')} ({fc.get('category')}) — {fc.get('question', '')[:80]}"
                with st.expander(header, expanded=True):
                    st.markdown(f"**Question:** {fc.get('question')}")
                    st.error(f"**Failure Reason:** {fc.get('failure_reason') or fc.get('error') or 'Unknown failure'}")
                    exp_docs = fc.get("expected_documents") or []
                    exp_pages = fc.get("expected_pages") or []
                    expected_str = (
                        "Insufficient evidence refusal (no matching documents)"
                        if fc.get("expect_insufficient_evidence")
                        else f"Documents: `{exp_docs}` | Pages: `{exp_pages or 'any'}`"
                    )
                    st.markdown(f"**Expected Result:** {expected_str}")
                    ret_sources = fc.get("retrieved_sources") or []
                    st.markdown(
                        "**Retrieved Sources:** "
                        + (", ".join(f"`{s}`" for s in ret_sources) if ret_sources else "_None_")
                    )
                    if fc.get("actual_answer"):
                        st.markdown(f"**Actual Answer:** {fc['actual_answer']}")

    # Metric Formula Reference
    definitions = report.get("metric_definitions") or {}
    if definitions:
        with st.expander("How Evaluation Metrics Are Calculated", expanded=False):
            for metric_key, desc in definitions.items():
                st.markdown(f"- **`{metric_key}`**: {desc}")


def main() -> None:
    """Render the ResearchIQ Evaluation Dashboard page."""
    st.set_page_config(
        page_title="Evaluation Dashboard — ResearchIQ",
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

    docs_res = client.list_documents()
    if docs_res.status_code == 401:
        clear_auth_session()
        st.rerun()

    doc_count = len(docs_res.data.get("documents", [])) if (docs_res.ok and docs_res.data) else 0
    chunk_count = int(docs_res.data.get("total_chunks", 0)) if (docs_res.ok and docs_res.data) else 0

    rag_res = client.get_rag_status()
    rag_status = rag_res.data if rag_res.ok else None

    sys_res = client.get_system_status()
    system_status = sys_res.data if sys_res.ok else None

    metrics_res = client.get_system_metrics()
    telemetry = metrics_res.data if metrics_res.ok else None

    backend_online = render_sidebar(
        cfg.backend_url,
        document_count=doc_count,
        chunk_count=chunk_count,
        rag_status=rag_status,
        user=user,
        client=client,
    )

    st.markdown(
        """
        <div class="rq-hero">
            <div class="rq-eyebrow">Evaluation &amp; Monitoring</div>
            <h1 class="rq-title">Evaluation &amp; Monitoring Dashboard</h1>
            <p class="rq-subtitle">
                Monitor live application telemetry, run real retrieval and multi-agent evaluations
                against your own indexed PDFs, and inspect failed cases.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_system_status_panel(system_status)
    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    _render_telemetry_panel(telemetry)
    st.markdown("<div style='height: 0.85rem;'></div>", unsafe_allow_html=True)

    # Run Evaluation Controls
    with st.container(border=True):
        st.markdown(
            """
            <div class="rq-card-header">
                <h2 class="rq-card-title">Run Evaluation Suite</h2>
                <span class="rq-badge">Live Pipeline Metrics</span>
            </div>
            <p class="rq-card-desc">
                Generates ground-truth test cases directly from your uploaded PDFs plus an
                unsupported-question refusal test, and computes real metrics without synthetic scores.
            </p>
            """,
            unsafe_allow_html=True,
        )

        gemini_ready = bool((system_status or {}).get("gemini", {}).get("configured"))
        default_mode_idx = 0 if gemini_ready else 2  # Suggest retrieval_only when no API key set

        mode_col, topk_col, btn_col = st.columns([2.2, 1.0, 1.4], vertical_alignment="bottom")
        with mode_col:
            eval_mode = st.selectbox(
                "Evaluation mode",
                options=["multi_agent", "standard_rag", "retrieval_only"],
                index=default_mode_idx,
                format_func=lambda m: {
                    "multi_agent": "Multi-Agent Pipeline (Research → Analysis → Verification)",
                    "standard_rag": "Standard RAG Pipeline",
                    "retrieval_only": "Retrieval Only (ChromaDB + MiniLM — no LLM required)",
                }[m],
                key="eval_mode_select",
            )
        with topk_col:
            eval_top_k = st.selectbox("Top-K", options=[3, 5, 8, 10], index=1, key="eval_top_k")
        with btn_col:
            run_clicked = st.button(
                "Run Evaluation",
                type="primary",
                use_container_width=True,
                disabled=not backend_online,
            )

        if doc_count == 0 and backend_online:
            st.info(
                "Upload at least one PDF on the main Research Workspace page before running evaluation."
            )

        if run_clicked and backend_online:
            with st.spinner(f"Executing live '{eval_mode}' evaluation across uploaded PDFs..."):
                run_res = client.run_evaluation(mode=eval_mode, top_k=int(eval_top_k))
            if run_res.ok and run_res.data:
                st.session_state["selected_eval_run_id"] = run_res.data["run_id"]
                st.success(f"Evaluation completed (`{run_res.data['run_id']}`).")
                st.rerun()
            else:
                st.error(run_res.error or "Evaluation failed.")

    st.markdown("<div style='height: 0.85rem;'></div>", unsafe_allow_html=True)

    # Load Persisted Evaluation Runs
    if not backend_online:
        st.warning("Start the FastAPI backend to view or execute evaluation runs.")
        return

    runs_res = client.list_evaluation_results()
    runs = runs_res.data.get("runs", []) if (runs_res.ok and runs_res.data) else []

    if not runs:
        with st.container(border=True):
            st.markdown(
                """
                <div class="rq-empty-state">
                    <div class="rq-empty-title">No evaluation runs recorded yet</div>
                    <p class="rq-empty-copy">
                        Upload research PDFs in the main workspace and click <strong>Run Evaluation</strong>
                        above to compute real Precision@K, Recall@K, MRR, citation accuracy,
                        groundedness, and agent reliability metrics.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        return

    run_options = {
        f"{r['run_id']}  |  {r['mode']}  |  {r['metrics']['passed_cases']}/{r['metrics']['total_questions']} passed": r["run_id"]
        for r in runs
    }
    labels = list(run_options.keys())
    default_idx = 0
    saved_id = st.session_state.get("selected_eval_run_id")
    if saved_id:
        for i, label in enumerate(labels):
            if run_options[label] == saved_id:
                default_idx = i
                break

    selected_label = st.selectbox("Select Evaluation Run", options=labels, index=default_idx)
    selected_run_id = run_options[selected_label]

    detail_res = client.get_evaluation_result(selected_run_id)
    if not detail_res.ok or not detail_res.data:
        st.error(detail_res.error or "Could not load evaluation run details.")
        return

    _render_evaluation_report(detail_res.data)


if __name__ == "__main__":
    main()
