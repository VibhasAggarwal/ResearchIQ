"""Authenticated HTTP client for communicating with the ResearchIQ FastAPI backend."""

from dataclasses import dataclass
from typing import Any

import requests


@dataclass(frozen=True)
class ApiResult:
    """Normalized response returned by the FastAPI client."""

    ok: bool
    status_code: int
    data: dict[str, Any] | None = None
    error: str | None = None


class ResearchIQApiClient:
    """Requests-based client for all ResearchIQ FastAPI endpoints (with Bearer JWT auth)."""

    def __init__(
        self,
        base_url: str,
        timeout: float = 360.0,
        access_token: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.access_token = access_token

    def _headers(self) -> dict[str, str]:
        if self.access_token:
            return {"Authorization": f"Bearer {self.access_token}"}
        return {}

    def _handle_response(self, response: requests.Response) -> ApiResult:
        try:
            payload = response.json()
        except ValueError:
            payload = None

        if 200 <= response.status_code < 300:
            return ApiResult(ok=True, status_code=response.status_code, data=payload)

        error_msg = f"Backend returned HTTP {response.status_code}."
        if isinstance(payload, dict):
            if payload.get("detail"):
                error_msg = str(payload["detail"])
            elif payload.get("errors"):
                first = payload["errors"][0]
                if isinstance(first, dict) and first.get("message"):
                    error_msg = str(first["message"])

        return ApiResult(
            ok=False,
            status_code=response.status_code,
            data=payload if isinstance(payload, dict) else None,
            error=error_msg,
        )

    def _network_error(self, action: str, exc: requests.RequestException) -> ApiResult:
        if isinstance(exc, requests.Timeout):
            return ApiResult(
                ok=False,
                status_code=504,
                error=f"{action} timed out. The backend may be busy or waiting on an upstream API.",
            )
        if isinstance(exc, requests.ConnectionError):
            return ApiResult(
                ok=False,
                status_code=0,
                error=f"Network interruption: cannot connect to FastAPI backend at {self.base_url}.",
            )
        return ApiResult(ok=False, status_code=0, error=f"{action} failed: {exc}")

    # ------------------------------------------------------------------
    # Authentication Endpoints
    # ------------------------------------------------------------------

    def register(self, username: str, email: str, password: str) -> ApiResult:
        try:
            response = requests.post(
                f"{self.base_url}/auth/register",
                json={"username": username, "email": email, "password": password},
                timeout=15.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Registration", exc)

    def login(self, identifier: str, password: str) -> ApiResult:
        try:
            response = requests.post(
                f"{self.base_url}/auth/login",
                json={"identifier": identifier, "password": password},
                timeout=15.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Sign in", exc)

    def logout(self) -> ApiResult:
        try:
            response = requests.post(
                f"{self.base_url}/auth/logout",
                headers=self._headers(),
                timeout=10.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Log out", exc)

    def get_me(self) -> ApiResult:
        try:
            response = requests.get(
                f"{self.base_url}/auth/me",
                headers=self._headers(),
                timeout=10.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Verifying session", exc)

    # ------------------------------------------------------------------
    # Document & Background Job Endpoints
    # ------------------------------------------------------------------

    def list_documents(self, limit: int = 100, offset: int = 0) -> ApiResult:
        try:
            response = requests.get(
                f"{self.base_url}/documents",
                params={"limit": limit, "offset": offset},
                headers=self._headers(),
                timeout=10.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Loading documents", exc)

    def upload_document(self, filename: str, file_bytes: bytes) -> ApiResult:
        try:
            response = requests.post(
                f"{self.base_url}/documents/upload",
                files=[("files", (filename, file_bytes, "application/pdf"))],
                headers=self._headers(),
                timeout=self.timeout,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error(f"Uploading '{filename}'", exc)

    def upload_document_async(self, filename: str, file_bytes: bytes) -> ApiResult:
        try:
            response = requests.post(
                f"{self.base_url}/documents/upload-async",
                files=[("files", (filename, file_bytes, "application/pdf"))],
                headers=self._headers(),
                timeout=60.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error(f"Queuing '{filename}'", exc)

    def list_jobs(self, limit: int = 20, offset: int = 0) -> ApiResult:
        try:
            response = requests.get(
                f"{self.base_url}/documents/jobs",
                params={"limit": limit, "offset": offset},
                headers=self._headers(),
                timeout=10.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Loading processing jobs", exc)

    def get_job(self, job_id: str) -> ApiResult:
        try:
            response = requests.get(
                f"{self.base_url}/documents/jobs/{job_id}",
                headers=self._headers(),
                timeout=10.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Checking job status", exc)

    def retry_job(self, job_id: str) -> ApiResult:
        try:
            response = requests.post(
                f"{self.base_url}/documents/jobs/{job_id}/retry",
                headers=self._headers(),
                timeout=15.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Retrying job", exc)

    def get_document(self, document_id: str) -> ApiResult:
        try:
            response = requests.get(
                f"{self.base_url}/documents/{document_id}",
                headers=self._headers(),
                timeout=15.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Loading document details", exc)

    def get_document_chunks(
        self,
        document_id: str,
        page_number: int | None = None,
    ) -> ApiResult:
        params: dict[str, Any] = {}
        if page_number is not None:
            params["page_number"] = page_number

        try:
            response = requests.get(
                f"{self.base_url}/documents/{document_id}/chunks",
                params=params,
                headers=self._headers(),
                timeout=15.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Loading document chunks", exc)

    def delete_document(self, document_id: str) -> ApiResult:
        try:
            response = requests.delete(
                f"{self.base_url}/documents/{document_id}",
                headers=self._headers(),
                timeout=15.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Deleting document", exc)

    # ------------------------------------------------------------------
    # RAG, Chat & Multi-Agent Endpoints
    # ------------------------------------------------------------------

    def get_rag_status(self) -> ApiResult:
        try:
            response = requests.get(
                f"{self.base_url}/rag/status",
                headers=self._headers(),
                timeout=5.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Checking RAG status", exc)

    def ask_question(
        self,
        question: str,
        session_id: str,
        document_id: str | None = None,
        top_k: int = 5,
    ) -> ApiResult:
        body: dict[str, Any] = {
            "question": question,
            "session_id": session_id,
            "top_k": top_k,
        }
        if document_id:
            body["document_id"] = document_id

        try:
            response = requests.post(
                f"{self.base_url}/chat/ask",
                json=body,
                headers=self._headers(),
                timeout=90.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Standard RAG query", exc)

    def get_chat_history(self, session_id: str, limit: int = 100, offset: int = 0) -> ApiResult:
        try:
            response = requests.get(
                f"{self.base_url}/chat/history",
                params={"session_id": session_id, "limit": limit, "offset": offset},
                headers=self._headers(),
                timeout=10.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Loading chat history", exc)

    def clear_chat_history(self, session_id: str) -> ApiResult:
        try:
            response = requests.delete(
                f"{self.base_url}/chat/history",
                params={"session_id": session_id},
                headers=self._headers(),
                timeout=10.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Clearing chat history", exc)

    def execute_multi_agent(
        self,
        question: str,
        session_id: str,
        document_id: str | None = None,
        selected_document_ids: list[str] | None = None,
        top_k: int = 5,
    ) -> ApiResult:
        body: dict[str, Any] = {
            "question": question,
            "session_id": session_id,
            "top_k": top_k,
        }
        if document_id:
            body["document_id"] = document_id
        if selected_document_ids:
            body["selected_document_ids"] = selected_document_ids

        try:
            response = requests.post(
                f"{self.base_url}/agents/execute",
                json=body,
                headers=self._headers(),
                timeout=180.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Multi-agent research query", exc)

    # ------------------------------------------------------------------
    # Research Reports Endpoints
    # ------------------------------------------------------------------

    def generate_report(
        self,
        topic: str,
        title: str | None = None,
        selected_document_ids: list[str] | None = None,
        top_k: int = 8,
    ) -> ApiResult:
        body: dict[str, Any] = {"topic": topic, "top_k": top_k}
        if title:
            body["title"] = title
        if selected_document_ids:
            body["selected_document_ids"] = selected_document_ids
        try:
            response = requests.post(
                f"{self.base_url}/reports/generate",
                json=body,
                headers=self._headers(),
                timeout=180.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Generating research report", exc)

    def list_reports(self, limit: int = 50, offset: int = 0) -> ApiResult:
        try:
            response = requests.get(
                f"{self.base_url}/reports",
                params={"limit": limit, "offset": offset},
                headers=self._headers(),
                timeout=10.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Loading research reports", exc)

    def get_report(self, report_id: str) -> ApiResult:
        try:
            response = requests.get(
                f"{self.base_url}/reports/{report_id}",
                headers=self._headers(),
                timeout=15.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Loading report", exc)

    def delete_report(self, report_id: str) -> ApiResult:
        try:
            response = requests.delete(
                f"{self.base_url}/reports/{report_id}",
                headers=self._headers(),
                timeout=15.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Deleting report", exc)

    # ------------------------------------------------------------------
    # Evaluation & System Monitoring Endpoints
    # ------------------------------------------------------------------

    def get_system_status(self) -> ApiResult:
        try:
            response = requests.get(f"{self.base_url}/system/status", timeout=8.0)
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Checking system status", exc)

    def get_system_metrics(self) -> ApiResult:
        try:
            response = requests.get(
                f"{self.base_url}/system/metrics",
                headers=self._headers(),
                timeout=8.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Loading telemetry metrics", exc)

    def run_evaluation(
        self,
        mode: str = "multi_agent",
        top_k: int = 5,
        similarity_threshold: float | None = None,
        cases: list[dict[str, Any]] | None = None,
    ) -> ApiResult:
        body: dict[str, Any] = {"mode": mode, "top_k": top_k}
        if similarity_threshold is not None:
            body["similarity_threshold"] = similarity_threshold
        if cases is not None:
            body["cases"] = cases

        try:
            response = requests.post(
                f"{self.base_url}/evaluation/run",
                json=body,
                headers=self._headers(),
                timeout=300.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Running evaluation suite", exc)

    def list_evaluation_results(self) -> ApiResult:
        try:
            response = requests.get(
                f"{self.base_url}/evaluation/results",
                headers=self._headers(),
                timeout=10.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error("Loading evaluation runs", exc)

    def get_evaluation_result(self, run_id: str) -> ApiResult:
        try:
            response = requests.get(
                f"{self.base_url}/evaluation/results/{run_id}",
                headers=self._headers(),
                timeout=15.0,
            )
            return self._handle_response(response)
        except requests.RequestException as exc:
            return self._network_error(f"Loading evaluation run '{run_id}'", exc)
