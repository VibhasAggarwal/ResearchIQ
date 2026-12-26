"""Environment- and Streamlit-Secrets-aware configuration for the ResearchIQ frontend."""

from dataclasses import dataclass
import os
from urllib.parse import urlparse

import streamlit as st

LOCAL_DEV_BACKEND_URL = "http://127.0.0.1:8000"


def _read_secret(key: str) -> str | None:
    """Safely read a key from st.secrets when running on Streamlit Community Cloud."""
    try:
        if key in st.secrets:
            val = st.secrets[key]
            return str(val).strip() if val is not None else None
    except Exception:
        return None
    return None


def _get_setting(key: str) -> str | None:
    env_val = os.getenv(key)
    if env_val and env_val.strip():
        return env_val.strip()
    return _read_secret(key)


def _is_localhost_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "0.0.0.0"}


@dataclass(frozen=True)
class FrontendConfig:
    """Resolved runtime configuration for the Streamlit frontend."""

    app_env: str
    is_production: bool
    backend_url: str
    max_pdf_size_mb: float
    config_warning: str | None = None


def get_frontend_config() -> FrontendConfig:
    """Resolve backend URL from environment variables or Streamlit secrets.

    In development, falls back cleanly to `http://127.0.0.1:8000`.
    In production (`APP_ENV=production`), warns clearly if `BACKEND_URL` is missing
    or still points to localhost.
    """
    app_env = (_get_setting("APP_ENV") or "development").lower()
    is_production = app_env in {"prod", "production"}

    raw_url = _get_setting("BACKEND_URL")
    raw_max_mb = _get_setting("MAX_PDF_SIZE_MB")
    try:
        max_pdf_size_mb = max(1.0, float(raw_max_mb)) if raw_max_mb else 25.0
    except ValueError:
        max_pdf_size_mb = 25.0

    warning: str | None = None
    if raw_url:
        backend_url = raw_url.rstrip("/")
        if is_production and _is_localhost_url(backend_url):
            warning = (
                "Production mode is active (`APP_ENV=production`), but `BACKEND_URL` points to "
                "localhost. Configure `BACKEND_URL` to your deployed FastAPI URL."
            )
    elif is_production:
        backend_url = ""
        warning = (
            "`BACKEND_URL` is not configured. Set `BACKEND_URL` in your deployment environment "
            "variables or Streamlit Secrets to connect to the deployed FastAPI backend."
        )
    else:
        backend_url = LOCAL_DEV_BACKEND_URL

    return FrontendConfig(
        app_env=app_env,
        is_production=is_production,
        backend_url=backend_url,
        max_pdf_size_mb=max_pdf_size_mb,
        config_warning=warning,
    )
