"""Centralized environment-aware configuration for ResearchIQ (development and production)."""

from dataclasses import dataclass
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_origins(raw: str | None, *, is_production: bool) -> list[str]:
    """Parse explicit comma-separated CORS origins; reject wildcard '*'."""
    if raw and raw.strip():
        origins = [
            origin.strip().rstrip("/")
            for origin in raw.split(",")
            if origin.strip() and origin.strip() != "*"
        ]
        if origins:
            return origins

    if is_production:
        return []
    return ["http://localhost:8501", "http://127.0.0.1:8501"]


@dataclass(frozen=True)
class AppSettings:
    """Validated runtime settings loaded exclusively from environment variables."""

    app_env: str
    is_production: bool
    host: str
    port: int
    cors_allowed_origins: list[str]
    enable_api_docs: bool
    max_pdf_size_mb: float
    max_files_per_upload: int
    max_request_body_mb: float
    rate_limit_per_minute: int
    chunk_size_tokens: int
    chunk_overlap_tokens: int
    embedding_model: str
    data_dir: Path
    processed_docs_dir: Path
    chroma_db_dir: Path
    evaluation_storage_dir: Path
    auth_db_path: Path
    jobs_dir: Path
    staging_dir: Path
    reports_dir: Path
    jwt_expiration_minutes: int
    rag_top_k: int
    rag_similarity_threshold: float
    agent_max_revisions: int
    log_level: str

    @classmethod
    def from_env(cls) -> "AppSettings":
        """Load settings cleanly from environment variables with safe defaults."""
        app_env = os.getenv("APP_ENV", "development").strip().lower() or "development"
        is_production = app_env in {"prod", "production"}

        data_dir = Path(os.getenv("DATA_DIR", str(DEFAULT_DATA_DIR)))
        processed_docs_dir = Path(
            os.getenv("PROCESSED_DOCS_DIR", str(data_dir / "processed"))
        )
        chroma_db_dir = Path(os.getenv("CHROMA_DB_DIR", str(data_dir / "chroma_db")))
        evaluation_storage_dir = Path(
            os.getenv("EVALUATION_STORAGE_DIR", str(data_dir / "evaluations"))
        )
        auth_db_path = Path(os.getenv("AUTH_DB_PATH", str(data_dir / "auth.sqlite3")))
        jobs_dir = Path(os.getenv("JOBS_DIR", str(data_dir / "jobs")))
        staging_dir = Path(os.getenv("STAGING_DIR", str(data_dir / "staging")))
        reports_dir = Path(os.getenv("REPORTS_DIR", str(data_dir / "reports")))
        jwt_expiration_minutes = max(1, int(os.getenv("JWT_EXPIRATION_MINUTES", "60")))

        # Render / Railway / Fly inject PORT; fall back to BACKEND_PORT or 8000
        port = int(os.getenv("PORT") or os.getenv("BACKEND_PORT", "8000"))
        default_host = "0.0.0.0" if is_production else "127.0.0.1"
        host = os.getenv("BACKEND_HOST", default_host).strip() or default_host

        max_pdf_size_mb = max(1.0, float(os.getenv("MAX_PDF_SIZE_MB", "25")))
        max_files_per_upload = max(1, int(os.getenv("MAX_FILES_PER_UPLOAD", "10")))
        max_request_body_mb = max(
            max_pdf_size_mb,
            float(os.getenv("MAX_REQUEST_BODY_MB", "60")),
        )
        rate_limit_per_minute = max(0, int(os.getenv("RATE_LIMIT_PER_MINUTE", "120")))

        return cls(
            app_env=app_env,
            is_production=is_production,
            host=host,
            port=port,
            cors_allowed_origins=_parse_origins(
                os.getenv("CORS_ALLOWED_ORIGINS"),
                is_production=is_production,
            ),
            enable_api_docs=_parse_bool(
                os.getenv("ENABLE_API_DOCS"),
                default=True,
            ),
            max_pdf_size_mb=max_pdf_size_mb,
            max_files_per_upload=max_files_per_upload,
            max_request_body_mb=max_request_body_mb,
            rate_limit_per_minute=rate_limit_per_minute,
            chunk_size_tokens=int(os.getenv("CHUNK_SIZE_TOKENS", "800")),
            chunk_overlap_tokens=int(os.getenv("CHUNK_OVERLAP_TOKENS", "150")),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            ),
            data_dir=data_dir,
            processed_docs_dir=processed_docs_dir,
            chroma_db_dir=chroma_db_dir,
            evaluation_storage_dir=evaluation_storage_dir,
            auth_db_path=auth_db_path,
            jobs_dir=jobs_dir,
            staging_dir=staging_dir,
            reports_dir=reports_dir,
            jwt_expiration_minutes=jwt_expiration_minutes,
            rag_top_k=int(os.getenv("RAG_TOP_K", "5")),
            rag_similarity_threshold=float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.25")),
            agent_max_revisions=min(2, max(0, int(os.getenv("AGENT_MAX_REVISIONS", "2")))),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        )
