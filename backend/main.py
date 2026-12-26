"""FastAPI application entry point for ResearchIQ (Phase 8 Final Hardened Build)."""

from collections import defaultdict, deque
import logging
import threading
import time
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.agents.analysis_agent import AnalysisAgent
from backend.agents.orchestrator import AgentOrchestrator
from backend.agents.research_agent import ResearchAgent
from backend.agents.verification_agent import VerificationAgent
from backend.api.agents import router as agents_router
from backend.api.auth import router as auth_router
from backend.api.chat import router as chat_router
from backend.api.documents import router as documents_router
from backend.api.evaluation import router as evaluation_router
from backend.api.health import router as health_router
from backend.api.reports import router as reports_router
from backend.api.system import router as system_router
from backend.core.config import AppSettings
from backend.core.logging_config import (
    configure_structured_logging,
    log_structured_event,
    request_id_ctx,
)
from backend.evaluation.evaluator import EvaluationRunner
from backend.services.auth_service import AuthService
from backend.services.chunking_service import ChunkingService
from backend.services.conversation_manager import ConversationManager
from backend.services.document_manager import DocumentManager
from backend.services.document_processor import DocumentProcessor
from backend.services.embedding_service import EmbeddingService
from backend.services.gemini_service import GeminiService
from backend.services.job_manager import JobManager
from backend.services.metrics_service import MetricsCollector
from backend.services.rag_service import RAGService
from backend.services.report_service import ReportService
from backend.services.retrieval_service import RetrievalService
from backend.services.vector_store import VectorStore

load_dotenv()
configure_structured_logging()

logger = logging.getLogger(__name__)


class SlidingWindowRateLimiter:
    """Lightweight thread-safe per-client sliding-window rate limiter."""

    def __init__(self, requests_per_minute: int) -> None:
        self.limit = requests_per_minute
        self.window_seconds = 60.0
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, client_key: str) -> bool:
        if self.limit <= 0:
            return True
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits[client_key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.limit:
                return False
            bucket.append(now)
            return True


def _build_orchestrator(
    retrieval_service: RetrievalService,
    document_manager: DocumentManager,
    gemini_service: GeminiService,
    conversation_manager: ConversationManager,
    max_revisions: int = 2,
    metrics_collector: MetricsCollector | None = None,
) -> AgentOrchestrator:
    """Build the shared multi-agent orchestrator reusing existing RAG/Gemini services."""
    research_agent = ResearchAgent(
        retrieval_service=retrieval_service,
        document_manager=document_manager,
    )
    analysis_agent = AnalysisAgent(gemini_service=gemini_service)
    verification_agent = VerificationAgent(gemini_service=gemini_service)

    return AgentOrchestrator(
        research_agent=research_agent,
        analysis_agent=analysis_agent,
        verification_agent=verification_agent,
        conversation_manager=conversation_manager,
        max_revisions=max_revisions,
        metrics_collector=metrics_collector,
    )


def _build_default_services(settings: AppSettings):
    """Construct shared application-level services from AppSettings."""
    metrics_collector = MetricsCollector()
    auth_service = AuthService(
        db_path=settings.auth_db_path,
        token_expiration_minutes=settings.jwt_expiration_minutes,
    )
    processor = DocumentProcessor(
        max_file_size_bytes=int(settings.max_pdf_size_mb * 1024 * 1024)
    )
    chunker = ChunkingService(
        chunk_size=settings.chunk_size_tokens,
        chunk_overlap=settings.chunk_overlap_tokens,
    )
    embedding_service = EmbeddingService(model_name=settings.embedding_model)
    vector_store = VectorStore(persist_directory=settings.chroma_db_dir)

    document_manager = DocumentManager(
        processor=processor,
        chunker=chunker,
        embedding_service=embedding_service,
        storage_dir=settings.processed_docs_dir,
        vector_store=vector_store,
        metrics_collector=metrics_collector,
    )
    job_manager = JobManager(
        document_manager=document_manager,
        jobs_dir=settings.jobs_dir,
        staging_dir=settings.staging_dir,
    )
    retrieval_service = RetrievalService(
        embedding_service=embedding_service,
        vector_store=vector_store,
        document_manager=document_manager,
        default_top_k=settings.rag_top_k,
        similarity_threshold=settings.rag_similarity_threshold,
        metrics_collector=metrics_collector,
    )
    gemini_service = GeminiService(metrics_collector=metrics_collector)
    conversation_manager = ConversationManager()
    rag_service = RAGService(
        retrieval_service=retrieval_service,
        gemini_service=gemini_service,
        conversation_manager=conversation_manager,
    )
    agent_orchestrator = _build_orchestrator(
        retrieval_service=retrieval_service,
        document_manager=document_manager,
        gemini_service=gemini_service,
        conversation_manager=conversation_manager,
        max_revisions=settings.agent_max_revisions,
        metrics_collector=metrics_collector,
    )
    evaluation_runner = EvaluationRunner(
        document_manager=document_manager,
        retrieval_service=retrieval_service,
        rag_service=rag_service,
        agent_orchestrator=agent_orchestrator,
        storage_dir=settings.evaluation_storage_dir,
    )
    report_service = ReportService(
        orchestrator=agent_orchestrator,
        document_manager=document_manager,
        storage_dir=settings.reports_dir,
    )

    return (
        auth_service,
        metrics_collector,
        document_manager,
        job_manager,
        vector_store,
        retrieval_service,
        gemini_service,
        conversation_manager,
        rag_service,
        agent_orchestrator,
        evaluation_runner,
        report_service,
    )


def create_app(
    document_manager: DocumentManager | None = None,
    vector_store: VectorStore | None = None,
    gemini_service: GeminiService | None = None,
    conversation_manager: ConversationManager | None = None,
    retrieval_service: RetrievalService | None = None,
    rag_service: RAGService | None = None,
    agent_orchestrator: AgentOrchestrator | None = None,
    evaluation_runner: EvaluationRunner | None = None,
    auth_service: AuthService | None = None,
    job_manager: JobManager | None = None,
    metrics_collector: MetricsCollector | None = None,
    report_service: ReportService | None = None,
    settings: AppSettings | None = None,
) -> FastAPI:
    """Create and configure the production-hardened, multi-user ResearchIQ FastAPI application."""
    cfg = settings or AppSettings.from_env()
    configure_structured_logging(cfg.log_level)

    app = FastAPI(
        title="ResearchIQ API",
        description="Production Multi-User Backend API for ResearchIQ – AI Research & Knowledge Assistant.",
        version="2.0.0",
        docs_url="/docs" if cfg.enable_api_docs else None,
        redoc_url="/redoc" if cfg.enable_api_docs else None,
        openapi_url="/openapi.json" if cfg.enable_api_docs else None,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
    )

    rate_limiter = SlidingWindowRateLimiter(cfg.rate_limit_per_minute)
    max_body_bytes = int(cfg.max_request_body_mb * 1024 * 1024)

    if (
        document_manager is None
        and vector_store is None
        and rag_service is None
        and agent_orchestrator is None
        and evaluation_runner is None
        and auth_service is None
    ):
        (
            auth_service,
            metrics_collector,
            document_manager,
            job_manager,
            vector_store,
            retrieval_service,
            gemini_service,
            conversation_manager,
            rag_service,
            agent_orchestrator,
            evaluation_runner,
            report_service,
        ) = _build_default_services(cfg)
    else:
        metrics_collector = metrics_collector or MetricsCollector()
        if auth_service is None:
            auth_service = AuthService(
                db_path=cfg.auth_db_path,
                token_expiration_minutes=cfg.jwt_expiration_minutes,
            )

        resolved_vector_store = vector_store or (
            document_manager.vector_store if document_manager is not None else None
        )
        if resolved_vector_store is None:
            resolved_vector_store = VectorStore(persist_directory=cfg.chroma_db_dir)
        vector_store = resolved_vector_store

        if document_manager is None:
            document_manager = DocumentManager(
                storage_dir=cfg.processed_docs_dir,
                vector_store=vector_store,
                metrics_collector=metrics_collector,
            )
        else:
            if document_manager.vector_store is None:
                document_manager.vector_store = vector_store
            if document_manager.metrics_collector is None:
                document_manager.metrics_collector = metrics_collector

        if job_manager is None:
            job_manager = JobManager(
                document_manager=document_manager,
                jobs_dir=cfg.jobs_dir,
                staging_dir=cfg.staging_dir,
            )

        if retrieval_service is None:
            retrieval_service = RetrievalService(
                embedding_service=document_manager.embedding_service,
                vector_store=vector_store,
                document_manager=document_manager,
                metrics_collector=metrics_collector,
            )
        elif retrieval_service.metrics_collector is None:
            retrieval_service.metrics_collector = metrics_collector

        if gemini_service is None:
            gemini_service = GeminiService(metrics_collector=metrics_collector)
        elif gemini_service.metrics_collector is None:
            gemini_service.metrics_collector = metrics_collector

        if conversation_manager is None:
            conversation_manager = ConversationManager()

        if rag_service is None:
            rag_service = RAGService(
                retrieval_service=retrieval_service,
                gemini_service=gemini_service,
                conversation_manager=conversation_manager,
            )

        if agent_orchestrator is None:
            agent_orchestrator = _build_orchestrator(
                retrieval_service=retrieval_service,
                document_manager=document_manager,
                gemini_service=gemini_service,
                conversation_manager=conversation_manager,
                max_revisions=cfg.agent_max_revisions,
                metrics_collector=metrics_collector,
            )
        elif agent_orchestrator.metrics_collector is None:
            agent_orchestrator.metrics_collector = metrics_collector

        if evaluation_runner is None:
            evaluation_runner = EvaluationRunner(
                document_manager=document_manager,
                retrieval_service=retrieval_service,
                rag_service=rag_service,
                agent_orchestrator=agent_orchestrator,
                storage_dir=cfg.evaluation_storage_dir,
            )

        if report_service is None:
            report_service = ReportService(
                orchestrator=agent_orchestrator,
                document_manager=document_manager,
                storage_dir=cfg.reports_dir,
            )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        req_id = request_id_ctx.get()
        log_structured_event(
            logger,
            event="unhandled_exception",
            message="Unhandled server exception",
            level=logging.ERROR,
            request_id=req_id,
            method=request.method,
            path=request.url.path,
            error_type=type(exc).__name__,
            failure_reason=str(exc),
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "An internal server error occurred. Please try again later.",
                "request_id": req_id,
            },
            headers={"X-Request-ID": req_id},
        )

    @app.middleware("http")
    async def production_security_and_logging_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        token = request_id_ctx.set(req_id)
        started = time.perf_counter()

        try:
            content_length = request.headers.get("content-length")
            if content_length:
                try:
                    if int(content_length) > max_body_bytes:
                        metrics_collector.record_http_request(
                            request.url.path, status.HTTP_413_CONTENT_TOO_LARGE, 0.0
                        )
                        return JSONResponse(
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                            content={
                                "detail": (
                                    f"Request payload exceeds the maximum allowed size of "
                                    f"{cfg.max_request_body_mb:.0f} MB."
                                ),
                                "request_id": req_id,
                            },
                            headers={"X-Request-ID": req_id},
                        )
                except ValueError:
                    pass

            if request.url.path != "/health":
                client_ip = (
                    request.headers.get("x-forwarded-for", "").split(",")[0].strip()
                    or (request.client.host if request.client else "unknown")
                )
                if not rate_limiter.allow(client_ip):
                    metrics_collector.record_http_request(
                        request.url.path, status.HTTP_429_TOO_MANY_REQUESTS, 0.0
                    )
                    return JSONResponse(
                        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                        content={
                            "detail": "Too many requests. Please slow down and try again shortly.",
                            "request_id": req_id,
                        },
                        headers={"X-Request-ID": req_id},
                    )

            response = await call_next(request)
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            metrics_collector.record_http_request(
                request.url.path, response.status_code, elapsed_ms
            )

            response.headers["X-Request-ID"] = req_id
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["Referrer-Policy"] = "no-referrer"

            log_structured_event(
                logger,
                event="http_request",
                message="Handled HTTP request",
                request_id=req_id,
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                duration_ms=elapsed_ms,
            )
            return response
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            metrics_collector.record_http_request(request.url.path, 500, elapsed_ms)
            log_structured_event(
                logger,
                event="http_request_error",
                message="Unhandled exception during HTTP request",
                level=logging.ERROR,
                request_id=req_id,
                method=request.method,
                path=request.url.path,
                duration_ms=elapsed_ms,
                error_type=type(exc).__name__,
                failure_reason=str(exc),
            )
            raise
        finally:
            request_id_ctx.reset(token)

    app.state.started_perf = time.perf_counter()
    app.state.settings = cfg
    app.state.max_files_per_upload = cfg.max_files_per_upload
    app.state.auth_service = auth_service
    app.state.metrics_collector = metrics_collector
    app.state.document_manager = document_manager
    app.state.job_manager = job_manager
    app.state.vector_store = vector_store
    app.state.retrieval_service = retrieval_service
    app.state.gemini_service = gemini_service
    app.state.conversation_manager = conversation_manager
    app.state.rag_service = rag_service
    app.state.agent_orchestrator = agent_orchestrator
    app.state.evaluation_runner = evaluation_runner
    app.state.report_service = report_service

    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(documents_router)
    app.include_router(chat_router)
    app.include_router(agents_router)
    app.include_router(reports_router)
    app.include_router(evaluation_router)
    app.include_router(system_router)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    runtime_settings = AppSettings.from_env()
    uvicorn.run(
        "backend.main:app",
        host=runtime_settings.host,
        port=runtime_settings.port,
        reload=not runtime_settings.is_production,
        workers=1,
        timeout_keep_alive=75,
    )
