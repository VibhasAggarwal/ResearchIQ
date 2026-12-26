# ResearchIQ — AI Research & Knowledge Assistant

**ResearchIQ** is a production-hardened, multi-user Retrieval-Augmented Generation (RAG) and Multi-Agent AI research platform. Authenticated users can upload research PDFs (synchronously or via non-blocking background ingestion), inspect page-accurate text and chunks, ask grounded questions with verified page-level citations, compare papers across a three-agent verification loop, generate structured research reports, and monitor retrieval quality and live system telemetry from an interactive **Evaluation & Monitoring Dashboard**.

---

## System Architecture

```mermaid
flowchart LR
    UI["Streamlit Frontend\n(Auth Gate, Workspace, Reports,\nEvaluation & Telemetry Dashboard)"] -->|HTTPS + Bearer JWT + X-Request-ID| API["FastAPI Backend\n(Uvicorn ASGI + Rate Limit\n+ Security Headers + Metrics)"]

    subgraph Auth["Authentication & Isolation"]
        AUTH["AuthService\n(SQLite + bcrypt + HS256 JWT\n+ Server-Side Token Revocation)"]
    end

    subgraph Ingestion["Async & Sync PDF Ingestion"]
        JOBS["JobManager\n(FastAPI BackgroundTasks\nPending -> Processing -> Completed/Failed)"]
        PDF["PyMuPDF Processor\n(Sanitization, SHA-256, 1-based Pages)"]
        CHK["Page-Bounded Chunker\n(~800 tokens / 150 overlap)"]
        EMB["Reusable MiniLM-L6-v2\n(384-d Batch Embeddings)"]
        JOBS --> PDF --> CHK --> EMB
    end

    subgraph Storage["Persistent Storage (/app/data)"]
        AUTHDB["auth.sqlite3\n(Users & Revoked JTIs)"]
        FS["processed/\n(User-Owned Metadata & Chunks)"]
        CHROMA["chroma_db/\n(ChromaDB · Cosine · user_id Filter)"]
        JOBFS["jobs/ & staging/\n(Retryable Job State)"]
        REPFS["reports/\n(User-Owned Research Reports)"]
        EVALFS["evaluations/\n(User-Owned Eval Runs)"]
    end

    subgraph Intelligence["RAG & Multi-Agent Engine"]
        RET["Retrieval Service\n(LRU Query-Embed Cache +\nuser_id Cosine Search)"]
        STD["Standard RAG Service"]
        ORCH["Agent Orchestrator"]
        RA["Research Agent"]
        AA["Analysis Agent"]
        VA["Verification Agent\n(Claim + Citation Audit)"]
        GEM["Gemini Service\n(google-genai + Backoff Retries)"]
        RET --> STD --> GEM
        ORCH --> RA --> AA --> VA
        VA -. "Revision (max 2)" .-> AA
        RA --> RET
        AA --> GEM
        VA --> GEM
    end

    API --> AUTH --> AUTHDB
    API --> JOBS
    JOBS --> JOBFS
    EMB --> FS
    EMB --> CHROMA
    RET --> CHROMA
    API --> STD
    API --> ORCH
    API --> REP["ReportService"] --> ORCH
    REP --> REPFS
    API --> EVAL["EvaluationRunner"] --> RET
    EVAL --> STD
    EVAL --> ORCH
    EVAL --> EVALFS
```

---

## Key Features

- **Multi-User Authentication & Strict Isolation:** Account registration, login, `bcrypt` password hashing (never plaintext), signed HS256 JWT tokens with expiration, server-side logout revocation, and backend-enforced per-user ownership across documents, ChromaDB vector queries, chat sessions, background jobs, research reports, and evaluation runs.
- **Background PDF Ingestion Pipeline:** Non-blocking uploads (`POST /documents/upload-async`) with real-time progress stages (`pending → processing [extracting / chunking / embedding / indexing] → completed | failed`), duplicate job prevention (`HTTP 409`), automatic staged-file cleanup, and safe retry (`POST /documents/jobs/{job_id}/retry`).
- **Page-Accurate PDF Extraction & Chunking:** PyMuPDF (`pymupdf`) extraction preserving 1-based page numbers, per-user SHA-256 deduplication, page-bounded overlapping chunks (`800` tokens / `150` overlap), and clear rejection of corrupted, password-protected, oversized, or image-only PDFs.
- **Grounded Standard RAG Pipeline:** Reusable `all-MiniLM-L6-v2` (384-d) embeddings, bounded LRU query-embedding cache, persistent ChromaDB cosine similarity retrieval with configurable `top_k` and relevance thresholds, and deterministic application-side citations (`Filename.pdf – Page N`).
- **Multi-Agent Research Workflow:** Lightweight rule-based intent router (`question_answering`, `document_summarization`, `document_comparison`, `information_extraction`, `follow_up`) orchestrating **Research Agent → Analysis Agent → Verification Agent** with up to 2 verification-driven revision loops and real execution traces.
- **Grounded Research Reports:** Generate, inspect, and manage user-owned Markdown research reports built directly through the verified multi-agent pipeline.
- **Evaluation & Live Telemetry Dashboard:** Measure real `Precision@K`, `Recall@K`, `MRR`, `Citation Accuracy`, `Answer Relevance`, `Groundedness`, `Unsupported-Answer Detection`, and `Agent Success Rate`, alongside live API latency (`avg` / `p95`), cache hit rate, and subsystem health.

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Backend API** | FastAPI, Uvicorn (ASGI), Pydantic v2, Python 3.11+ |
| **Authentication** | `bcrypt` password hashing, `PyJWT` (HS256), SQLite (`auth.sqlite3`) |
| **Frontend UI** | Streamlit (dark-themed multipage SaaS UI), Altair, Pandas |
| **PDF Processing** | PyMuPDF (`pymupdf`) |
| **Embeddings** | Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`, 384-d) |
| **Vector Store** | ChromaDB (`PersistentClient`, cosine distance space, metadata filtering) |
| **LLM** | Google Gemini via official `google-genai` SDK (default `gemini-3.5-flash-lite`) |
| **Observability** | Structured JSON logging, `X-Request-ID` propagation, secret/JWT redaction, thread-safe `MetricsCollector` |
| **Containers & Cloud** | Docker (`Dockerfile.backend`, `Dockerfile.frontend`), Docker Compose, Render (`render.yaml`), Streamlit Community Cloud |
| **Testing** | Pytest, FastAPI `TestClient`, Streamlit `AppTest` |

---

## RAG & Multi-Agent Workflows

### Standard RAG Workflow (`POST /chat/ask`)
1. Authenticate JWT and resolve `user_id`.
2. Embed the question (reusing the bounded LRU query-embedding cache on repeated queries).
3. Query ChromaDB with a strict metadata filter (`user_id == current_user` and optional `document_id`), applying the cosine similarity threshold (`similarity = 1 - cosine_distance`).
4. If no relevant chunks pass the threshold, return an explicit insufficient-context response without calling Gemini.
5. Otherwise, build a bounded context prompt (capped per chunk to control token cost), call Gemini with exponential-backoff retries, attach verified source citations built from retrieved metadata, and store the turn in `(user_id, session_id)` history.

### Multi-Agent Workflow (`POST /agents/execute`)
1. **Task Router:** Classifies query intent with zero LLM overhead.
2. **Research Agent:** Runs user-scoped ChromaDB retrieval (ensuring per-document retrieval for comparisons) and evaluates evidence sufficiency.
3. **Analysis Agent:** Synthesizes structured findings, key points, contradictions, and uncertainties strictly from retrieved chunks.
4. **Verification Agent:** Audits every factual claim and citation against the raw retrieved evidence. If unsupported claims or invalid citations are detected, requests a targeted revision from the Analysis Agent (bounded at a maximum of **2** revisions).
5. Returns the final verified response, sources, structured agent outputs, and real per-agent timing trace.

---

## Authentication & Security Architecture

- **Password Security:** Passwords require at least 8 characters and are hashed with `bcrypt` (`12` rounds by default); plaintext passwords are never stored or logged.
- **JWT Sessions & Logout Revocation:** Tokens are signed with HS256 using `JWT_SECRET_KEY`, expire after `JWT_EXPIRATION_MINUTES` (default `60`), and include a unique `jti`. Calling `POST /auth/logout` records the `jti` in SQLite `revoked_tokens` so logged-out tokens are immediately rejected (`HTTP 401`) even across backend restarts.
- **Backend-Enforced Multi-User Isolation:** Every protected route injects `current_user = Depends(get_current_user)` and passes `current_user.user_id` into `DocumentManager`, `VectorStore` (`where={"user_id": ...}`), `ConversationManager` (`(user_id, session_id)`), `JobManager`, `ReportService`, and `EvaluationRunner`. Cross-user access attempts consistently return `HTTP 404` or empty scoped results—never leaking existence of another user's IDs.
- **API Hardening:**
  - Strict PDF validation (extension, size, batch count, non-empty, non-encrypted, readable text) + `HTTP 413` request body cap.
  - Cross-platform filename sanitization and path-traversal rejection (`..`, slashes, null bytes) on all filenames and resource IDs.
  - Explicit CORS allow-list (wildcards `*` rejected) + security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`).
  - Per-IP sliding-window rate limiting (`HTTP 429`; `/health` exempt).
  - Global unhandled exception handler hiding stack traces and returning only a generic message + `request_id`.
  - Structured JSON log redaction stripping Gemini API keys, JWTs (`eyJ...`), `Bearer` tokens, `password=...`, and `access_token=...`.

---

## Database & Storage Design

All persistent state lives under `DATA_DIR` (default `./data`, mounted at `/app/data` in Docker/Render):

| Path | Store Type | Contents & Reliability Guarantees |
| :--- | :--- | :--- |
| `data/auth.sqlite3` | SQLite | `users` (hashed passwords) and `revoked_tokens` (revoked JWT `jti`s + expiry). |
| `data/processed/*.json` | Atomic JSON | User-owned document metadata, page text, chunks, and embeddings. Written via `.json.tmp` + atomic rename. |
| `data/chroma_db/` | ChromaDB (SQLite + HNSW) | Chunk embeddings + metadata (`user_id`, `document_id`, `document_name`, `page_number`, `chunk_id`). |
| `data/jobs/*.json` & `data/staging/*.pdf` | Atomic JSON + Staged PDFs | Persistent background ingestion job records. Staged PDFs are deleted immediately upon success and kept on failure for retries; interrupted in-flight jobs are marked retryable `failed` on restart. |
| `data/reports/*.json` | Atomic JSON | User-owned generated research reports with citations and verification metadata. |
| `data/evaluations/*.json` | Atomic JSON | User-owned evaluation run reports and per-case diagnostics. |

### Consistency, Rollback & Backup / Recovery
- **Atomic Multi-Store Commit:** If persisting `processed/{doc_id}.json` fails after writing chunks to ChromaDB, `DocumentManager` rolls back the inserted ChromaDB vectors immediately so zero orphaned vectors remain.
- **Startup Reconciliation (`reconcile_storage()`):** On startup, `DocumentManager` removes stray `.json.tmp` files, backfills any valid disk documents missing from ChromaDB, and prunes orphaned ChromaDB vectors that no longer have a matching disk record.
- **Backup Procedure:** Stop the backend (or pause uploads), then archive the entire `DATA_DIR` (`/app/data` or Docker volume `researchiq_data`) using `tar -czf researchiq-backup-$(date +%F).tar.gz /app/data`.
- **Recovery Procedure:** Restore the archive into `DATA_DIR`, start the backend, and verify `GET /system/status` reports `overall_status: "healthy"` (reconciliation runs automatically on boot).
- **Single-Writer Note:** Keep `--workers 1` on Uvicorn when using local SQLite + ChromaDB to avoid SQLite lock contention and duplicated PyTorch memory.

---

## API Documentation

Public endpoints require no token; all other endpoints require `Authorization: Bearer <access_token>`.

| Method | Path | Auth | Purpose |
| :--- | :--- | :---: | :--- |
| `GET` | `/health` | Public | Lightweight health probe for Docker / Render |
| `GET` | `/system/status` | Public | Safe component health (FastAPI, Auth DB, Gemini, Embeddings, ChromaDB, Storage) |
| `POST` | `/auth/register` | Public | Register a new user account and return a signed JWT |
| `POST` | `/auth/login` | Public | Authenticate by username or email and return a signed JWT |
| `POST` | `/auth/logout` | Bearer | Revoke the active JWT server-side |
| `GET` | `/auth/me` | Bearer | Return the authenticated user's profile |
| `GET` | `/system/metrics` | Bearer | Live API, document, retrieval/cache, Gemini, and agent telemetry |
| `GET` | `/rag/status` | Bearer | User-scoped ChromaDB, embedding, Gemini, and retrieval diagnostics |
| `POST` | `/documents/upload` | Bearer | Synchronous upload & indexing of 1+ PDFs |
| `POST` | `/documents/upload-async` | Bearer | Queue 1+ PDFs for non-blocking background processing (`HTTP 202`) |
| `GET` | `/documents/jobs` | Bearer | List user's background processing jobs (`?limit=&offset=`) |
| `GET` | `/documents/jobs/{job_id}` | Bearer | Inspect progress, stage, status, and errors for one job |
| `POST` | `/documents/jobs/{job_id}/retry` | Bearer | Safely retry a failed background processing job (`HTTP 202`) |
| `GET` | `/documents` | Bearer | Paginated list of user's documents (`?limit=&offset=`) |
| `GET` | `/documents/{document_id}` | Bearer | Document metadata, page previews, and extracted text |
| `GET` | `/documents/{document_id}/chunks` | Bearer | Chunk metadata & text (optional `?page_number=N`) |
| `DELETE` | `/documents/{document_id}` | Bearer | Delete user's document from disk, memory, and ChromaDB |
| `POST` | `/chat/retrieve` | Bearer | User-scoped semantic retrieval only (cosine similarity & distance) |
| `POST` | `/chat/ask` | Bearer | Standard RAG grounded Q&A with verified citations |
| `GET` / `DELETE` | `/chat/history` | Bearer | Paginated fetch (`?limit=&offset=`) or clear of `(user_id, session_id)` history |
| `POST` | `/agents/execute` | Bearer | Multi-Agent pipeline (`Research → Analysis → Verification`, max 2 revisions) |
| `POST` | `/reports/generate` | Bearer | Generate & persist a grounded multi-agent research report |
| `GET` | `/reports` | Bearer | Paginated list of user's research reports (`?limit=&offset=`) |
| `GET` / `DELETE` | `/reports/{report_id}` | Bearer | Inspect or delete a user's research report |
| `POST` | `/evaluation/run` | Bearer | Run live evaluation (`multi_agent`, `standard_rag`, or `retrieval_only`) |
| `GET` | `/evaluation/results` | Bearer | List user's persisted evaluation runs |
| `GET` | `/evaluation/results/{run_id}` | Bearer | Detailed per-case metrics & failed cases for one evaluation run |

---

## Local Setup & Execution

1. **Create and activate a virtual environment**

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` and set:
   - `GEMINI_API_KEY=<your-gemini-api-key>`
   - `JWT_SECRET_KEY=<random-32+-char-secret>` (generate via `python -c "import secrets; print(secrets.token_urlsafe(48))"`)

4. **Start FastAPI Backend (Terminal 1)**
   ```powershell
   uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
   ```

5. **Start Streamlit Frontend (Terminal 2)**
   ```powershell
   streamlit run frontend/app.py
   ```
   - Workspace: `http://localhost:8501`
   - Evaluation & Telemetry Dashboard: open **Evaluation Dashboard** from the left sidebar
   - Swagger API Docs: `http://127.0.0.1:8000/docs`

---

## Docker & Cloud Deployment

### Docker Compose
Two lean non-root containers (`python:3.11-slim`):
- **`Dockerfile.backend`**: CPU-only PyTorch + `requirements-backend.txt`, preloaded `all-MiniLM-L6-v2`, persistent `/app/data` volume, port `8000`, `/health` healthcheck.
- **`Dockerfile.frontend`**: Lightweight HTTP client (`requirements-frontend.txt`), port `8501`.

```bash
docker compose up --build -d
docker compose restart   # verifies data/ persistence across restarts
docker compose down
```

### Separate Cloud Deployment (Render + Streamlit Community Cloud)
| Component | Platform | Minimum Spec | Notes |
| :--- | :--- | :--- | :--- |
| **FastAPI Backend** | **Render Web Service (Docker)** via [render.yaml](file:///d:/Download/ResearchIQ/render.yaml) | **2 GB RAM, 1 CPU + 10 GB Persistent Disk** at `/app/data` | Set `GEMINI_API_KEY`, `JWT_SECRET_KEY` (auto-generated by `render.yaml`), and `CORS_ALLOWED_ORIGINS`. Free 512 MB ephemeral tiers cannot run local PyTorch embeddings or persist ChromaDB. |
| **Streamlit Frontend** | **Streamlit Community Cloud** | Lightweight HTTP client (`requirements-frontend.txt`) | Set `APP_ENV = "production"` and `BACKEND_URL = "https://<your-backend>.onrender.com"` in App Secrets. |

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `APP_ENV` | `development` | `development` or `production` |
| `GEMINI_API_KEY` | *(required for LLM)* | Google Gemini API key (backend only, never sent to frontend) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model name |
| `GEMINI_TIMEOUT_SECONDS` | `45` | Upstream LLM request timeout |
| `GEMINI_MAX_RETRIES` | `2` | Exponential-backoff retries on transient 429/5xx/timeouts |
| `JWT_SECRET_KEY` | *(required in prod)* | Secret signing key for HS256 JWTs (`>= 32` random chars) |
| `JWT_EXPIRATION_MINUTES` | `60` | Access token lifetime in minutes |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:8501,http://127.0.0.1:8501` | Explicit comma-separated allowed origins (wildcards rejected) |
| `ENABLE_API_DOCS` | `true` | Enable/disable `/docs`, `/redoc`, `/openapi.json` |
| `BACKEND_URL` | `http://127.0.0.1:8000` (dev) | Backend base URL used by Streamlit |
| `MAX_PDF_SIZE_MB` / `MAX_FILES_PER_UPLOAD` | `25` / `10` | Per-file size cap and batch upload count limit |
| `MAX_REQUEST_BODY_MB` | `60` | Global HTTP request body cap (`HTTP 413`) |
| `RATE_LIMIT_PER_MINUTE` | `120` | Per-client sliding-window limit (`HTTP 429`; `/health` exempt) |
| `DATA_DIR` | `data` | Root directory for `auth.sqlite3`, `processed/`, `chroma_db/`, `jobs/`, `staging/`, `reports/`, `evaluations/` |
| `RAG_TOP_K` / `RAG_SIMILARITY_THRESHOLD` | `5` / `0.25` | Default retrieval depth and cosine similarity threshold |
| `AGENT_MAX_REVISIONS` | `2` | Maximum verification-driven revision loops |

---

## Testing

All automated tests run completely offline without requiring a live Gemini API key (external LLM calls are mocked; temporary directories isolate all SQLite, ChromaDB, and JSON state):

```powershell
pytest -v
```

Test coverage includes:
- Authentication lifecycle (`bcrypt`, JWT expiration, server-side logout revocation, protected route `401` enforcement)
- Cross-user isolation across documents, ChromaDB vector retrieval, chat history, background jobs, research reports, and evaluation runs
- Background PDF ingestion (async completion, duplicate job prevention, corrupted PDF failure, transient failure safe retry)
- Storage rollback on partial failure, startup orphan vector reconciliation, and full restart persistence
- PDF extraction, page-bounded chunking, embeddings, RAG pipeline, multi-agent orchestration, evaluation metrics, security headers, rate limiting, and Streamlit `AppTest` UI tests

---

## Recommended Git Commit Workflow

When publishing to GitHub, verify `.env` and `data/*` remain untracked (`git status`) and organize history into clean, focused commits:

```bash
git add backend/services/auth_service.py backend/api/auth.py backend/api/dependencies.py
git commit -m "feat(auth): add SQLite user store, bcrypt hashing, and HS256 JWT revocation"

git add backend/services/vector_store.py backend/services/document_manager.py backend/services/conversation_manager.py backend/services/retrieval_service.py backend/services/rag_service.py backend/agents/ backend/evaluation/
git commit -m "feat(isolation): enforce backend multi-user ownership across storage, ChromaDB, chat, agents, and evals"

git add backend/services/job_manager.py backend/services/metrics_service.py backend/services/report_service.py backend/api/ backend/main.py backend/core/
git commit -m "feat(backend): add async PDF jobs, storage reconciliation, query cache, telemetry, and research reports"

git add frontend/
git commit -m "feat(frontend): add Streamlit auth gate, background upload queue, reports panel, and telemetry monitor"

git add tests/ README.md .env.example requirements*.txt docker-compose.yml render.yaml
git commit -m "test(docs): add Phase 8 security/isolation/job tests and update production documentation"
```

---

## Known Limitations

- **Single-Instance Persistence:** Local SQLite (`auth.sqlite3`), ChromaDB (`PersistentClient`), and JSON files are designed for a single backend process with a persistent disk/volume. Scaling horizontally across multiple replicas requires migrating auth/jobs to PostgreSQL, vectors to a managed vector server (Chroma Server / Qdrant / pgvector), and PDFs to object storage (S3/GCS), plus moving background ingestion to a dedicated worker queue (Redis + Celery/RQ).
- **In-Process Background Workers:** FastAPI `BackgroundTasks` run in the backend process; if the container restarts mid-ingestion, interrupted jobs are automatically marked `failed` and can be safely retried once the server is back up.
- **In-Memory Conversation History & Telemetry:** Chat messages and runtime metric counters reset on backend restart (users, revoked tokens, documents, ChromaDB vectors, job records, reports, and evaluation runs persist on disk).
- **No Cross-Encoder Reranker:** Retrieval uses cosine similarity over `all-MiniLM-L6-v2` embeddings; no separate reranking model is installed.
- **No OCR:** Scanned / image-only PDFs without embedded text layers are rejected (`HTTP 422`).
- **RAM Footprint:** Local `all-MiniLM-L6-v2` + PyTorch requires ~1 GB+ RAM on the backend host (provision at least 2 GB RAM in production).
