# LexFind

AI-powered legal research and document analysis platform over Indian case law. LexFind provides hybrid semantic + keyword search across **46,865** indexed judgments (**1,162,730** chunks), session-persistent RAG chat over corpus cases or private PDF uploads, and a 14-node LangGraph orchestrator with self-corrective retrieval.

---

## Key Features

- **Hybrid Legal Search (`Qdrant`):** Searches 1,162,730 chunk vectors using 768-dim dense embeddings (`sentence-transformers/all-mpnet-base-v2`) fused with `Qdrant/bm25` sparse vectors via Reciprocal Rank Fusion (RRF), plus metadata filters (`court`, `year`, `state`, `case_type`, `section_type`) and exact party-name lookup in PostgreSQL.
- **14-Node Agentic RAG (`LangGraph`):** Classifies queries across 5 execution paths (`corpus_search`, `document_chat`, `general`, `general_summary`, and `blocked`), rewrites follow-ups into standalone queries, grades retrieved passages (`openai/gpt-oss-20b`), runs up to 1 adaptive retry on low relevance, optionally augments recency-sensitive queries via Tavily, and streams cited responses over SSE (`openai/gpt-oss-120b`).
- **Dual-Store Document Isolation (`Qdrant` + `pgvector`):** Pre-indexed public judgments live in Qdrant (`legal_corpus_hybrid`), while user-uploaded PDFs are stored separately in PostgreSQL + `pgvector` (`document_embeddings`) with JWT authentication and `owner_id` authorization checks on every attach, chat retrieval, status check, and PDF download.
- **Async PDF Ingestion (`Celery` + `RabbitMQ`):** Private PDF uploads (validated up to 10 MB with SHA-256 per-owner deduplication) are extracted via PyMuPDF, split into 1,000-character chunks (`RecursiveCharacterTextSplitter`), embedded with `all-mpnet-base-v2`, summarized via Groq, and indexed in PostgreSQL without blocking the FastAPI server (with a FastAPI `BackgroundTasks` fallback if Celery is unavailable).
- **Rate-Limited, Persistent Workspace:** Conversations, attached documents, and payload-derived citations persist in PostgreSQL. Chat (`30 req/min/user`) and search (`60 req/min/user`) endpoints use a Redis sliding-window rate limiter with automatic in-memory fallback.

---

## Architecture

```mermaid
flowchart TD
    User([User]) --> Frontend["React 18 + Vite + Tailwind CSS"]
    Frontend -- "REST / JWT / SSE" --> API["FastAPI API"]
    API -- "Upload task" --> RMQ["RabbitMQ"] --> Worker["Celery Worker<br>(PyMuPDF + MPNet)"] --> PG[("PostgreSQL 17 + pgvector<br>Users, Sessions, Corpus Text, Private Embeddings")]
    API -- "Hybrid / Keyword Search" --> Qdrant[("Qdrant<br>(legal_corpus_hybrid: 1.16M Dense + BM25)")]
    API -- "Chat turn" --> Graph["14-Node LangGraph Agent"]
    Graph -- "Corpus retrieval" --> Qdrant
    Graph -- "Private PDF retrieval" --> PG
    Graph -- "Optional recency search" --> Tavily["Tavily Web Search"]
    Graph -. "prompt_messages" .-> API
    API -. "AsyncGroq SSE stream + citations" .-> Frontend
```

### Core Design Choices

- **Why Qdrant + PostgreSQL (`pgvector`)?** Qdrant handles high-volume hybrid dense+BM25 RRF search and filtered pre-selection over 1.16M shared corpus chunks (with `chunk_text` stored in PostgreSQL `legal_chunks` and hydrated by `chunk_id` to keep Qdrant payloads lightweight). Private user uploads live in PostgreSQL `document_embeddings`, indexed by a B-tree on `document_id`, and run an exact cosine distance scan (`<=>`) scoped to the attached document—avoiding global HNSW post-filter recall drops on single-document slices.
- **Why Section-Aware Offline Chunking vs. Recursive Splitting?** Offline corpus ingestion ([metadata_extractor.py](backend/scripts/qdrant_ingestion/metadata_extractor.py)) scans for 11 Indian legal section markers (`facts`, `issues`, `arguments`, `analysis`, `held`, `judgment`, `ratio`, `order`, `headnote`, `bench`, `header`) and chunks along sentence boundaries when `>= 3` unique sections appear, falling back to `sentence_aware` chunking otherwise. User uploads use page-scoped `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)` with page numbers preserved for citations.
- **Guardrails & Fail-Open Policy:** On unattached `auto` queries, `classifier_node` acts as a legal-domain guardrail and routes off-topic inputs to a fixed `blocked` response with zero retrieval. Sessions with attached documents or explicit modes skip the classifier LLM call to avoid extra latency and false rejections, relying on strict document-grounded prompting in `response_generation`. Both `classifier_node` and `retrieval_grader_node` fail open on upstream Groq errors so transient outages degrade gracefully instead of failing requests.
- **Zero-Hallucination Citations:** Citations are built deterministically from Qdrant payloads and PostgreSQL `document_chunks` rows—never extracted by an LLM—and emitted in a dedicated SSE `citations` event before `[DONE]`.

---

## Retrieval Evaluation

Evaluated on **2026-11-05** against the live `legal_corpus_hybrid` collection (`1,162,730` chunks from `46,865` judgments) using a deterministic 192-judgment sample (576 queries across 3 query types, top-5 unique documents). All raw logs and reproduction scripts are committed under [`backend/scripts/hybrid/`](backend/scripts/hybrid/).

| Query Type (192 each) | Dense Hit@5 | Sparse (BM25) Hit@5 | Hybrid (RRF) Hit@5 | Hybrid Warm p50 Latency |
|---|---|---|---|---|
| **Excerpt** (400 chars) | 29.2% | 76.0% | **78.1%** | 99.9 ms |
| **Single Sentence** | 21.4% | **74.5%** | 72.4% | 43.6 ms |
| **Case Title** | 4.7% | **26.6%** | 25.5% | 39.5 ms |
| **Mean (576 queries)** | **18.4%** (MRR 0.143) | **59.0%** (MRR 0.546) | **58.7%** (MRR 0.446) | p95 < 145 ms |

**Key Takeaways:**
- Hybrid RRF raises mean Hit@5 from **18.4% to 58.7%** (**3.19×** over dense-only) and excerpt Hit@5 from **29.2% to 78.1%**.
- **BM25 drives the lexical gain:** Sparse-only achieves **59.0%** mean Hit@5 and higher MRR (`0.546` vs `0.446`) because exact case numbers, statutes, and party names are diluted by mean-pooled 768-d embeddings across boilerplate legal prose.
- **Title lookup bottleneck:** Case-title Hit@5 reaches **49.4%** when a clean `X v. Y` title is parsed (`n = 79`), vs. `8.8%` on noisy jurisdiction headers (`n = 113`); the UI also exposes `/api/search/by-name` (PostgreSQL `ILIKE`) for exact party/title search.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 18, React Router 7, Tailwind CSS 3, Vite 5, Axios, `react-markdown` |
| **Backend** | Python 3.11+, FastAPI, Uvicorn/Gunicorn, SQLAlchemy 2, Alembic, Pydantic 2, JWT (`python-jose`, `bcrypt`) |
| **Agent & NLP** | LangGraph, LangChain (`langchain-text-splitters`), Groq (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`), `sentence-transformers/all-mpnet-base-v2`, `fastembed` (`Qdrant/bm25`), PyTorch 2.6, PyMuPDF, Tavily (optional) |
| **Data & Queue** | Qdrant, PostgreSQL 17 (`pgvector`), Celery 5, RabbitMQ 3, Redis 7 |
| **Infra & CI** | Docker, Docker Compose, Nginx, Azure Blob Storage (optional, local disk default), GitHub Actions (`pytest`) |

---

## Quick Start

### Prerequisites
- Docker & Docker Compose
- Groq API key ([console.groq.com](https://console.groq.com))
- Node.js 18+ (for the Vite frontend) and Python 3.11+ (if running backend services outside Docker)

### 1. Configure Environment
```bash
cp backend/.env.example backend/.env
```
Set at minimum `GROQ_API_KEY` and a non-placeholder `JWT_SECRET_KEY` (at least 32 characters, e.g., `openssl rand -hex 32`) in `backend/.env`.

### 2. Start Backend & Infrastructure (Docker Compose)
```bash
docker compose up -d --build
```
This starts `qdrant` (`6333`), `db` (`5433` on host -> `5432`), `rabbitmq` (`5672` / UI `15672`), `redis` (`6379`), runs `alembic upgrade head` via `migrate`, and starts `api` (`8000`) and `celery_worker`.

> **Note on corpus data:** The 46,865 judgment PDFs and generated vectors are not committed to Git. Private PDF upload and general legal chat work out of the box; to populate Qdrant for corpus search, follow the ingestion steps in [docs/setup_and_installation.md](docs/setup_and_installation.md).

### 3. Start Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` (API docs at `http://localhost:8000/docs`).

<details>
<summary>Alternative: Run FastAPI & Celery locally without building backend containers</summary>

```bash
docker compose up -d db rabbitmq qdrant redis

cd backend
python -m venv venv
# Windows: .\venv\Scripts\activate  |  Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
alembic upgrade head

# Terminal 1: API
uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8000 --reload

# Terminal 2: Celery worker (add `-P solo` on Windows)
celery -A app.workers.celery_app worker --loglevel=info -Q lexfind_documents
```

</details>

---

## Environment Variables

### Backend (`backend/.env`)

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | Required for LLM inference (`classifier`, `query_enhancement`, `retrieval_grader`, streaming answers) |
| `GROQ_MODEL` | Primary model (default: `openai/gpt-oss-120b`; helper nodes use `openai/gpt-oss-20b`) |
| `JWT_SECRET_KEY` | Required JWT signing secret (min 32 chars; startup rejects known placeholders) |
| `DATABASE_URL` | PostgreSQL connection string (local Compose default: `postgresql://postgres:postgres@localhost:5433/lexfind`) |
| `CELERY_BROKER_URL` | RabbitMQ AMQP URL (local default: `amqp://guest:guest@localhost:5672//`) |
| `CELERY_RESULT_BACKEND` | Celery result backend URL (`db+postgresql://...`) |
| `QDRANT_HOST` / `QDRANT_PORT` | Local Qdrant endpoint (`localhost` / `6333`) |
| `QDRANT_URL` / `QDRANT_API_KEY` | Optional remote/Qdrant Cloud URL (overrides host/port when set) |
| `QDRANT_COLLECTION` | Collection name (default: `legal_corpus_hybrid`) |
| `QDRANT_QUERY_TIMEOUT_SECONDS` | RRF timeout before dense fallback (default: `12`) |
| `REDIS_URL` | Optional Redis URL for rate limiting (falls back to in-memory limiter if unreachable) |
| `TAVILY_API_KEY` | Optional Tavily API key enabling web augmentation on recency-flagged queries |
| `USE_LOCAL_FILES` | `true` stores uploads on local disk; `false` uses Azure Blob Storage |
| `AZURE_STORAGE_CONNECTION_STRING` | Optional Azure Blob Storage connection string |

### Frontend (`frontend/.env`)

| Variable | Description |
|---|---|
| `VITE_API_BASE_URL` | Backend base URL (default in dev: `http://localhost:8000`) |

---

<<<<<<< HEAD
## Testing & Verification

Unit tests run via `pytest` in CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) using mocked DB/LLM/Qdrant clients (no external services required):

```bash
cd backend
python -m pytest tests/
```

To recompute all reported RAG evaluation metrics from the committed hit log without running Qdrant:

```bash
cd backend
python scripts/hybrid/analyze_eval_report.py
```

---

## Project Structure

```text
LexFind/
├── .github/workflows/ci.yml            # GitHub Actions pytest pipeline
├── docker-compose.yml                  # qdrant, db, rabbitmq, redis, migrate, api, celery_worker
├── backend/
│   ├── alembic/                        # Schema migrations (0001–0005)
│   ├── app/
│   │   ├── agents/                     # 14-node LangGraph state machine & nodes
│   │   ├── api/                        # Auth, sessions (SSE), documents, search, cases routers
│   │   ├── core/                       # Groq clients, Redis/memory rate limiter, exception handlers
│   │   ├── db/                         # SQLAlchemy models, CRUD repositories, sessions
│   │   ├── schemas/                    # Pydantic request/response schemas
│   │   ├── services/                   # Qdrant hybrid search, embeddings, PDF processing, storage
│   │   ├── workers/                    # Celery app & async PDF ingestion task
│   │   └── main.py                     # FastAPI app factory
│   ├── scripts/
│   │   ├── hybrid/                     # Hybrid collection setup, ingestor, eval & latency harnesses
│   │   ├── qdrant_ingestion/           # Section-aware chunker, metadata extractor, GPU embedder
│   │   └── faiss_ingestion/            # Historical FAISS prototype scripts
│   ├── tests/                          # Unit tests (classifier, graph, access control, search, config)
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   └── src/
│       ├── components/                 # Navigation, Footer, ProtectedRoute
│       ├── config/apiClient.js         # REST & SSE API wrappers
│       ├── context/AuthContext.jsx     # JWT auth state
│       └── pages/                      # Landing, Search, Assistant, Login
└── docs/                               # Technical documentation & eval reports
```

---

=======
>>>>>>> d6e1707f245a57f0ff2c4c2a95e4617bee3308bb
## Documentation

- [System Overview](docs/overview.md)
- [LangGraph Agent Architecture](docs/agent.md)
- [Database Schema & Vector Stores](docs/database.md)
- [End-to-End Data Flows](docs/data_flows.md)
- [API Reference](docs/api_reference.md)
- [RAG Search Evaluation & Methodology](docs/rag_metrics.md)
- [Setup & Installation](docs/setup_and_installation.md)
- [Local Demo Script](docs/demo_script.md)
