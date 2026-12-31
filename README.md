# Enterprise Knowledge Assistant

An agentic Retrieval-Augmented Generation (RAG) platform for authorization-aware enterprise document intelligence, grounded question answering, structured field extraction, and Model Context Protocol (MCP) tool access.

**GitHub:** https://github.com/jayanth24-kj/enterprise-knowledge-assistant

---

## Project Overview & Problem Statement

Enterprise teams store critical operational, policy, and technical knowledge across long, multi-page documents where keyword search misses paraphrased questions and naive RAG pipelines fail silently through missing evidence, hallucinated answers, poor multi-chunk coverage, or cross-user data leaks.

**Enterprise Knowledge Assistant** addresses these challenges with a local-first retrieval stack, fail-closed document authorization, stateful LangGraph orchestration, and verifiable page-level provenance:

- **Retrieval and embeddings stay local** via ONNX Runtime (`sentence-transformers/all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L6-v2`) with persistent ChromaDB storage.
- **Authorization is enforced before scoring, reranking, and context expansion** using Microsoft Entra ID bearer tokens and fail-closed metadata checks.
- **Answers are grounded or refused**: responses include source identifiers and PDF page citations, and unsupported queries abstain rather than fabricating facts.
- **Structured extraction is evidence-backed**: fields support per-field retrieval, section-scoped neighbor expansion, deterministic and optional LLM-assisted extraction, missing-field reporting, and conflict detection.

---

## Key Features

- **Secure Document Ingestion**: Upload PDF (text-layer), TXT, and Markdown files (up to 25 MB by default) with SHA-256 content-based `document_id` deduplication, configurable chunking, upload progress polling, and deletion.
- **Hybrid Retrieval + Local Reranking**: Dense cosine similarity combined with IDF-weighted lexical matching, compound identifier heading boosts, normalized filename-token matching, and local ONNX cross-encoder reranking.
- **Exhaustive & Multi-Chunk Context Expansion**: Authorized neighbor expansion pulls contiguous continuation chunks across sections and pages for exhaustive list/control queries without crossing document or authorization boundaries.
- **Document-Scoped Retrieval & Extraction**: Optional `document_id` scoping restricts retrieval and extraction to an explicitly selected authorized document, including a compact-document fallback (`<= 10` chunks) for short documents such as resumes or memos.
- **Grounded RAG Q&A with Abstention**: LangGraph workflow generates cited answers (`[S1]`, `[S2]`, …) strictly from authorized passages and returns `insufficient_evidence` when evidence is absent or rejected.
- **Structured Extraction**: Explicit or consent-gated automatic schema extraction with field-level evidence, metadata-backed page numbers, duplicate evidence cleanup, missing-field tracking, and cross-document/same-document conflict detection.
- **MCP Integration**: Authenticated FastMCP Streamable HTTP endpoint mounted at `/mcp` exposing document search and structured extraction tools backed by shared authorization-enforced operations.
- **Modern React + Vite UI**: Microsoft Entra ID login (MSAL), document library management with upload progress tracking, semantic research view with inline citations and distinct score-type labels (`RERANKER SCORE`, `SIM`, `CONTINUATION`, `DOCUMENT SCOPE`, `EMBEDDING SIMILARITY`), and structured extraction view with per-request external-processing consent.
- **Explicit External Data Controls**: Server-level flags (`LLM_EXTERNAL_DATA_ENABLED`, `EXTRACTION_SCHEMA_EXTERNAL_DATA_ENABLED`) and per-request consent (`allow_external_processing`) gate transmission of passages or instructions to configured LLM providers.

---

## System Architecture

```mermaid
flowchart TB
    User["User (React + Vite UI / API Client / MCP Client)"]
    Entra["Microsoft Entra ID (Bearer JWT / MSAL)"]
    API["FastAPI Backend + Auth Middleware"]

    subgraph Ingestion["Document Ingestion Pipeline"]
        Loader["Validated Loaders (PDF, TXT, MD)"]
        Chunker["Semantic Chunker (1000 / 150 overlap)"]
        LocalEmb["Local ONNX Embeddings<br/>(all-MiniLM-L6-v2, 384-dim)"]
    end

    subgraph Storage["Persistent Storage"]
        Chroma["ChromaDB<br/>(enterprise_documents_minilm_l6_v2)"]
    end

    subgraph Retrieval["Authorization-Aware Retrieval"]
        Authz["Fail-Closed Document Authorization"]
        Hybrid["Hybrid Retrieval<br/>(Exact NumPy Cosine + IDF Lexical)"]
        Rerank["Local ONNX Cross-Encoder<br/>(ms-marco-MiniLM-L6-v2)"]
        Expand["Authorized Neighbor Expansion /<br/>Compact Doc Fallback (10 or fewer chunks)"]
    end

    subgraph Workflows["LangGraph Workflows & Tools"]
        DocWF["Parent Document Workflow<br/>(ask or extract)"]
        RagWF["RAG Workflow<br/>(Grounded Answer / Abstain)"]
        ExtWF["Extraction Workflow<br/>(Per-Field / Section-Scoped / Conflicts)"]
        MCP["FastMCP Server (/mcp)<br/>(search_authorized_documents,<br/>extract_structured_fields)"]
    end

    LLM["Configurable LLM Provider Chain<br/>(Primary: NVIDIA; Fallbacks: Groq, Gemini)<br/>Gated by Policy + Consent"]

    User -->|"MSAL Login"| Entra
    User -->|"HTTPS + Bearer Token"| API
    API -->|"Validate JWT"| Entra

    API -->|"POST /documents/upload"| Loader
    Loader --> Chunker --> LocalEmb --> Chroma

    API -->|"POST /retrieval/search, /ask, /extract"| DocWF
    API -->|"/mcp"| MCP
    MCP --> Authz

    DocWF --> RagWF
    DocWF --> ExtWF
    RagWF --> Authz
    ExtWF --> Authz

    Authz --> Chroma
    Chroma --> Hybrid --> Rerank --> Expand
    Expand --> RagWF
    Expand --> ExtWF

    RagWF -->|"If LLM_EXTERNAL_DATA_ENABLED"| LLM
    ExtWF -->|"Only with Policy + Request Consent"| LLM
```

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Backend** | Python 3.12, FastAPI, Uvicorn, Pydantic v2, pydantic-settings |
| **AI & Workflow Orchestration** | LangGraph, LangChain (`langchain`, `langchain-openai`, `langchain-community`), FastMCP (`mcp`) |
| **Vector Database** | ChromaDB (`>=0.6,<2.0`) |
| **Embeddings & Reranking (Local)** | ONNX Runtime, Hugging Face `tokenizers`, `huggingface-hub` — `sentence-transformers/all-MiniLM-L6-v2` (384-dim embeddings) and `cross-encoder/ms-marco-MiniLM-L6-v2` (reranker) |
| **LLM Providers (Configurable)** | NVIDIA NIM (primary in the current environment), Groq and Gemini fallbacks via OpenAI-compatible LangChain clients; optional Azure OpenAI config fields present |
| **Document Processing** | `pypdf` (text-layer PDFs), UTF-8 TXT and Markdown loaders |
| **Frontend** | React 19, Vite 7, Tailwind CSS 4, Axios, Lucide React, `@azure/msal-browser`, `@azure/msal-react` |
| **Authentication** | Microsoft Entra ID JWT validation (`PyJWT[crypto]`, `httpx`), MSAL (`sessionStorage` cache) |
| **Containerization** | Docker (`python:3.12-slim`, non-root `app` user), Docker Compose |
| **Testing & Quality** | Pytest, pytest-asyncio, Ruff, Vite production build |

---

## Document Ingestion & Indexing Pipeline

Implemented in `app/ingestion/loader.py`, `app/ingestion/chunker.py`, `app/ingestion/security.py`, and `app/services/ingestion_service.py`:

1. **Upload Validation**: Enforces allowed extensions (`.pdf`, `.txt`, `.md`, `.markdown`), non-empty content, max upload size (`MAX_UPLOAD_SIZE_MB`, default `25 MB`), and PDF safety limits (`PDF_MAX_PAGES`, `PDF_MAX_PAGE_CHARS`, `PDF_MAX_EXTRACTED_CHARS`).
2. **Security Metadata Assignment**: Attaches explicit `DocumentSecurityMetadata` (classification: `public`, `internal`, `confidential`, or `restricted`; `owner_id` from the authenticated principal; optional `department`; `access_policy_configured=True`). Client-supplied roles are not trusted; role grants are reserved for trusted workflows.
3. **Incremental Extraction & Hashing**: Computes a SHA-256 `document_id` from file bytes and extracts PDF pages individually to preserve `page_number` metadata.
4. **Chunking**: Splits text using `CHUNK_SIZE` (default `1000`) and `CHUNK_OVERLAP` (default `150`), recording `chunk_index` and stable chunk IDs.
5. **Local Embedding & Batched Persistence**: Generates 384-dimensional embeddings locally via ONNX and writes batches (`INGESTION_BATCH_SIZE`, default `64`) to ChromaDB. Re-uploading identical file bytes reuses the same `document_id` without duplicating chunk counts.
6. **Cancellation & Progress Tracking**: Supports disconnect cancellation and owner-scoped upload progress polling via `GET /documents/upload-progress/{upload_id}`.

---

## RAG Retrieval & Answer-Generation Workflow

Implemented in `app/workflows/document_workflow.py`, `app/workflows/rag_workflow.py`, and `app/services/rag_service.py`:

```mermaid
flowchart TD
    Q["User Query<br/>(optional document_id)"] --> V["validate_query"]
    V --> R["retrieve_authorized_documents<br/>(LangChain tool wrapper)"]
    R -->|"Hits found and exhaustive query"| E["expand_authorized_neighbors<br/>(contiguous authorized chunks)"]
    R -->|"No hits and compact doc (10 or fewer chunks)"| C["get_authorized_document_chunks"]
    R -->|"No evidence"| A["abstain_without_evidence<br/>(status: insufficient_evidence)"]
    E --> G["prepare_grounded_answer<br/>(LLM with S1..Sn citations)"]
    C --> G
    R -->|"Normal hits"| G
    G -->|"Insufficient evidence marker"| A
    G -->|"Grounded answer"| O["status: answered<br/>answer + sources + page_number"]
```

- **Strict Evidence Grounding**: Source IDs (`[S1]`, `[S2]`, …), document IDs, filenames, chunk IDs, and PDF page numbers are injected by `generate_grounded_answer`—the model cannot invent source metadata.
- **Dual-Layer Abstention**: Returns `insufficient_evidence` either when retrieval returns zero authorized passages or when the LLM outputs the sentinel `[[INSUFFICIENT_EVIDENCE]]`.
- **Transparent Scoring**: Every returned source includes `score_type` (`reranker_logit`, `cosine`, `context_continuation`, or `document_scope`) and `cosine_similarity` when available so reranker logits are never mislabeled as similarity percentages.

---

## Hybrid Retrieval, Local ONNX Embeddings & Cross-Encoder Reranking

Implemented in `app/retrieval/chroma_store.py`, `app/embeddings/local_onnx.py`, `app/retrieval/local_reranker.py`, and `app/core/text_normalization.py`:

- **Local ONNX Embeddings**: Uses `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) in collection `enterprise_documents_minilm_l6_v2` by default.
- **Fail-Closed Pre-Filtering**: Authorization filters are applied before dense/lexical scoring and before passing any passage to the reranker.
- **Exact-Hybrid Candidate Selection (`51–5,000` chunks)**: Computes exact NumPy cosine similarities (rejecting boolean, non-finite, or malformed vectors) alongside IDF-weighted lexical scoring, shared morphological stemming (`app/core/text_normalization.py`), standalone compound-identifier matching (e.g., `AC-2`, `POL-7`), heading-anchor boosting, and normalized filename-token matching (`_GENERIC_FILENAME_TERMS` prevents generic words like `file` or `document` from elevating unrelated documents).
- **Large Collection Fallback (`> 5,000` chunks)**: Falls back to ChromaDB's filtered HNSW `collection.query(...)` path.
- **Local ONNX Cross-Encoder Reranking**: When `LOCAL_RERANKER_ENABLED=true`, scores authorized candidates using `cross-encoder/ms-marco-MiniLM-L6-v2` with a sanitized filename prefix (`Document: <normalized name>\n`) applied only for scoring—stored text and returned evidence remain unmodified. Passages below `LOCAL_RERANKER_SCORE_THRESHOLD` are filtered out.

---

## LangGraph Structured Extraction Workflow

Implemented in `app/workflows/extraction_workflow.py`, `app/tools/document_tools.py`, `app/services/structured_extraction.py`, `app/services/extraction_schema_generator.py`, and `app/services/llm_extraction.py`:

1. **Schema Source**:
   - **Explicit schema**: Caller passes typed `fields` (`text`, `date`, `time`, `number`, `currency`, `email`, `phone`, optional `description` and up to 10 `aliases`).
   - **Automatic schema**: If `fields` is omitted, the extraction instruction is sent to the configured LLM to derive fields—only when **both** `allow_external_processing=true` **and** `EXTRACTION_SCHEMA_EXTERNAL_DATA_ENABLED=true`.
2. **Document Access Validation**: When `document_id` is supplied, access is validated upfront before any retrieval or LLM call.
3. **Retrieval Strategy**:
   - **Section-scoped expansion**: If the instruction names a compound section identifier, searches heading anchors (respecting `document_id` when provided) and expands contiguous authorized continuation chunks without admitting unrelated pages or foreign documents.
   - **Per-field retrieval**: Otherwise constructs a focused, deduplicated query per field via `build_retrieval_query` (preserving compound ID hyphens like `AC-2`).
   - **Compact-document fallback**: For an explicitly scoped document where per-field retrieval returns no hits, lazily loads authorized chunks only if the document contains `<= 10` chunks.
4. **Extraction & Validation**:
   - Runs deterministic extraction (outline/nested list parsing, duration/numeric/date/time/currency/email/phone matching, URL/DOI masking so DOIs like `10.6028` are never treated as page numbers, and metadata-backed `page_number` attribution).
   - Optionally runs LLM-assisted extraction per field when `allow_external_processing=true` and `LLM_EXTERNAL_DATA_ENABLED=true`; candidate values are validated against retrieved evidence text and field type.
   - Suppresses subsumed deterministic sentences/bare numbers only via same-sentence, word-bounded checks so genuine conflicts (e.g., `APAC` vs `AP`, `7 years` vs `17 years`, `7 years` vs `7 days`) are preserved.
5. **Result Reporting**: Returns `status` (`complete`, `partial`, `conflict`, `not_found`), `fields_count`, `fields_found`, `conflicting_fields_count`, `missing_fields_count`, `results_count`, per-field evidence with page provenance, and duplicate-evidence removal counts.

---

## MCP Integration & Available Tools

Implemented in `app/tools/mcp_server.py` and mounted as a stateless Streamable HTTP FastMCP endpoint at `/mcp` inside `app/main.py`. Every MCP request must carry a valid Entra ID bearer token, and tool handlers resolve the authenticated principal directly from the original HTTP request context.

| Tool Name | Required Args | Optional Args | Description |
|---|---|---|---|
| `search_authorized_documents` | `query` | `top_k` (default `5`) | Semantically searches enterprise documents accessible to the authenticated caller and returns authorized passages with source metadata. |
| `extract_structured_fields` | `query`, `fields` | `top_k` (default `5`), `allow_external_processing` (default `false`) | Extracts named typed fields from authorized document passages. External LLM processing requires both `allow_external_processing=true` and server approval (`LLM_EXTERNAL_DATA_ENABLED=true`). |

> **Note:** Document-scoped filtering (`document_id`) is currently implemented on the REST endpoints (`/retrieval/search`, `/retrieval/ask`, `/retrieval/extract`), workflows, and shared `app/tools/document_tools.py` helpers. The MCP tool schemas do not yet expose `document_id`.

---

## Microsoft Entra ID Authentication & Document-Level Authorization

Implemented in `app/main.py`, `app/security/entra.py`, and `app/security/authorization.py`:

- **Middleware Enforcement**: All `/documents`, `/retrieval`, and `/mcp` paths (excluding CORS `OPTIONS` preflight) require `Authorization: Bearer <token>`. Missing or invalid tokens return `HTTP 401`; unconfigured Entra settings or unavailable JWKS validation return `HTTP 503` (fail-closed).
- **JWT Validation**: `EntraTokenValidator` validates token signatures, issuer, audience, expiry, and required scope (`ENTRA_REQUIRED_SCOPE`, default `access_as_user`).
- **Frontend Auth**: React app uses `@azure/msal-react` and `@azure/msal-browser` with `sessionStorage` token caching (`storeAuthStateInCookie: false`) and a 15-minute inactivity sign-out timer.
- **Document-Level Authorization**: `authorize_document` enforces fail-closed access checks using document metadata (`access_policy_configured`, `classification`, `owner_id`, and hashed `allowed_role_*` flags). Missing or malformed metadata denies access.
- **Response Sanitization**: `serialize_result` strips security policy metadata (`owner_id`, `allowed_roles`, etc.) from API and MCP responses.
- **Document Isolation**: Requesting an unauthorized `document_id` returns `HTTP 403`; requesting a nonexistent `document_id` returns `HTTP 404`.

---

## Supported Document Formats & Current Limitations

### Supported Formats
- **PDF** (`.pdf`) with an embedded text layer
- **Plain Text** (`.txt`, UTF-8)
- **Markdown** (`.md`, `.markdown`, UTF-8)

### Current Limitations
- **No OCR support**: Scanned or image-only PDFs contain no extractable text and are rejected with `DocumentLoadError`.
- **No dedicated table-layout extraction**: Tables are read as plain extracted text via `pypdf` or Markdown source text.
- **Large-collection hybrid ceiling**: Above `5,000` chunks, retrieval falls back from exact NumPy cosine+lexical scoring to ChromaDB's filtered HNSW `collection.query(...)` path.
- **Short global meta-questions**: Very broad cross-document queries such as *"What is the candidate's name in the uploaded resume?"* can score below the global cross-encoder threshold (`-5.0`); use explicit `document_id` scoping for document-level questions.
- **MCP `document_id` parity**: MCP tools currently perform global authorized search/extraction and do not expose `document_id`.
- **Single live LLM provider in current environment**: Only `NVIDIA_API_KEY` is configured in the active environment; Groq/Gemini fallback keys are supported in code but unset.
- **Frontend tests**: No JavaScript unit/component test runner (e.g., Vitest/Jest) is configured; frontend verification uses `vite build`.

---

## API Endpoints

All `/documents`, `/retrieval`, and `/mcp` endpoints require a valid Microsoft Entra ID Bearer token.

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/` | No | Basic application status and version. |
| `GET` | `/health` | No | Service health check (`status`, `application`, `environment`, `version`). |
| `POST` | `/documents/upload` | Yes | Multipart upload (`file`, `classification`, optional `department`, optional `upload_id`) for ingestion and indexing (`201 Created`). |
| `GET` | `/documents/upload-progress/{upload_id}` | Yes | Owner-scoped ingestion stage and chunk progress polling. |
| `GET` | `/documents` | Yes | Lists documents authorized for the authenticated principal (powers Library and retrieval/extraction document selectors). |
| `DELETE` | `/documents/{document_id}` | Yes | Deletes an authorized document's indexed chunks from ChromaDB. |
| `POST` | `/retrieval/search` | Yes | Authorization-aware semantic/hybrid search (`query`, optional `top_k`, optional `document_id`). |
| `POST` | `/retrieval/ask` | Yes | Grounded RAG question answering with source citations and abstention (`query`, optional `top_k`, optional `document_id`). Requires `LLM_EXTERNAL_DATA_ENABLED=true`. |
| `POST` | `/retrieval/extract` | Yes | Structured extraction with explicit or consent-gated automatic schema (`query`, optional `fields`, `top_k`, `allow_external_processing`, optional `document_id`). |
| `POST` | `/mcp` | Yes | FastMCP Streamable HTTP endpoint exposing `search_authorized_documents` and `extract_structured_fields`. |

---

## Project Directory Structure

```text
enterprise-knowledge-assistant/
├── app/
│   ├── api/
│   │   └── routes/
│   │       ├── documents.py              # Upload, progress, list, delete routes
│   │       ├── extraction.py             # POST /retrieval/extract
│   │       ├── health.py                 # GET /health
│   │       └── retrieval.py              # POST /retrieval/search, /retrieval/ask
│   ├── core/
│   │   ├── config.py                     # Pydantic settings (env vars & defaults)
│   │   ├── logging.py                    # Structured logging configuration
│   │   └── text_normalization.py         # Shared stemming, identifiers & stopword helpers
│   ├── embeddings/
│   │   ├── factory.py                    # Embedding provider runtime factory
│   │   ├── local_onnx.py                 # Local ONNX MiniLM-L6-v2 embeddings
│   │   └── nvidia.py                     # Optional NVIDIA embeddings client
│   ├── evaluation/
│   │   ├── ask_benchmark.py              # End-to-end ask evaluation helper
│   │   ├── benchmark.py                  # Retrieval & authorization benchmark runner
│   │   └── metrics.py                    # Recall@k, Precision@k, MRR, NDCG@k
│   ├── ingestion/
│   │   ├── chunker.py                    # Overlap-preserving text chunker
│   │   ├── loader.py                     # Validated PDF, TXT, Markdown loaders
│   │   └── security.py                   # Classification & DocumentSecurityMetadata
│   ├── llm/
│   │   └── provider.py                   # Configurable NVIDIA / Groq / Gemini chat factory
│   ├── retrieval/
│   │   ├── chroma_store.py               # ChromaDB store, exact-hybrid search, neighbor expansion
│   │   └── local_reranker.py             # Local ONNX ms-marco-MiniLM-L6-v2 reranker
│   ├── schemas/
│   │   └── extraction.py                 # ExtractionField & ExtractionRequest schemas
│   ├── security/
│   │   ├── authorization.py              # Fail-closed document access evaluator
│   │   └── entra.py                      # Microsoft Entra ID JWT validator
│   ├── services/
│   │   ├── extraction_schema_generator.py # Consent-gated automatic schema generation
│   │   ├── ingestion_service.py          # Ingestion orchestration service
│   │   ├── llm_extraction.py             # Evidence-validated LLM field extraction
│   │   ├── rag_service.py                # Grounded answer generation & citation mapping
│   │   └── structured_extraction.py      # Deterministic extraction, outline parser & conflict detection
│   ├── tools/
│   │   ├── document_tools.py             # Shared authorized search & extraction logic
│   │   ├── langchain_tools.py            # LangChain tool wrappers for workflows
│   │   └── mcp_server.py                 # FastMCP server definition
│   ├── workflows/
│   │   ├── document_workflow.py          # Parent LangGraph router (ask | extract)
│   │   ├── extraction_workflow.py        # Structured extraction LangGraph workflow
│   │   └── rag_workflow.py               # Grounded RAG LangGraph workflow
│   └── main.py                           # FastAPI app, auth middleware, CORS & /mcp mount
├── evaluation/
│   ├── benchmark_cases.example.json      # Example benchmark schema
│   └── benchmark_cases.json              # 18-case retrieval benchmark (13 answerable, 5 unanswerable)
├── frontend/
│   ├── .env.example                      # Frontend environment template
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx                       # Research, Extraction & Document Library UI
│       ├── index.css                     # Application styles
│       ├── main.jsx                      # MSAL provider & React root
│       └── lib/
│           ├── api.js                    # Axios API client & error formatting
│           └── auth.js                   # MSAL configuration & token acquisition
├── tests/
│   ├── integration/                      # Auth, documents, health, ingestion, MCP & retrieval API tests
│   └── unit/                             # Unit tests across retrieval, security, extraction & workflows
├── compose.yaml                          # Docker Compose service & persistent volumes
├── Dockerfile                            # Production container (python:3.12-slim, non-root user)
├── generate_long_test_pdf.py             # Utility for generating synthetic multi-page test PDFs
├── pyproject.toml                        # Ruff & pytest configuration
├── pytest.ini                            # Active pytest settings
├── requirements.txt                      # Full development & test dependencies
└── requirements-prod.txt                 # Minimal production runtime dependencies
```

---

## Local Installation & Setup

### Prerequisites
- Python **3.12**
- Node.js & npm (for the React + Vite frontend)
- Microsoft Entra ID app registrations (API + SPA frontend) for authenticated use
- An LLM API key (e.g., `NVIDIA_API_KEY`) only if enabling answer generation, automatic schema generation, or LLM-assisted extraction

### 1. Backend Setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` with your Entra ID identifiers, embedding/reranker settings, and LLM provider keys (see [Environment Configuration](#environment-configuration)). Start the backend:

```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Frontend Setup

```powershell
Set-Location frontend
Copy-Item .env.example .env
npm install
npm run dev -- --host localhost --port 5173
```

Open `http://localhost:5173` in a browser. The API runs at `http://127.0.0.1:8000` (health check: `GET http://127.0.0.1:8000/health`).

> On Windows PowerShell systems where script execution policies restrict `npm.ps1`, use `npm.cmd` instead of `npm`.

---

## Environment Configuration

All backend variables are defined in `app/core/config.py` (loaded from `.env`, case-insensitive). Never commit `.env`, API keys, or tokens.

### Core & API
| Variable | Default | Description |
|---|---|---|
| `APP_NAME` | `Enterprise Knowledge Assistant` | Display name in API responses. |
| `APP_ENV` | `development` | `development`, `testing`, or `production`. |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL`. |
| `API_HOST` | `127.0.0.1` | Bind host (`0.0.0.0` in Docker). |
| `API_PORT` | `8000` | API port. |
| `CORS_ORIGINS` | `http://localhost:5173` | Comma-separated allowed browser origins. |

### Microsoft Entra ID Authentication
| Variable | Default | Description |
|---|---|---|
| `ENTRA_TENANT_ID` | *(unset)* | Entra ID directory (tenant) ID. |
| `ENTRA_API_CLIENT_ID` | *(unset)* | Backend API app registration client ID (audience). |
| `ENTRA_FRONTEND_CLIENT_ID` | *(unset)* | Frontend SPA app registration client ID. |
| `ENTRA_REQUIRED_SCOPE` | `access_as_user` | Required delegated API scope. |

### Embeddings, Vector Store & Reranking
| Variable | Default | Description |
|---|---|---|
| `EMBEDDING_PROVIDER` | `local_onnx` | `local_onnx` (recommended) or `nvidia`. |
| `EMBEDDING_EXTERNAL_DATA_ENABLED` | `false` | Must be `true` to allow remote `nvidia` embeddings. |
| `LOCAL_EMBEDDING_MODEL_REPO` | `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face ONNX embedding model repo. |
| `LOCAL_EMBEDDING_MAX_LENGTH` | `256` | Max embedding tokenizer sequence length. |
| `LOCAL_CHROMA_COLLECTION_NAME` | `enterprise_documents_minilm_l6_v2` | Active ChromaDB collection for local ONNX embeddings. |
| `CHROMA_PERSIST_DIRECTORY` | `./data/chroma` | Persistent ChromaDB directory (`/app/data/chroma` in Docker). |
| `CHROMA_COLLECTION_NAME` | `enterprise_documents` | Collection name used for non-local embedding runtime. |
| `EMBEDDING_MODEL` | `nvidia/nemotron-3.5-embed-1b` | Remote embedding model name when `EMBEDDING_PROVIDER=nvidia`. |
| `EMBEDDING_DIMENSION` | `2048` | Expected remote embedding dimension (`384` is enforced for `local_onnx`). |
| `EMBEDDING_TIMEOUT_SECONDS` | `45` | Timeout for remote embedding requests. |
| `EMBEDDING_BATCH_SIZE` | `16` | Batch size for embedding requests. |
| `EMBEDDING_MAX_RETRIES` | `2` | Retry count for transient remote embedding errors. |
| `LOCAL_RERANKER_ENABLED` | `false` | Set `true` to enable local ONNX cross-encoder reranking. |
| `LOCAL_RERANKER_MODEL_REPO` | `cross-encoder/ms-marco-MiniLM-L6-v2` | Cross-encoder ONNX model repository. |
| `LOCAL_RERANKER_MAX_LENGTH` | `256` | Max reranker tokenizer length. |
| `LOCAL_RERANKER_BATCH_SIZE` | `8` | Reranker inference batch size. |
| `LOCAL_RERANKER_SCORE_THRESHOLD` | `0.0` | Minimum reranker logit score (e.g., `-5.0` in tuned deployments). |
| `LOCAL_RERANKER_MIN_RELEVANCE_SCORE` | `0.30` | Minimum cosine candidate score before reranking. |

### Document Processing & Retrieval
| Variable | Default | Description |
|---|---|---|
| `MAX_UPLOAD_SIZE_MB` | `25` | Maximum upload file size (1–100 MB). |
| `CHUNK_SIZE` | `1000` | Target chunk character length. |
| `CHUNK_OVERLAP` | `150` | Overlap between consecutive chunks (must be `< CHUNK_SIZE`). |
| `INGESTION_BATCH_SIZE` | `64` | ChromaDB persistence batch size. |
| `RETRIEVAL_TOP_K` | `5` | Default maximum results per query (1–20). |
| `RELEVANCE_THRESHOLD` | `0.40` | Minimum cosine similarity threshold for retrieval. |
| `PDF_MAX_PAGES` | `500` | Maximum PDF pages permitted per upload. |
| `PDF_MAX_PAGE_CHARS` | `250000` | Maximum extracted characters per PDF page. |
| `PDF_MAX_EXTRACTED_CHARS` | `5000000` | Maximum total extracted characters per PDF. |

### LLM Provider Chain & Consent Flags
| Variable | Default | Description |
|---|---|---|
| `LLM_PRIMARY_PROVIDER` | `nvidia` | Primary provider: `nvidia`, `groq`, or `gemini`. |
| `LLM_FALLBACK_PROVIDERS` | `groq,gemini` | Comma-separated fallback order. |
| `LLM_TEMPERATURE` | `0.1` | Generation temperature. |
| `LLM_TIMEOUT_SECONDS` | `45` | Per-call LLM request timeout. |
| `LLM_EXTERNAL_DATA_ENABLED` | `false` | Server-side gate allowing authorized passages to be sent to the LLM for `/retrieval/ask` and LLM-assisted `/retrieval/extract`. |
| `EXTRACTION_SCHEMA_EXTERNAL_DATA_ENABLED` | `false` | Server-side gate allowing extraction instructions to be sent to the LLM for automatic schema generation. |
| `NVIDIA_API_KEY` / `NVIDIA_BASE_URL` / `NVIDIA_MODEL` | *(unset)* / `https://integrate.api.nvidia.com/v1` / *(unset)* | Primary NVIDIA NIM configuration. |
| `GROQ_API_KEY` / `GROQ_BASE_URL` / `GROQ_MODEL` | *(unset)* / `https://api.groq.com/openai/v1` / *(unset)* | Fallback Groq configuration. |
| `GEMINI_API_KEY` / `GEMINI_BASE_URL` / `GEMINI_MODEL` | *(unset)* / `https://generativelanguage.googleapis.com/v1beta/openai/` / *(unset)* | Fallback Gemini configuration. |
| `AZURE_OPENAI_ENDPOINT` / `AZURE_OPENAI_API_KEY` / `AZURE_OPENAI_API_VERSION` / `AZURE_OPENAI_CHAT_DEPLOYMENT` / `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | *(unset)* | Optional Azure OpenAI compatibility settings present in `Settings`. |

### Frontend (`frontend/.env.example`)
| Variable | Example | Description |
|---|---|---|
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` | FastAPI base URL. |
| `VITE_ENTRA_TENANT_ID` | `YOUR_TENANT_ID` | Entra ID tenant ID. |
| `VITE_ENTRA_CLIENT_ID` | `YOUR_FRONTEND_CLIENT_ID` | SPA client ID. |
| `VITE_ENTRA_API_CLIENT_ID` | `YOUR_API_CLIENT_ID` | Backend API client ID used to build `api://<id>/access_as_user`. |
| `VITE_ENTRA_REDIRECT_URI` | `http://localhost:5173` | MSAL redirect URI. |

---

## Docker Deployment

The repository includes `Dockerfile` (non-root `app` user on `python:3.12-slim`, minimal `requirements-prod.txt`, built-in `/health` check) and `compose.yaml` with named persistent volumes for ChromaDB (`chroma_data` → `/app/data/chroma`) and Hugging Face ONNX caches (`huggingface_cache` → `/home/app/.cache/huggingface`).

```powershell
# Build and start the API container in the background
docker compose up -d --build

# Check container status and health
docker compose ps
docker inspect --format "{{.State.Health.Status}}" enterprise-knowledge-assistant-api

# Verify API health endpoint
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
```

---

## Testing & Evaluation

### Automated Tests & Code Quality

```powershell
# Full unit and integration test suite
.\.venv\Scripts\python.exe -m pytest

# Lint check
.\.venv\Scripts\ruff.exe check app tests

# Frontend production build
npm.cmd --prefix frontend run build
```

### Retrieval & Authorization Benchmark

`app/evaluation/benchmark.py` evaluates `evaluation/benchmark_cases.json` (13 answerable + 5 unanswerable cases) and verifies authorization isolation using an unprivileged synthetic identity:

```powershell
$env:RAG_EVAL_USER_ID = "<authorized-owner-user-id>"
$env:RAG_EVAL_DATASET = "evaluation/benchmark_cases.json"
.\.venv\Scripts\python.exe -m app.evaluation.benchmark
```

---

## Verified Project Results

Results from the final end-to-end acceptance run against the local Docker deployment (`enterprise-knowledge-assistant-api`, `2,486` persistent ChromaDB chunks across PDFs including a 100-page handbook and NIST SP 800-53 Rev. 5):

| Validation Check | Result |
|---|---|
| **Automated test suite (`pytest`)** | **505 / 505 passed** |
| **Linting (`ruff check app tests`)** | **Passed** |
| **Frontend production build (`vite build`)** | **Passed** |
| **Live RAG benchmark (`evaluation/benchmark_cases.json`)** | **18 / 18 passed** (13 / 13 answerable, 5 / 5 unsupported abstained) |
| **Document-scoped NIST AC-2 structured extraction** | **15 / 15 fields found**, **0 conflicts**, **page 46 attribution** (local deterministic mode) |
| **Docker API health & ChromaDB persistence** | **Healthy**; **2,486 persistent indexed chunks** retained across restarts |
| **Unauthorized access enforcement** | **Passed** — unauthenticated requests return `HTTP 401` on `/documents`, `/retrieval/*`, and `/mcp`; cross-user global search returns `0` hits; scoped search and extraction raise `DocumentAccessDeniedError` (`HTTP 403` via API) |

---

## Future Improvements

The following capabilities are **not yet implemented** and represent planned enhancements:

- **OCR pipeline** for scanned / image-only PDFs.
- **Dedicated table-layout parser** for complex multi-column and nested financial/policy tables.
- **`document_id` parameter parity in MCP tools** (`search_authorized_documents` and `extract_structured_fields`).
- **Scalable exact-hybrid retrieval beyond `5,000` chunks** (avoiding fallback to filtered HNSW recall limitations) plus embedding/stemming caching.
- **Multi-fact query decomposition** for single-prompt cross-page synthesis in `/retrieval/ask`.
- **Frontend automated testing** (unit/component tests with Vitest and end-to-end browser coverage).
- **Trusted administrative role-assignment workflow** for managing group/role-based document sharing.
- **Live multi-provider LLM fallback hardening** with secondary provider keys configured.
