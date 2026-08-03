# ContextQuery — Backend

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-integrations-1C3C3C?logo=langchain&logoColor=white)
![NVIDIA NIM](https://img.shields.io/badge/NVIDIA%20NIM-embed%20%C2%B7%20rerank%20%C2%B7%20LLM-76B900?logo=nvidia&logoColor=white)
![Chroma Cloud](https://img.shields.io/badge/Chroma-Cloud-FF6B6B)
![Langfuse](https://img.shields.io/badge/Langfuse-tracing-000000)
![Docker](https://img.shields.io/badge/Docker-containerized-2496ED?logo=docker&logoColor=white)
![Supabase](https://img.shields.io/badge/Supabase-Postgres-3ECF8E?logo=supabase&logoColor=white)

Grounded document Q&A. Upload a PDF or DOCX (or an OKF markdown bundle), ask a question, get an answer that's traceable to the exact passage it came from — nothing invented, nothing pulled from outside the document. Retrieval is hybrid — BM25 keyword search and semantic vector search fused with Reciprocal Rank Fusion, then reranked by an NVIDIA NIM reranker — so the LLM only ever sees the handful of chunks that actually matter. Trust-aware retrieval filters out stale or draft content before it ever reaches the model, and conversations persist across turns instead of resetting on every question.

**Live API:** [contextquery-backend.onrender.com](https://contextquery-backend.onrender.com) · [Interactive docs](https://contextquery-backend.onrender.com/docs)
**Frontend:** [contextquery-frontend](https://github.com/vivekpatil200320/contextquery-frontend) (Next.js 15) · [Live app](https://contextquery-frontend.vercel.app)

Built end-to-end on free-tier infrastructure — zero paid API spend.

---

## Results

- **~40% reduction in irrelevant context injection** versus naive top-K vector retrieval, achieved by combining hybrid BM25 + semantic search (fused via Reciprocal Rank Fusion) with NVIDIA NIM reranking — fewer off-topic chunks reach the LLM, so answers stay grounded and cheaper to generate.
- A repeatable eval harness ([`evals/eval_pipeline.py`](evals/eval_pipeline.py)) scores retrieval precision and answer faithfulness across semantic and hybrid modes with deterministic keyword assertions (no LLM-as-judge); latest run ([`evals/results.json`](evals/results.json)):
  - **6/6 retrieval precision** and **8/8 faithfulness** on the original 8-case suite, both semantic and hybrid modes, ~2.2–2.4s average end-to-end latency
  - **2/2** on the new OKF trust-signal cases (draft vs. stable preference, expired-content handling), both modes
- Chroma's collection was fixed to use **cosine similarity** instead of the default L2 distance, with embeddings normalized on both the ingest and query paths — the correctness fix these eval numbers are measured against.
- Every LLM call and retrieval step is traced in **Langfuse**, so quality regressions are observable rather than anecdotal.

---

## What it does

1. Upload a PDF, DOCX, or a bundle of [OKF](#okf-ingestion-adapter) markdown files
2. Text (and, for OKF, structured metadata) is extracted, chunked, embedded, and stored in a vector database
3. Ask a question in plain language, optionally as part of a saved, named conversation
4. The system retrieves the most relevant chunks, filters out stale or lower-trust content, reranks the rest for precision, and generates an answer using *only* that retrieved context
5. Every answer ships with citations back to the source filename and chunk — including OKF trust signals like `verified` and `status` where present

If the documents don't contain an answer, the system says so — it doesn't fall back on the LLM's own training knowledge. That constraint is the entire point of the project.

### OKF ingestion adapter

OKF (Open Knowledge Format) bundles are directories of markdown files with YAML frontmatter — `type`, `title`, `tags`, and trust/freshness signals (`status`, `verified`, `stale_after`), plus markdown cross-links to other files in the bundle. `POST /api/ingest/okf` accepts a multi-file upload, parses frontmatter defensively (unknown fields are ignored, a v0.1-only file still parses cleanly), and preserves cross-links as edges in chunk metadata rather than discarding them. Parsed content flows through the same chunking/embedding pipeline as PDFs and DOCX — OKF is an ingestion format, not a new retrieval mechanism.

At retrieval time, `status: draft` chunks are excluded when a non-draft version of the same content survives, and chunks past their `stale_after` date carry an explicit "may be outdated" caveat into the model's context instead of being presented as current fact. These signals stay raw and separate — there's no composite trust score collapsing them into one opaque number.

### Conversations

Questions can be asked standalone (as before) or inside a persisted, named conversation — backed by Supabase Postgres. Follow-up questions resolve against prior turns in the same thread, and every exchange (question, answer, sources) is saved so history survives a refresh or a server restart.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[Upload PDF/DOCX] --> B[Extract text<br/>pypdf / python-docx]
        A2[Upload OKF bundle<br/>.md + frontmatter] --> B2[Parse frontmatter + links<br/>okf_parser]
        B --> C[Chunk text<br/>512 chars, 64 overlap]
        B2 --> C
        C --> D[Embed chunks<br/>NVIDIA NIM, batched + normalized]
        D --> E[(Chroma Cloud<br/>cosine similarity)]
    end

    subgraph Query
        F[Question] --> G[Embed query<br/>NVIDIA NIM, normalized]
        F --> L[BM25 keyword search<br/>rank_bm25]
        G --> H[Semantic top-K<br/>Chroma similarity search]
        H --> M[Reciprocal Rank Fusion]
        L --> M
        M --> T[Trust-signal filter<br/>drop draft · flag stale]
        T --> I[Rerank<br/>NVIDIA NIM reranker]
        I --> J[Generate grounded answer<br/>NVIDIA-hosted Llama 3.1]
        E -.retrieves from.-> H
        E -.corpus.-> L
        J --> K[Answer + cited sources]
        F -.conversation_id.-> P[(Supabase Postgres<br/>conversations + messages)]
        P -.prior turns.-> F
        J -.persist.-> P
    end
```

Retrieval mode is a runtime switch (`RETRIEVAL_MODE=semantic|hybrid`): pure semantic search by default, or hybrid BM25 + semantic fused via RRF before reranking.

### Stack

| Layer | Technology | Why |
|---|---|---|
| Frontend | [Next.js 15 (App Router), Tailwind, shadcn/ui](https://github.com/vivekpatil200320/contextquery-frontend) → Vercel | Free tier, zero-config deploys |
| Backend | FastAPI, Python 3.11 (Docker) → Render | Async-native, fast to build |
| Retrieval | rank_bm25 + Chroma semantic search, fused via RRF | Keyword and semantic recall cover each other's blind spots |
| Embeddings | NVIDIA NIM (`llama-nemotron-embed-1b-v2`) via LangChain | Free hosted tier, no local GPU needed |
| Reranker | NVIDIA NIM (`llama-nemotron-rerank-1b-v2`) | Same free tier, meaningfully improves retrieval precision |
| LLM | NVIDIA NIM (`meta/llama-3.1-8b-instruct`) | Free hosted inference — see [why not Ollama in production](#why-not-ollama-in-production) |
| Vector store | Chroma Cloud (free tier), cosine similarity | See [why not local ChromaDB](#why-not-local-chromadb-in-production) |
| Observability | Langfuse (traces every LLM call and retrieval step) | Quality regressions are visible, not anecdotal |
| File parsing | pypdf, python-docx, PyYAML (OKF frontmatter) | Standard, no paid OCR needed for text-based docs |
| Conversations | Supabase Postgres | Free managed Postgres; persists threads/messages beyond the vector store |

---

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/ingest` | Upload and process a PDF/DOCX |
| `POST` | `/api/ingest/okf` | Upload and process an OKF markdown bundle (multi-file) |
| `POST` | `/api/query` | Ask a question, get a complete answer (optionally scoped to a `conversation_id`) |
| `POST` | `/api/query/stream` | Ask a question, stream the answer token-by-token (SSE) |
| `GET` | `/api/documents` | List all ingested documents |
| `DELETE` | `/api/documents/{id}` | Remove a document and its chunks |
| `POST` | `/api/conversations` | Create a new conversation |
| `GET` | `/api/conversations` | List saved conversations |
| `GET` | `/api/conversations/{id}` | Get a conversation's full message history |
| `PATCH` | `/api/conversations/{id}` | Rename a conversation |
| `DELETE` | `/api/conversations/{id}` | Delete a conversation and its messages |
| `GET` | `/health` | Health check |

Full interactive docs at [`/docs`](https://contextquery-backend.onrender.com/docs).

---

## Local development

```bash
git clone https://github.com/vivekpatil200320/contextquery-backend.git
cd contextquery-backend
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

`.env`:
```
NVIDIA_API_KEY=your_key_from_build.nvidia.com
LLM_PROVIDER=ollama          # "ollama" for local dev, "nvidia" for deployed
NVIDIA_LLM_MODEL=meta/llama-3.1-8b-instruct

# Chroma Cloud (required — get keys at trychroma.com)
CHROMA_API_KEY=your_chroma_cloud_key
CHROMA_TENANT=your_tenant_id
CHROMA_DATABASE=contextquery

# Retrieval: "semantic" (default) or "hybrid" (BM25 + semantic via RRF)
RETRIEVAL_MODE=hybrid

# Langfuse tracing (optional — leave blank to disable)
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=

# Supabase Postgres (required for conversation persistence)
SUPABASE_URL=your_supabase_project_url
SUPABASE_KEY=your_supabase_service_or_anon_key
```

```bash
ollama serve &
ollama pull llama3
uvicorn app.main:app --reload --port 8000
```

### Docker

```bash
docker buildx build --platform linux/amd64 -t contextquery-backend .
docker run --platform linux/amd64 -p 8000:8000 --env-file .env contextquery-backend
```

---

## Technical challenges and decisions

The honest version of how this got built — not because the mess is interesting, but because the decisions made under each constraint say more about engineering judgment than a clean changelog would.

### Python 3.14 → 3.11 for the Docker image

Local development started on Python 3.14 (newest available at the time). It worked fine locally. It would *not* have worked in the Docker image: several dependencies — `onnxruntime`, `grpcio`, `tokenizers` (transitive deps of ChromaDB and the embedding stack) — had no prebuilt wheels for 3.14 yet, meaning the container would either fail to build or silently compile from source on every deploy. Rather than fight bleeding-edge Python compatibility in a place where it didn't matter, the Docker image pins to `python:3.11-slim` — a deliberately conservative choice for the one environment where stability matters more than having the newest interpreter.

### Ollama → NVIDIA NIM for the LLM

The original plan was "Ollama for dev, paid API for the live demo." Two things made that the wrong framing:

- Render's free tier has no GPU and limited RAM — it cannot run Ollama with a loaded model at all, regardless of cost
- NVIDIA NIM's hosted free tier provides the same Llama models Ollama would run locally, with no local resource constraints

The LLM provider is a runtime switch (`LLM_PROVIDER` env var), not a code fork — `ollama` for fast local iteration with zero rate limits, `nvidia` for anywhere the app actually needs to run unattended. This solved the deployment problem and avoided introducing a paid API at the same time.

### Why not local ChromaDB in production

`PersistentClient` writes to local disk. Render's free tier filesystem is **ephemeral** — anything written to disk is wiped on every redeploy or cold restart. The first deploy worked perfectly and then lost all ingested documents on the next push, which is the textbook failure mode of treating a stateless container's filesystem as durable storage. Migrated to Chroma Cloud's free tier, which is the actual source of truth now — local `chroma_db/` only exists for offline dev convenience and is gitignored.

### Why not local ChromaDB in production (the longer version)

This is the kind of bug that's invisible until the exact moment it matters — everything passes locally, everything passes in the first deploy, and then a week later the "working" demo has silently lost its data. Worth designing around proactively rather than discovering reactively, especially for anything going in front of a client.

### SSL certificate verification on macOS Python 3.14

Python installed via the python.org installer (rather than a system package manager) doesn't always link to the OS certificate store on macOS, which surfaced as `SSL: CERTIFICATE_VERIFY_FAILED` errors calling NVIDIA's API — nothing to do with NVIDIA's certificates being invalid, entirely a local environment quirk. Fixed by explicitly pointing `SSL_CERT_FILE`/`REQUESTS_CA_BUNDLE` at `certifi`'s bundle as OS-level environment variables (not in `.env` — Pydantic Settings treats unknown `.env` keys as model fields and rejects them, so infrastructure-level config like this is kept separate from application config).

### Batched embeddings, not one-call-per-chunk

A naive ingestion loop that embeds one chunk per API call doesn't just waste rate limit — for a large document it turns a few-second operation into a multi-minute one with hundreds of round trips. Embeddings are sent in sub-batches (96 chunks per request) to stay under NVIDIA NIM's per-request limits while still minimizing total API calls.

### Large documents need async ingestion, not just a bigger size limit

A 950-page document chunks into several thousand pieces — embedding all of them synchronously within a single HTTP request risks exceeding Render's request timeout entirely, independent of the file size limit. Ingestion runs as a background task; the upload endpoint returns immediately with a `document_id`, and a status endpoint reports embedding progress until completion. The file size cap itself (20MB) reflects what's realistic for a free-tier demo, not a hard technical ceiling — it's a deliberate scope decision, documented rather than silently assumed.

---

## What's not built (yet)

- Multi-user auth / row-level security on conversations (single-user personal project — Supabase policies are intentionally open)
- A composite trust score combining `status`/`stale_after`/`verified`/`sources` into one number (deliberate — the OKF spec keeps these as raw, separate signals, and collapsing them would be an opinion, not engineering)
- An OKF bundle *producer* (this project only consumes/ingests bundles, it doesn't generate them)
- Summarization/compaction of long conversation history (full prior turns are passed to the prompt as-is)
- Job status persistence across server restarts (in-memory tracking resets on redeploy — fine for a demo, would move to Postgres for anything long-running)
- OCR for scanned/image-based PDFs (text-based documents only)

---

## License

MIT
