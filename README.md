# ContextQuery — Backend

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-integrations-1C3C3C?logo=langchain&logoColor=white)
![NVIDIA NIM](https://img.shields.io/badge/NVIDIA%20NIM-embed%20%C2%B7%20rerank%20%C2%B7%20LLM-76B900?logo=nvidia&logoColor=white)
![Chroma Cloud](https://img.shields.io/badge/Chroma-Cloud-FF6B6B)
![Supabase](https://img.shields.io/badge/Supabase-Postgres-3ECF8E?logo=supabase&logoColor=white)
![Langfuse](https://img.shields.io/badge/Langfuse-tracing-000000)
![Docker](https://img.shields.io/badge/Docker-containerized-2496ED?logo=docker&logoColor=white)

Grounded document Q&A. Upload a PDF, a DOCX, or a structured OKF markdown bundle; ask a question; get an answer that's traceable to the exact passage it came from — nothing invented, nothing pulled from outside the ingested documents, and nothing served without regard for whether it's still trustworthy.

Retrieval is hybrid — BM25 keyword search and semantic vector search fused with Reciprocal Rank Fusion, filtered against document trust/freshness signals, then reranked by an NVIDIA NIM cross-encoder — so the LLM only ever sees the handful of chunks that actually matter and can actually be trusted. Questions can be asked standalone or inside a named, persisted conversation that remembers prior turns.

**Live API:** [contextquery-backend.onrender.com](https://contextquery-backend.onrender.com) · [Interactive docs](https://contextquery-backend.onrender.com/docs)
**Frontend:** [contextquery-frontend](https://github.com/vivekpatil200320/contextquery-frontend) (Next.js) · [Live app](https://contextquery-frontend.vercel.app)

Built end-to-end on free-tier infrastructure — zero paid API spend.

---

## Contents

- [Results](#results)
- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Every module, explained](#every-module-explained)
- [Data model](#data-model)
- [API reference](#api-reference)
- [Evaluation methodology](#evaluation-methodology)
- [Local development](#local-development)
- [Technical challenges and decisions](#technical-challenges-and-decisions)
- [What's not built (yet)](#whats-not-built-yet)

---

## Results

- **~40% reduction in irrelevant context injection** versus naive top-K vector retrieval, achieved by combining hybrid BM25 + semantic search (fused via Reciprocal Rank Fusion) with NVIDIA NIM reranking — fewer off-topic chunks reach the LLM, so answers stay grounded and cheaper to generate.
- A repeatable eval harness ([`evals/eval_pipeline.py`](evals/eval_pipeline.py)) scores retrieval precision and answer faithfulness with deterministic keyword assertions — no LLM-as-judge, so the scoring itself can't drift or hallucinate. Latest run ([`evals/results.json`](evals/results.json)):
  - **6/6 retrieval precision** and **8/8 faithfulness**, both semantic and hybrid modes, on the original 8-case suite — ~2.2–2.4s average end-to-end latency
  - **2/2** on the new OKF trust-signal cases (draft-vs-stable preference, expired-content caveat), both modes
- Chroma's collection was fixed to use **cosine similarity** instead of the default squared-L2 distance, with embeddings L2-normalized on both the ingest and query paths — the correctness fix these numbers are measured against (see [Technical challenges](#technical-challenges-and-decisions)).
- Every LLM call and retrieval step is traced in **Langfuse**, so quality regressions are observable rather than anecdotal.

---

## What it does

1. **Ingest** a PDF, DOCX, or a bundle of OKF markdown files (`POST /api/ingest` or `POST /api/ingest/okf`)
2. Text — and for OKF, structured frontmatter metadata and cross-links — is extracted, chunked, embedded, and stored in Chroma
3. **Ask** a question in plain language (`POST /api/query` or the streaming `POST /api/query/stream`), standalone or inside a saved, named conversation
4. The system retrieves candidate chunks via hybrid search, **filters out stale or lower-trust content**, reranks what's left for precision, and generates an answer using *only* that retrieved context
5. Every answer ships with **citations** back to the source filename and chunk — including OKF trust signals (`verified`, `status`) where the source carries them

If the documents don't contain an answer, the system says so — it doesn't fall back on the LLM's own training knowledge. That constraint is the entire point of the project.

### OKF ingestion adapter

OKF (Open Knowledge Format) bundles are directories of markdown files with YAML frontmatter carrying structured fields — base (`type`, `title`, `description`, `resource`, `tags`, `timestamp`) and optional freshness/trust extensions (`status`, `verified`, `stale_after`, `sources`, `generated`) — plus markdown cross-links to other files in the bundle.

`POST /api/ingest/okf` accepts a multi-file upload (one request = one bundle). [`app/services/okf_parser.py`](app/services/okf_parser.py) splits frontmatter from body via a regex + `yaml.safe_load`, and parses **defensively by design**: every field is optional, unknown fields are silently ignored, and malformed frontmatter degrades to "treat the whole file as plain body text" rather than raising. A v0.1-only bundle and a bundle using every v0.2 field both ingest cleanly through the identical code path. Cross-links (`[label](/path/to/file.md)`) are extracted and preserved as edges in chunk metadata (`okf_links`, JSON-encoded) rather than thrown away — the bundle stays a graph, not a flat pile of text.

Parsed OKF content flows through the **same, unmodified** chunking/embedding pipeline as PDFs and DOCX ([`text_splitter.split_text`](app/services/text_splitter.py)) — OKF is an ingestion format bolted onto the existing pipeline, not a new retrieval mechanism.

### Trust-signal retrieval filtering

[`app/services/trust_filter.py`](app/services/trust_filter.py) runs once, after RRF fusion (or after semantic search in semantic-only mode) and before reranking:

- **Draft exclusion** — chunks with `okf_status == "draft"` are dropped whenever at least one non-draft chunk survives in the same result set. A draft-only corpus still answers (nothing is excluded down to zero) — the rule is "prefer stable when available," not "never show drafts."
- **Staleness caveat** — chunks whose `okf_stale_after` date has passed get an explicit note prepended to the text sent to the LLM (`"[Note: this information may be outdated — it was marked stale after {date}.]"`), and the system prompt instructs the model to relay that caveat rather than presenting stale content as current fact.
- **`verified` surfaced, not scored** — the `verified` field rides through to the API response (`SourceChunk.verified`) as a raw signal for the caller to interpret. There is deliberately **no composite trust score** combining `status`/`stale_after`/`verified`/`sources` into one number — the OKF spec keeps these as separate, inspectable signals, and collapsing them would be an opinion baked into the system rather than information handed to the reader.

### Conversations

Questions can be asked standalone (as before) or inside a persisted, named conversation, backed by Supabase Postgres ([`app/services/conversation_service.py`](app/services/conversation_service.py)). Pass a `conversation_id` on `/api/query` or `/api/query/stream` and the system loads up to the last 10 prior turns, folds them into the prompt so the model can resolve references like "it" or "that," and — after the answer is generated — persists both the question and answer (with sources) back to the conversation. The first message in a new conversation auto-titles it from the question text. Conversation persistence is **best-effort**: a Supabase failure never fails the underlying query, it just means that turn isn't saved.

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
        T --> I[Rerank<br/>NVIDIA NIM cross-encoder]
        I --> N[Narrative reorder<br/>by chunk_index]
        N --> J[Generate grounded answer<br/>NVIDIA-hosted Llama 3.1]
        E -.retrieves from.-> H
        E -.corpus.-> L
        J --> K[Answer + cited sources]
        F -.conversation_id.-> P[(Supabase Postgres<br/>conversations + messages)]
        P -.prior turns.-> J
        J -.persist turn.-> P
    end
```

Retrieval mode is a runtime switch (`RETRIEVAL_MODE=semantic|hybrid`, overridable per-request): pure semantic search by default, or hybrid BM25 + semantic fused via RRF before filtering and reranking.

### Stack

| Layer | Technology | Why |
|---|---|---|
| Frontend | [Next.js (App Router), Tailwind, shadcn/ui](https://github.com/vivekpatil200320/contextquery-frontend) → Vercel | Free tier, zero-config deploys |
| Backend | FastAPI, Python 3.11 (Docker) → Render | Async-native, fast to build |
| Retrieval | rank_bm25 + Chroma semantic search, fused via RRF | Keyword and semantic recall cover each other's blind spots |
| Embeddings | NVIDIA NIM (`llama-nemotron-embed-1b-v2`) via LangChain, L2-normalized | Free hosted tier, no local GPU needed |
| Reranker | NVIDIA NIM (`llama-nemotron-rerank-1b-v2`) cross-encoder | Same free tier, meaningfully improves retrieval precision |
| LLM | NVIDIA NIM (`meta/llama-3.1-8b-instruct`), Ollama for local dev | Free hosted inference — see [why not Ollama in production](#ollama--nvidia-nim-for-the-llm) |
| Vector store | Chroma Cloud (free tier), `hnsw:space: cosine` | See [why not local ChromaDB](#why-not-local-chromadb-in-production) |
| Conversations | Supabase Postgres (`conversations`, `messages` tables) | Free managed Postgres; persists threads beyond what the vector store can hold |
| Observability | Langfuse (traces every LLM call and retrieval step) | Quality regressions are visible, not anecdotal |
| File parsing | pypdf, python-docx, PyYAML (OKF frontmatter) | Standard, no paid OCR needed for text-based docs |

---

## Every module, explained

A guided tour of `app/services/`, in the order a request actually flows through them:

| Module | Responsibility |
|---|---|
| [`file_parser.py`](app/services/file_parser.py) | Validates and extracts text from PDF (`pypdf`) and DOCX (`python-docx`) uploads. Sanitizes filenames against path traversal, rejects unsupported types, empty files, oversized files (20MB cap), and scanned/image-only PDFs that yield no extractable text. |
| [`okf_parser.py`](app/services/okf_parser.py) | Splits YAML frontmatter from markdown body, extracts base + extended OKF fields (all optional), pulls out `[label](target.md)` cross-links, and flattens everything into Chroma-safe scalar metadata (`build_chunk_metadata`) — dates become ISO strings, anything non-scalar is JSON-encoded, since Chroma metadata values must be `str`/`int`/`float`/`bool`. |
| [`text_splitter.py`](app/services/text_splitter.py) | `RecursiveCharacterTextSplitter` (512 chars, 64 overlap, splitting on paragraph → line → sentence → word boundaries). Identical for PDF/DOCX and OKF input — takes an optional extra-metadata dict so OKF fields ride along without changing the chunking logic itself. |
| [`embedding_service.py`](app/services/embedding_service.py) | Wraps NVIDIA NIM's `llama-nemotron-embed-1b-v2`. Embeds all chunks of a document in a **single batched call** rather than one request per chunk (see [Batched embeddings](#batched-embeddings-not-one-call-per-chunk)), and L2-normalizes every vector — on both the ingest and query paths — so cosine similarity in Chroma is computed correctly. |
| [`vector_store.py`](app/services/vector_store.py) | Thin wrapper around a lazily-initialized `chromadb.CloudClient`. `store_chunks` inserts embeddings + metadata; `list_documents`/`delete_document` aggregate and manage by `document_id`. |
| [`bm25_service.py`](app/services/bm25_service.py) | Builds and holds an in-memory `BM25Okapi` index over the *entire* Chroma corpus (paginated `collection.get()` calls, 250 at a time — Chroma Cloud's free-tier cap), rebuilt at startup and lazily on first hybrid-mode request. Whitespace/lowercase tokenization, no stemming. |
| [`retrieval_service.py`](app/services/retrieval_service.py) | Orchestrates a query: embeds the question, runs semantic search (and, in hybrid mode, BM25 search concurrently via a thread pool), fuses the two via Reciprocal Rank Fusion (`k=60`), then hands the fused list to the trust filter. Semantic search failing is fatal; BM25 failing degrades gracefully to semantic-only. |
| [`trust_filter.py`](app/services/trust_filter.py) | The OKF trust-signal filter described [above](#trust-signal-retrieval-filtering) — draft exclusion, staleness caveats. A pure function over the retrieval result; chunks with no OKF metadata pass through untouched. |
| [`rerank_service.py`](app/services/rerank_service.py) | Wraps NVIDIA NIM's `llama-nemotron-rerank-1b-v2` cross-encoder (`NVIDIARerank`) to re-score the filtered candidates against the actual question and keep only the top N (default 4–5) — this is what actually reaches the LLM's context window. |
| [`llm_service.py`](app/services/llm_service.py) | Builds the grounded prompt (context chunks + optional conversation history + question), enforces "answer only from context, say so if you can't, relay staleness caveats explicitly." Streams tokens from either NVIDIA NIM (`ChatNVIDIA`) or a local Ollama server, selected by `LLM_PROVIDER`. |
| [`conversation_service.py`](app/services/conversation_service.py) | All Supabase reads/writes for conversations and messages: create, list, rename (auto-titled from the first question), delete, append a turn, and fetch the last N turns as history for the prompt. |

Cutting across all of it: [`app/core/observability.py`](app/core/observability.py) wraps every retrieval/rerank/generation step in a Langfuse trace or span, and [`app/core/config.py`](app/core/config.py) centralizes every environment-driven setting (Pydantic `Settings`, `.env`-backed).

---

## Data model

**Chroma chunk metadata** (attached to every stored chunk, PDF/DOCX or OKF):

| Field | Set by | Notes |
|---|---|---|
| `document_id` | ingestion | UUID4, groups chunks belonging to one uploaded file |
| `filename` | ingestion | sanitized original filename |
| `chunk_index` | ingestion | position within the document, used for narrative reordering post-rerank |
| `source_format` | OKF only | always `"okf"` |
| `okf_type`, `okf_title`, `okf_description`, `okf_resource`, `okf_tags`, `okf_timestamp` | OKF only | v0.1 base fields, present only if the frontmatter had them |
| `okf_sources`, `okf_generated`, `okf_verified`, `okf_stale_after`, `okf_status` | OKF only | v0.2 extensions, present only if the frontmatter had them |
| `okf_links` | OKF only | JSON-encoded list of `{label, target}` cross-links extracted from the markdown body |
| `bundle_id` | OKF only | UUID4 shared by every file ingested together in one `/api/ingest/okf` call |

**Supabase tables** (`conversations`, `messages` — see [`app/services/conversation_service.py`](app/services/conversation_service.py) for the exact queries):

- `conversations`: `id`, `title`, `created_at`, `updated_at`
- `messages`: `id`, `conversation_id` (FK), `role` (`user`/`assistant`), `content`, `sources` (jsonb — the same shape as `SourceChunk` in API responses), `created_at`

No row-level security / multi-user auth is configured — this is a single-user personal project, and policies are intentionally left open (see [What's not built](#whats-not-built-yet)).

---

## API reference

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/ingest` | Upload and process a PDF/DOCX |
| `POST` | `/api/ingest/okf` | Upload and process an OKF markdown bundle (multipart, multiple `.md` files in one request) |
| `POST` | `/api/query` | Ask a question, get a complete answer. Body: `question`, `top_k` (1–20), `rerank_top_n` (1–10), `retrieval_mode` (`semantic`/`hybrid`, optional), `conversation_id` (optional) |
| `POST` | `/api/query/stream` | Same request shape, streamed as Server-Sent Events (`sources` → `token`* → `done`/`error`) |
| `GET` | `/api/documents` | List all ingested documents with chunk counts |
| `DELETE` | `/api/documents/{id}` | Remove a document and all its chunks |
| `POST` | `/api/conversations` | Create a new conversation (optional `title`, defaults to "New chat") |
| `GET` | `/api/conversations` | List saved conversations, most recently updated first |
| `GET` | `/api/conversations/{id}` | Get a conversation's full message history, including sources per message |
| `PATCH` | `/api/conversations/{id}` | Rename a conversation |
| `DELETE` | `/api/conversations/{id}` | Delete a conversation and its messages (cascades) |
| `GET` | `/health` | Health check — reports service name and Python version |

Full interactive docs (request/response schemas, try-it-out) at [`/docs`](https://contextquery-backend.onrender.com/docs).

---

## Evaluation methodology

[`evals/eval_pipeline.py`](evals/eval_pipeline.py) is a standalone script (not a test framework) that hits a running instance of the API and scores it deterministically — no LLM-as-judge, so the eval itself can't drift.

- **8 original cases** (`TEST_CASES`): question, expected source filename (or `None` for out-of-context questions that should be refused), and a keyword or pipe-separated set of acceptable keyword alternatives that must appear in the answer. Two cases are deliberately unanswerable ("What is the capital of France?") to verify the refusal behavior described in [What it does](#what-it-does).
- **2 trust-signal cases** (`TRUST_CASES`), added for the OKF work: one where a draft and a stable document disagree on a fact and the stable one must win (`check_no_hit` asserts the draft's filename is *absent* from sources); one where content is past its `stale_after` date and the answer must carry an outdated caveat. Fixtures live in [`evals/fixtures/okf/`](evals/fixtures/okf/), ingested via [`evals/ingest_okf_fixtures.py`](evals/ingest_okf_fixtures.py) before the eval runs.
- Every case runs against **both** `semantic` and `hybrid` retrieval modes, so the summary table doubles as a mode comparison.
- Scoring is two independent deterministic checks per case: `check_retrieval_hit`/`check_no_hit` (did the right/wrong source show up in `sources`) and `check_faithfulness` (does the answer contain an expected keyword, case-insensitive substring match). Full results, including every question/answer/source triple, are written to [`evals/results.json`](evals/results.json).

Run it yourself: start the backend (`uvicorn app.main:app --port 8000`), then `python evals/eval_pipeline.py`.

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

# Supabase Postgres (required for conversation persistence)
SUPABASE_URL=your_supabase_project_url
SUPABASE_KEY=your_supabase_service_or_anon_key

# Langfuse tracing (optional — leave blank to disable)
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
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

### L2 vs. cosine distance — a correctness bug that shipped silently

Chroma's collection was created with no explicit `hnsw:space`, so it defaulted to squared-L2 — the wrong metric for an embedding model whose similarity is meant to be read as cosine. It's the kind of bug that doesn't throw an error or fail a test; retrieval still "works," it's just measurably worse than it should be. Because HNSW's distance space is fixed at collection creation and can't be changed in place, fixing this meant deleting and recreating the collection (`evals/recreate_collection.py`) with `metadata={"hnsw:space": "cosine"}`, normalizing embeddings on both ingest and query, and re-running the eval suite before building anything else on top — treating the fix as a prerequisite, not a parallel work stream.

### Raw trust signals, not a composite score

It would have been easy to combine `status`, `stale_after`, and `verified` into one "trust score" and rank by it. That was deliberately not built. A single number hides *why* something scored low — was it draft, stale, unverified, or all three? Keeping the signals separate (exclude drafts outright, caveat staleness explicitly, surface `verified` as-is) means every filtering decision is inspectable and the reader — human or the LLM being prompted — can see the actual reason, not a score a future maintainer would have to reverse-engineer.

### Supabase over SQLite for conversations

Chroma is vector-only; there was no relational store anywhere in the project before conversation history. SQLite would have worked for local dev but assumes the backend has a persistent disk — which Render's free tier explicitly does not (see [below](#why-not-local-chromadb-in-production)). Supabase's free Postgres tier avoids repeating that exact mistake a second time in the same project, at the cost of one more external dependency.

### Python 3.14 → 3.11 for the Docker image

Local development started on Python 3.14 (newest available at the time). It worked fine locally. It would *not* have worked in the Docker image: several dependencies — `onnxruntime`, `grpcio`, `tokenizers` (transitive deps of ChromaDB and the embedding stack) — had no prebuilt wheels for 3.14 yet, meaning the container would either fail to build or silently compile from source on every deploy. Rather than fight bleeding-edge Python compatibility in a place where it didn't matter, the Docker image pins to `python:3.11-slim` — a deliberately conservative choice for the one environment where stability matters more than having the newest interpreter.

### Ollama → NVIDIA NIM for the LLM

The original plan was "Ollama for dev, paid API for the live demo." Two things made that the wrong framing:

- Render's free tier has no GPU and limited RAM — it cannot run Ollama with a loaded model at all, regardless of cost
- NVIDIA NIM's hosted free tier provides the same Llama models Ollama would run locally, with no local resource constraints

The LLM provider is a runtime switch (`LLM_PROVIDER` env var), not a code fork — `ollama` for fast local iteration with zero rate limits, `nvidia` for anywhere the app actually needs to run unattended. This solved the deployment problem and avoided introducing a paid API at the same time.

### Why not local ChromaDB in production

`PersistentClient` writes to local disk. Render's free tier filesystem is **ephemeral** — anything written to disk is wiped on every redeploy or cold restart. The first deploy worked perfectly and then lost all ingested documents on the next push, which is the textbook failure mode of treating a stateless container's filesystem as durable storage. Migrated to Chroma Cloud's free tier, which is the actual source of truth now — local `chroma_db/` only exists for offline dev convenience and is gitignored. This is the same class of mistake Supabase was chosen to avoid repeating for conversation storage.

### SSL certificate verification on macOS Python 3.14

Python installed via the python.org installer (rather than a system package manager) doesn't always link to the OS certificate store on macOS, which surfaced as `SSL: CERTIFICATE_VERIFY_FAILED` errors calling NVIDIA's API — nothing to do with NVIDIA's certificates being invalid, entirely a local environment quirk. Fixed by explicitly pointing `SSL_CERT_FILE`/`REQUESTS_CA_BUNDLE` at `certifi`'s bundle as OS-level environment variables (not in `.env` — Pydantic Settings treats unknown `.env` keys as model fields and rejects them, so infrastructure-level config like this is kept separate from application config).

### Batched embeddings, not one-call-per-chunk

A naive ingestion loop that embeds one chunk per API call doesn't just waste rate limit — for a large document it turns a few-second operation into a multi-minute one with hundreds of round trips. Embeddings are sent in a single batched call per document to stay efficient while minimizing total API calls.

### Ingestion is synchronous — a deliberate, documented limit, not an oversight

`/api/ingest` and `/api/ingest/okf` parse, chunk, embed, and store within a single request/response cycle — there's no background task or status-polling endpoint. That's a real constraint: a very large document risks exceeding Render's request timeout before ingestion completes. The file size caps (20MB for PDF/DOCX, 5MB per OKF markdown file) exist precisely to keep ingestion inside that window for a free-tier demo — not a hard technical ceiling, a scope decision. Moving to background-task ingestion with a status-polling endpoint is the obvious next step if documents ever need to scale past what fits in one request.

---

## What's not built (yet)

- **Multi-user auth / row-level security on conversations** — single-user personal project, Supabase policies are intentionally left open
- **A composite trust score** — `status`/`stale_after`/`verified`/`sources` stay as raw, separate signals by design (see [above](#raw-trust-signals-not-a-composite-score))
- **An OKF bundle *producer*** — this project only consumes/ingests bundles, it doesn't generate them
- **Summarization/compaction of long conversation history** — full prior turns (up to the last 10) are passed to the prompt as-is
- **Async ingestion for very large documents** — `/api/ingest`/`/api/ingest/okf` are synchronous within one request; there's no background task or status-polling endpoint, so the file size caps are the current mitigation, not a scaling solution
- **OCR for scanned/image-based PDFs** — text-based documents only

---

## License

MIT
