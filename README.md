# DocMind — RAG Document Intelligence

**A document-grounded AI workspace with inspectable sources, hybrid retrieval, and measurable tradeoffs.**

> **Live demo:** [Add deployment URL] · **Screenshot:** [Add screenshot URL] · **Evaluation results:** [Run the suite and publish your measured results]

## The problem

Internal answers are scattered across incident runbooks, onboarding guides, and policies. Keyword search can miss semantically relevant passages; vector search can miss exact terminology. A fluent answer without evidence can be worse than no answer. DocMind ingests engineering documents, retrieves complementary lexical and semantic evidence, reranks it, and streams an answer with clickable source chunks.

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Next.js workspace]
    UI -->|same-origin proxy / SSE| API[FastAPI gateway]
    API -->|rate limit + hot context| R[(Redis)]
    API -->|upload| I[Section-aware ingestion]
    I -->|768-d embeddings| E[Embedding API]
    I --> P[(Postgres + pgvector + FTS)]
    API -->|embed query| E
    API -->|parallel cosine + full-text| P
    P --> F[Weighted reciprocal rank fusion]
    F --> X[Cross-encoder reranker or RRF fallback]
    X --> G[Grounding prompt + generator]
    G -->|tokens, sources, telemetry| UI
    EV[Paired QA evaluation] -.-> P
```

**Stack:** Python 3.11+, FastAPI, Google Gemini embeddings and generation, PostgreSQL 16 + pgvector HNSW/GIN full-text search, Redis 7, Next.js App Router, TypeScript, Tailwind CSS. Reranking supports a low-RAM Cohere API adapter or an optional local `ms-marco-MiniLM-L-6-v2` cross-encoder. Eight realistic Markdown documents are included.

## Engineering decisions and limitations

- **Hybrid, not just vector:** independent cosine and PostgreSQL English `ts_rank_cd` retrieval run concurrently; configurable weighted reciprocal rank fusion combines their top candidates before optional cross-encoder reranking. This is PostgreSQL FTS, **not BM25**. Local and API reranker scores have different scales; calibrate the threshold against labeled data. If API mode has no Cohere key, the top five RRF candidates are used directly, with an RRF score gate (`MIN_RRF_SCORE`). RRF scores are rank-based, not calibrated relevance scores, so this is not proof of relevance.
- **Section-aware windows:** heading and paragraph boundaries are preferred, with a default 500-token ceiling and approximately 15% overlap within a section. Text windows overlap within a section; protected tables do not overlap. This preserves nearby context while limiting embedding cost; overlap increases storage. Citations store zero-based, end-exclusive character offsets into extracted text. PDF pages are separated and numbered; visual headings are inferred heuristically, and scanned PDFs need OCR. The current API returns the exact chunk, not surrounding document text.
- **Hallucination control is not a guarantee:** the prompt requires citations to supplied spans and the app refuses without passing sources. The model is also instructed to refuse unsupported questions. Streaming outputs are not independently verified before delivery; claims, citations, and protection from malicious source instructions can fail. Inspect sources and do not rely on this for high-stakes decisions. Strict pre-delivery verification would require buffering and a separate validation gate, with additional latency and residual verification error.
- **Low-RAM deployment:** Cohere reranking avoids bundling PyTorch. Local reranking needs `requirements-local.txt`, model download, and substantially more RAM. Redis caches context, not answers; application ingestion invalidates it. Out-of-band changes that bypass the application epoch can leave cached context stale until its TTL expires.
- **Access boundaries:** public demo mode permits uploads and paid API calls. There is no per-document or tenant authorization. The built-in gateway supports a single API key or HS256 JWT and a Redis sliding window; it trusts the direct socket IP, not forwarded headers. Behind a reverse proxy, anonymous users can share a limit. Use a trusted gateway and proper identity, authorization, quotas, secrets management and observability before exposing this publicly.

## Evaluation comparison

The default 30-question suite compares dense-only, hybrid RRF and hybrid plus cross-encoder retrieval using the same section-aware corpus and questions; the original fixed-size comparison remains available with `--mode legacy`. It uses a model judge, not ground truth human grading. **No measurements are claimed until you run it.**

| Pipeline | Grounded-answer accuracy | Citation precision | Hallucination refusal | p50 latency | p95 latency |
|---|---:|---:|---:|---:|---:|
| Dense-only | Not measured | Not measured | Not measured | Not measured | Not measured |
| Hybrid RRF | Not measured | Not measured | Not measured | Not measured | Not measured |
| Hybrid + cross-encoder | Not measured | Not measured | Not measured | Not measured | Not measured |

```sh
python -m evals.run_eval --limit 3 --output evals/smoke_results.json  # smoke only
python -m evals.run_eval                                             # full; writes evals/results.json
python -m evals.benchmark_scale --chunks 1000 --queries 10           # optional retrieval-only smoke
```

The full evaluation makes Gemini embedding, generation and judge requests, and Cohere requests if configured; usage is subject to provider quotas and possible charges. It creates and later drops a separate schema; it does not use or mutate the application's indexed data. Latency excludes setup, judge, HTTP, and cache. It is not a production performance claim. See [evals/README.md](evals/README.md) for exact metrics, costs, isolation, model-judge caveats and the optional 50k-chunk synthetic benchmark.

## Gemini model and existing databases

`GEMINI_API_KEY` is the only required model API key. The embedding model defaults to `gemini-embedding-001`, with 768-dimensional vectors. The older `text-embedding-004` was [shut down on the Gemini Developer API](https://ai.google.dev/gemini-api/docs/deprecations); update any existing `.env` or deployment environment variable that still overrides the model to that retired name. `GEMINI_CHAT_MODEL` defaults to `gemini-3.5-flash-lite`; check your project's current model access and free-tier quotas. The free tier may use submitted data to improve Google's products; review current provider terms before sending sensitive documents. The default 500-token chunk budget uses the bundled cl100k tokenizer, not the Gemini tokenizer; stay within the Gemini embedding model's input limits.

Existing 1536-dimensional OpenAI vectors **cannot be mixed or converted** to Gemini vectors. Back up your database, stop ingestion and chat, then recreate the chunks table and re-ingest all documents. `backend/migrations/reset_chunks_768.sql` deletes **all chunks**, preserving document metadata but not recoverable uploaded file contents; re-upload originals afterward. Old document rows will have zero chunks, and seeding creates new rows. In a local Compose setup:

```sh
docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U docmind -d docmind < backend/migrations/reset_chunks_768.sql
# Invalidate cached contexts immediately after the reset:
docker compose exec redis redis-cli INCR docmind:corpus-version
python -m backend.scripts.seed_docs
```

For a remote DB, run `psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f backend/migrations/reset_chunks_768.sql` and invalidate its Redis cache before reseeding. The included schema/migration fixes the index at 768 dimensions. Changing `EMBEDDING_DIMENSIONS` requires recreating the vector column and index with that dimension and re-embedding the entire corpus; do not mix embedding models even when their dimensions match. Redis cache keys also include the configured embedding model and dimensions.

## Local quickstart

Prerequisites: Docker Compose, Python 3.11+, Node.js 20+, and a Gemini Developer API key. A Cohere key is optional; without it the system uses the RRF-only fallback. Free-tier availability, rate limits, data usage and costs depend on your Google project and region; verify provider terms before use.

```sh
cp .env.example .env
# Edit .env: set GEMINI_API_KEY; COHERE_API_KEY is optional.
docker compose up -d --wait
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m backend.scripts.seed_docs
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

In a second terminal:

```sh
cd frontend
cp .env.example .env.local
npm ci
npm run dev
```

Open `http://localhost:3000`. Health: `curl -f http://localhost:8000/health`. Uploads are synchronous and limited to 5 MiB by default; identical visible files are deduplicated. Verify embeddings:

```sh
docker compose exec postgres psql -U docmind -d docmind -c \
  'SELECT d.title, count(c.id) AS chunks, count(c.embedding) AS embeddings FROM documents d LEFT JOIN chunks c ON d.id=c.document_id GROUP BY d.id ORDER BY d.id;'
```

Test: `python -m pytest backend/tests evals/test_eval.py` and `cd frontend && npm run build`. API docs are at `/docs`. FastAPI startup initializes `backend/schema.sql` idempotently through a persistent connection pool; the database role needs extension/table/index privileges. This does not migrate existing tables or vector dimensions. Compose also runs the schema on first volume initialization. Dropping the volume deletes data. The bundled tiktoken vocabulary avoids a first-run tokenizer download; its license is in `backend/data/TIKTOKEN-LICENSE`.

## Deploy: Neon or Supabase + Upstash + container host + Vercel

Provider interfaces, free-tier limits, network support, and pricing can change. Verify quotas and current provider documentation before deployment; this architecture does not guarantee a free deployment.

### 1. PostgreSQL with pgvector

1. Create a Neon project or a Supabase project and database. Copy a **server-only** PostgreSQL connection URI. Use a direct connection or a session-capable pooler compatible with pgvector, TLS, and your host's IPv4/IPv6 connectivity. Require TLS (typically `?sslmode=require`) and URL-encode special characters in credentials.
2. Enable the `vector` extension in the provider's SQL editor (Neon supports `CREATE EXTENSION IF NOT EXISTS vector`; Supabase may install it in an `extensions` schema). Ensure the database connection's `search_path` includes the schema containing the extension, for example `public,extensions` for a Supabase installation in `extensions`.
3. Apply [`backend/schema.sql`](backend/schema.sql) in the SQL editor, or from a trusted machine with `psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f backend/schema.sql`. The user must be allowed to create tables and HNSW/GIN indexes. An existing volume or database is not automatically migrated. Verify with `SELECT extversion FROM pg_extension WHERE extname='vector';` and `SELECT count(*) FROM chunks;`.
4. To seed the remote database, set `DATABASE_URL` and `GEMINI_API_KEY` in your local shell or `.env`, then run `python -m backend.scripts.seed_docs`. This creates real embeddings and uses Gemini API quota. Redis invalidation uses `REDIS_URL`; configure it before seeding. Protect your connection string; never commit it.

### 2. Upstash Redis

1. Create an Upstash Redis database in a region close to the backend. Copy its Redis **TLS** connection URL (`rediss://...`) from the provider console—not the HTTP REST URL.
2. Set server-side `REDIS_URL` to that URL. The app uses standard Redis commands, including atomic Lua, and needs connectivity to the TLS endpoint. Confirm the provider supports them and your network allows outbound connections. The gateway fails closed with 503 if Redis is unavailable.

### 3. FastAPI on Render, Railway, or Fly.io

1. Create a Docker-based service from this repository; set its build context to the repository root and Dockerfile path to `backend/Dockerfile`. A local equivalent is `docker build -f backend/Dockerfile -t docmind-api .`.
2. Set server-side secrets: `DATABASE_URL`, `REDIS_URL`, `GEMINI_API_KEY`, optionally `COHERE_API_KEY`; set `RERANKER_PROVIDER=api`, `GEMINI_CHAT_MODEL`, and `RERANK_RELEVANCE_THRESHOLD` as appropriate. Use the remaining `.env.example` settings to tune limits and retrieval. Do not bundle secrets into the image. The container listens on the host-provided `PORT` (or 8000), and `/health` checks PostgreSQL, pgvector and Redis.
3. Set `PUBLIC_DEMO_MODE=false` and a strong `DOCMIND_API_KEY` or configure `JWT_SECRET`, `JWT_ISSUER`, `JWT_AUDIENCE` for private use. The included frontend supports the API-key option via Workspace access; it does not provide a JWT login. Do not expose a privileged shared key to untrusted users. For a public demo, add an external abuse-control gateway and budget limits before enabling demo mode. Use TLS, restrict network access, and secure provider credentials.
4. Deploy and verify `/health`. Seed documents separately as above. The API image includes sample documents but excludes the local reranker model. Free-tier sleep, network limits, request timeouts, concurrent connection limits and model API costs affect availability.

### 4. Next.js on Vercel

1. Import the repository into Vercel and select **`frontend`** as the project root. The included `frontend/vercel.json` uses `npm ci` and `npm run build`.
2. Set `NEXT_PUBLIC_API_URL` to the publicly reachable HTTPS **backend origin** (for example, `https://your-api.example.com`, no `/api` suffix). It is the destination for the server-side Next.js rewrite; the browser calls same-origin `/api/...`. It is public configuration: **never place credentials in it**. Rebuild/redeploy after changes.
3. Deploy. Confirm document listing, upload, streamed tokens, citations and `/health` on the backend. Configure your hosting/proxy timeouts and response buffering to support SSE. Authenticated API-key requests use `X-API-Key` forwarded by the rewrite. Browser CORS configuration is not needed for the same-origin path. `/health` is a backend endpoint and is not proxied by this rewrite.

See [frontend/README.md](frontend/README.md) for frontend setup. For other client integrations, `POST /api/v1/chat/stream` returns SSE `sources`, `token`, `meta`, and possibly `error` events; an error after streaming begins cannot change the HTTP status. `GET /api/v1/documents` lists indexed documents, and `POST /api/v1/documents/ingest` accepts a multipart `file`.


## Production API controls

FastAPI opens a per-process PostgreSQL connection pool during lifespan and runs idempotent schema initialization; workers wait for a transaction-scoped advisory lock during startup. `DB_POOL_MIN_SIZE` (default 1) and `DB_POOL_MAX_SIZE` (default 10) apply **per worker**; size these for Neon connection limits. Idle connections are checked on checkout, and server-side prepared statements are disabled for transaction-pooler compatibility. A database connection or schema-init failure prevents application startup. Existing schemas are not migrated automatically. CLI seed/evaluation scripts use standalone connections.

`POST /api/v1/chat/stream` accepts optional `document_ids` (empty means all) and `history` (the last six `{role, content}` messages). History is used for a Gemini standalone-query rewrite; on rewrite failure retrieval uses the original question. Document IDs and the rewritten query participate in context cache keys. History and rewritten queries are sent to Gemini; do not send sensitive data without reviewing your provider settings. Cached contexts are shared globally: document filtering is **not authorization**.

`MIN_RERANK_SCORE` defaults to 0.20 (subject to the existing `RERANK_RELEVANCE_THRESHOLD` prefilter); local model logits and Cohere scores have different scales. `MIN_RRF_SCORE` defaults to 0.02 and applies to raw RRF scores when Cohere is unavailable or unconfigured. RRF is rank-based, not a relevance probability, and depends on RRF weights and `RRF_K`: tune both thresholds using labeled data. No passing sources means a refusal without a generation call. On a Cohere timeout, rate limit or request error, source items and meta identify `ranking_method: rrf_fallback`; transient fallback results are not cached.

The final `meta` event adds `ttft_ms` (server-side time from request entry to first token emitted), `rewritten_query`, `refused` (the pre-generation gate decision), and `invalid_citations` (out-of-range citation numbers detected in the completed stream). Invalid citations are flagged **after** streaming, not retracted; valid indices are not independently verified for factual support. `CORS_ORIGINS` is a comma-separated allowlist and defaults to `*`, without cookie credentials. Set explicit origins for private deployments and continue to enforce authentication and authorization independently of CORS.

## Structure-aware ingestion and benchmark dashboard

PDF ingestion uses PyMuPDF for page text and inferred headings and pdfplumber for detected tables. Tables are rendered as Markdown and kept whole when they fit; oversized tables split at row boundaries (an individual oversized row may exceed the chunk window). `page_number` is one-based, and character offsets refer to the **reconstructed extracted text**: PDF text and tables are normalized, not byte positions in the original PDF. Visual heading detection and table extraction are heuristic, and scanned PDFs still need OCR. Existing documents keep their original chunks until re-ingested.

With `ENABLE_CONTEXTUAL_RETRIEVAL=true` (default), each chunk gets a best-effort Gemini context prefix. At most `CONTEXTUAL_MAX_CONCURRENCY` (1–3, default 3) calls run per worker at once; a short retry is followed by raw-text fallback on any contextualization failure. This cap is per process, not a distributed global rate limiter. Prefixes are stored separately and are used for embeddings and the additive generated `context_search_vector` GIN index; `chunks.content` stays unchanged for citations. Existing chunks have null prefixes and remain searchable. Gemini embedding failures still fail ingestion, as before. Contextualization transmits document excerpts to Gemini and increases latency/quota use.

Startup applies additive schema changes from `backend/schema.sql`. For existing databases, the database role must be allowed to add columns and indexes. The new stored generated tsvector column can require a table rewrite and significant locks/storage on large production tables; schedule and back up before deploying. The CLI seeder does not run application lifespan: start the backend once or apply the schema SQL before seeding.

`GET /api/v1/benchmarks` returns the versioned backend artifact and live document/chunk counts. The **Architecture & Evals** UI displays actual artifact values or an honest not-run/partial state. Default `python -m evals.run_eval` creates the three-way document-level ablation artifact in `backend/data/benchmarks.json`; an optional synthetic scale result is included if already present. The artifact is embedded in the backend Docker image: commit it and redeploy the backend to publish updated numbers. See [evals/README.md](evals/README.md) for metric definitions, quota, limitations and the legacy fixed-window mode.

### Session workspaces and routing

The browser creates a random `docmind_session_id` and sends `X-Session-Id`. Shared and legacy NULL-session documents are read-only; uploaded documents expire after 24 hours and are visible only to the matching session identifier. When the header is absent on upload, the backend creates a random private session and returns it in an HttpOnly cookie, the `X-Session-Id` response header, and the JSON payload. Legacy clients must retain the cookie (or send the returned identifier in `X-Session-Id`) to access that upload later; a stateless client with no retained identifier cannot be safely associated with it. Explicit session identifiers accept alphanumeric characters, `_` or `-`, up to 64 characters. Identifiers are bearer capabilities, not authenticated accounts: anyone who learns one can access that session. Use proper authentication for sensitive documents and do not treat this public-demo isolation as a security boundary against a determined attacker. Shared legacy documents were already public and should be reviewed before deployment. Seeded files can be marked using `python -m backend.scripts.seed_docs` after migration.

`RATE_LIMIT_CHAT_PER_HOUR=30`, `RATE_LIMIT_INGEST_PER_HOUR=10`, `MAX_UPLOAD_SIZE_MB=5`, and optional `ADMIN_API_KEY` configure the new controls; the existing general gateway window remains in effect. `X-Admin-Api-Key` authorizes deleting shared documents. Both Redis limiters fail open. The hourly limiter uses the leftmost valid `X-Forwarded-For` address; deploy only behind a trusted proxy which overwrites that header, otherwise clients can spoof it. Redis scope epochs avoid scans. A transactional PostgreSQL epoch is also included in cache keys so a Redis outage or eviction during invalidation cannot resurrect stale entries after recovery. Before serving cached sources the backend rechecks their visibility and expiry in PostgreSQL. This adds a small database read to cache lookup. Expired uploads are excluded at read time and deleted at startup and on ingest.

The `meta` SSE event includes a heuristic/LLM route and optional comparison subqueries. Document summaries are model-generated navigation hints, not evidence; overview answers cite original chunks. Summary coverage and comparison decomposition are best-effort and do not guarantee exhaustive answers.
