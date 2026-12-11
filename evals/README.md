# Evaluation and scale benchmark

## Legacy fixed-window QA comparison

From the repository root, after starting PostgreSQL/pgvector and configuring `.env`:

```sh
source .venv/bin/activate
python -m evals.run_eval --mode legacy --limit 3 --output evals/smoke_results.json
python -m evals.run_eval --mode legacy
```

The full run evaluates 30 manually authored questions (10 single-hop, 10 multi-hop, 10 unanswerable). It creates a uniquely named temporary **schema** in the configured database, builds separate indexes from the same sample Markdown documents and drops the schema on completion or ordinary failure. The database user needs CREATE schema/table/index privileges, the pgvector extension, and enough space. A hard kill or lost connection can leave an `eval_<uuid>` schema; inspect before manually dropping it. The existing application tables are never modified. Do not run against production without approval.

- **Fixed + vector:** non-overlapping fixed token windows using the same `CHUNK_MAX_TOKENS`; top five cosine-vector hits; the same generator as the hybrid system. No reranking or relevance threshold.
- **Section + hybrid + rerank:** the application's section splitter, vector and Postgres `ts_rank_cd` queries in parallel, weighted RRF top 20, configured cross-encoder and threshold, up to five sources; if Cohere is not configured, the top five RRF candidates are filtered using MIN_RRF_SCORE, which is not a calibrated relevance score. This reproduces the core production functions but uses an isolated index and bypasses HTTP, Redis, and cache.
- Both systems use the configured Gemini embedding and chat models and exactly the same question order and prompts. Execution order alternates by question. All responses, source excerpts, scores, judge rationale, sample counts, model/config metadata and dataset/corpus hashes are saved to `evals/results.json` only after a successful run. `--limit` takes the first N cases and is **not** a representative benchmark; use `--output` so smoke runs do not overwrite full results.
- Each answer is assessed by a Gemini structured-output judge (defaults to `GEMINI_CHAT_MODEL`, override with `--judge-model`). The judge sees the human-authored reference answer and actual numbered source excerpts, never the other system's answer. For answerable questions, **Grounded-Answer Accuracy** is the fraction judged correct, supported by cited sources, and fully cited. Deterministic checks also reject missing or out-of-range citations. **Citation Precision** is the micro-average of individual citation occurrences judged to support their attached claims; no citations yields N/A. **Hallucination Refusal Rate** is the fraction of unanswerable questions judged to refuse without unsupported facts. Metrics are model-judged estimates, not human-verified truth; the judge can be wrong or affected by prompt injection. Audit the per-case explanations and source texts.
- **p50/p95 latency** is end-to-end, per-question wall time from retrieval start through completion of generation (including query embedding and, for hybrid, reranking), but excludes setup, ingestion, judge calls, HTTP, and cache. p50/p95 use linear interpolation. Local model cold-start time is included when first used; one trial per case is noisy. Capture hardware, region, and network separately when publishing, and run repeated trials for meaningful comparisons. Cache-hit latency is intentionally not measured.
- Requires network/API access and paid or quota-limited embeddings, generation and judge calls; the API reranker uses the RRF-only fallback without a Cohere key; there is no cross-encoder in that case; the RRF gate is rank-based, not calibrated semantic relevance. The full evaluation makes 60 generation calls, 60 judge calls and embedding/reranking calls. It can incur charges. The local reranker alternative has higher RAM/model-download requirements.

## Optional synthetic scale benchmark

```sh
# Small smoke test, then optionally the larger run (can be slow and expensive in DB storage):
python -m evals.benchmark_scale --chunks 1000 --queries 10 --output evals/scale_smoke.json
python -m evals.benchmark_scale --chunks 50000 --queries 100
```

Creates an isolated `bench_<uuid>` schema with random vectors with `EMBEDDING_DIMENSIONS` dimensions (768 by default) and generated text, builds HNSW cosine and GIN indexes, and measures p50/p95 for concurrent dense + full-text retrieval, including per-query DB connection overhead. A seeded Postgres random stream and deterministic query IDs permit reproducible input generation. Query-vector selection happens before timing. Planner sequential scans are disabled to exercise the indexes. This does **not** include embeddings, RRF, reranking, generation, HTTP, or cache, and synthetic vector distributions are not representative of real semantic retrieval. Report it as synthetic retrieval-only latency, never as end-to-end chat latency. Database load, disk, RAM, provider and region all affect results.

A 50k run stores at least ~150 MB of raw vectors at 768 dimensions plus table, WAL, and HNSW/GIN overhead; index construction can require substantial RAM and time. Free-tier quotas may be insufficient. It deletes the temporary schema on normal completion/error; a hard kill may leave it behind. JSON output defaults to `evals/scale_results.json` and is ignored by Git.

## Three-way ablation and dashboard artifact

`python -m evals.run_eval` now defaults to a three-strategy ablation: dense-only, hybrid RRF, and hybrid RRF plus the configured cross-encoder and confidence gate. All three use the same isolated section-split corpus; contextual indexing follows `ENABLE_CONTEXTUAL_RETRIEVAL`. The detailed results remain in ignored `evals/results.json`; a versioned summary is written atomically to `backend/data/benchmarks.json`. Commit that summary and redeploy the **backend**, because the endpoint reads the file from the backend image. The frontend reads the live endpoint through its API proxy. The previous fixed-size comparison remains available as `python -m evals.run_eval --mode legacy`.

`recall_at_5` is the fraction of gold **documents** found among the first five chunks, averaged over answerable questions; MRR is reciprocal rank of the first chunk from a gold document. The dataset does not have gold chunk labels, so neither is chunk-level recall/MRR. Citation precision is micro-averaged across citation occurrences and judged by Gemini. Refusal accuracy is a model-judged binary classification of clean refusal versus expected answerability, not factual answer accuracy. Retrieval latency includes query embedding, search, and (for the reranked arm) reranking; it excludes generation and judging. Separate total latency includes retrieval and generation but excludes judging. One pass is noisy and provider settings/thresholds affect comparability.

A missing Cohere key or Cohere fallback makes the cross-encoder arm unavailable for that case; fallback scores are never reported as cross-encoder measurements. `--limit` and missing arms produce `status: partial`, never `complete`. Limited runs default to `evals/smoke_benchmarks.json` instead of overwriting the published backend artifact; pass `--artifact` explicitly to choose another path. The `not_run` artifact contains no invented measurements. To include a synthetic retrieval-only scale run, first run `python -m evals.benchmark_scale`, then rerun the ablation: the runner imports `evals/scale_results.json` if present. Tests and production data are not substituted for the golden sample corpus. Contextualization, embeddings, answers and judging use network quota and may incur costs; a full three-arm run can require up to 90 answer and 90 judge calls plus embedding and prefix calls.
