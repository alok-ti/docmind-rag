"""Synthetic pgvector HNSW + PostgreSQL FTS benchmark in an isolated schema."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import time
import uuid

from backend.services.db import connect
from backend.config import get_settings
from evals.run_eval import percentile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chunks', type=int, default=50000)
    parser.add_argument('--queries', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=Path('evals/scale_results.json'))
    args = parser.parse_args()
    if min(args.chunks, args.queries, args.batch_size) < 1:
        parser.error('chunks, queries and batch-size must be positive')
    dimensions = get_settings().embedding_dimensions
    schema = 'bench_' + uuid.uuid4().hex
    rng = random.Random(args.seed)
    started = time.perf_counter()
    print(f'Building {args.chunks} synthetic {dimensions}-dimensional vectors in {schema}...', flush=True)
    try:
        with connect() as conn, conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA {schema}')
            cur.execute(f'''CREATE TABLE {schema}.chunks (id bigint PRIMARY KEY, content text NOT NULL,
              embedding vector({dimensions}) NOT NULL,
              search_vector tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED)''')
        with connect() as conn, conn.cursor() as cur:
            cur.execute('SELECT setseed(%s)', ((args.seed % 2000000) / 1000000 - 1,))
            for start in range(1, args.chunks + 1, args.batch_size):
                end = min(start + args.batch_size - 1, args.chunks)
                # The lateral dependency ensures every row has an independent vector.
                cur.execute(f'''INSERT INTO {schema}.chunks (id, content, embedding)
                  SELECT i, 'Synthetic engineering incident runbook service topic' || (i % 100)
                     || ' deployment authentication billing case ' || i,
                     (SELECT array_agg((random() * 2 - 1)::real ORDER BY j)::vector
                      FROM generate_series(1, {dimensions} + (i * 0)::int) AS j)
                  FROM generate_series(%s::bigint, %s::bigint) AS i''', (start, end))
                conn.commit()
                print(f'  inserted {end}/{args.chunks}', flush=True)
        with connect() as conn, conn.cursor() as cur:
            print('Building HNSW and GIN indexes...', flush=True)
            cur.execute(f'CREATE INDEX ON {schema}.chunks USING hnsw (embedding vector_cosine_ops)')
            cur.execute(f'CREATE INDEX ON {schema}.chunks USING gin (search_vector)')
            cur.execute(f'ANALYZE {schema}.chunks')
            cur.execute(f"SELECT pg_total_relation_size('{schema}.chunks')")
            size = cur.fetchone()[0]
        build_ms = (time.perf_counter() - started) * 1000

        def dense(vector: str) -> None:
            with connect() as conn, conn.cursor() as cur:
                cur.execute('SET LOCAL enable_seqscan = off')
                cur.execute(f'SELECT id FROM {schema}.chunks ORDER BY embedding <=> %s::vector LIMIT 20', (vector,))
                cur.fetchall()

        def sparse(query: str) -> None:
            with connect() as conn, conn.cursor() as cur:
                cur.execute('SET LOCAL enable_seqscan = off')
                cur.execute(f'''SELECT id FROM {schema}.chunks, websearch_to_tsquery('english', %s) q(query)
                    WHERE search_vector @@ q.query ORDER BY ts_rank_cd(search_vector, q.query) DESC, id LIMIT 20''', (query,))
                cur.fetchall()

        timings = []
        for i in range(args.queries):
            target = rng.randint(1, args.chunks)
            with connect() as conn, conn.cursor() as cur:
                cur.execute(f'SELECT embedding::text FROM {schema}.chunks WHERE id = %s', (target,))
                vector = cur.fetchone()[0]
            t = time.perf_counter()
            with ThreadPoolExecutor(max_workers=2) as pool:
                a = pool.submit(dense, vector)
                b = pool.submit(sparse, f'topic{target % 100}')
                a.result(); b.result()
            timings.append((time.perf_counter() - t) * 1000)
        result = {'kind': 'synthetic', 'chunks': args.chunks, 'queries': args.queries, 'seed': args.seed,
                  'dimensions': dimensions, 'table_and_indexes_bytes': size, 'build_ms': round(build_ms, 2),
                  'p50_hybrid_retrieval_ms': round(percentile(timings, .5), 2),
                  'p95_hybrid_retrieval_ms': round(percentile(timings, .95), 2),
                  'query_latency_ms': [round(t, 2) for t in timings],
                  'note': 'Parallel database retrieval and connection overhead only; no embedding API, RRF, reranking, generation or cache. Synthetic random vectors, not production data.'}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
        print(f"\n| Chunks | Queries | p50 retrieval | p95 retrieval |\n|---:|---:|---:|---:|\n| {args.chunks} | {args.queries} | {result['p50_hybrid_retrieval_ms']:.2f} ms | {result['p95_hybrid_retrieval_ms']:.2f} ms |\n\nSaved {args.output}")
    finally:
        with connect() as conn, conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS {schema} CASCADE')


if __name__ == '__main__':
    main()
