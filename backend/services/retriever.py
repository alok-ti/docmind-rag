"""Independent dense and PostgreSQL full-text retrieval, fused by weighted RRF."""
from concurrent.futures import ThreadPoolExecutor
import json
from typing import Any

from psycopg.rows import dict_row

from backend.config import get_settings
from backend.services.db import connect
from backend.services.embeddings import embed_query

Candidate = dict[str, Any]
COLUMNS = '''c.id AS chunk_id, c.document_id, c.chunk_index, c.section_heading,
 c.page_number, c.content, c.context_prefix, c.char_start, c.char_end, d.title AS document_title,
 d.source_type, d.metadata AS document_metadata, d.created_at AS document_created_at, d.expires_at AS document_expires_at'''


def vector_search(query: str, limit: int = 20, document_ids: list[int] | None = None, session_id: str | None = None) -> list[Candidate]:
    vector = embed_query(query)
    scope = 'AND c.document_id = ANY(%s)' if document_ids else ''
    params = [json.dumps(vector), session_id] + ([document_ids] if document_ids else []) + [json.dumps(vector), limit]
    with connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(f'''SELECT {COLUMNS}, 1 - (c.embedding <=> %s::vector) AS similarity
            FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE (d.is_sample = TRUE OR d.session_id IS NULL OR d.session_id = %s) AND (d.expires_at IS NULL OR d.expires_at > NOW()) {scope} ORDER BY c.embedding <=> %s::vector LIMIT %s''', params)
        return list(cur.fetchall())


def keyword_search(query: str, limit: int = 20, document_ids: list[int] | None = None, session_id: str | None = None) -> list[Candidate]:
    scope = 'AND c.document_id = ANY(%s)' if document_ids else ''
    params = [query, session_id] + ([document_ids] if document_ids else []) + [limit]
    with connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(f'''SELECT {COLUMNS}, ts_rank_cd(c.context_search_vector, q.query) AS keyword_score
            FROM chunks c JOIN documents d ON d.id = c.document_id,
            websearch_to_tsquery('english', %s) q(query)
            WHERE c.context_search_vector @@ q.query AND (d.is_sample = TRUE OR d.session_id IS NULL OR d.session_id = %s) AND (d.expires_at IS NULL OR d.expires_at > NOW()) {scope}
            ORDER BY keyword_score DESC, c.id ASC LIMIT %s''', params)
        return list(cur.fetchall())


def fuse(dense: list[Candidate], sparse: list[Candidate], vector_weight: float,
         keyword_weight: float, k: int = 60, limit: int = 20) -> list[Candidate]:
    combined: dict[int, Candidate] = {}
    for rows, weight in ((dense, vector_weight), (sparse, keyword_weight)):
        if weight == 0:
            continue
        for rank, row in enumerate(rows, 1):
            chunk_id = row['chunk_id']
            if chunk_id not in combined:
                combined[chunk_id] = {**row, 'rrf_score': 0.0}
            combined[chunk_id].update({name: row[name] for name in ('similarity', 'keyword_score') if name in row})
            combined[chunk_id]['rrf_score'] += weight / (k + rank)
    return sorted(combined.values(), key=lambda c: (-c['rrf_score'], c['chunk_id']))[:limit]


def retrieve(query: str, document_ids: list[int] | None = None, session_id: str | None = None) -> list[Candidate]:
    settings = get_settings()
    # Both database queries (and embedding request) execute concurrently.
    with ThreadPoolExecutor(max_workers=2) as pool:
        dense = pool.submit(vector_search, query, 20, document_ids, session_id)
        sparse = pool.submit(keyword_search, query, 20, document_ids, session_id)
        return fuse(dense.result(), sparse.result(), settings.rrf_vector_weight,
                    settings.rrf_keyword_weight, settings.rrf_k)


def overview_chunks(session_id: str | None, document_ids: list[int] | None = None) -> list[Candidate]:
    scope = 'AND d.id = ANY(%s)' if document_ids else ''
    params = [session_id] + ([document_ids] if document_ids else [])
    with connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(f'''SELECT {COLUMNS}, NULL AS rerank_score, 'summary' AS ranking_method
            FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE (d.is_sample = TRUE OR d.session_id IS NULL OR d.session_id = %s)
              AND (d.expires_at IS NULL OR d.expires_at > NOW()) {scope}
              AND (c.chunk_index < 3 OR c.id IN (SELECT DISTINCT ON (c2.section_heading) c2.id FROM chunks c2 WHERE c2.document_id = d.id AND c2.section_heading IS NOT NULL ORDER BY c2.section_heading, c2.chunk_index))
            ORDER BY d.id, c.chunk_index LIMIT 30''', params)
        return list(cur.fetchall())


def cached_sources_visible(sources: list[Candidate], session_id: str | None) -> bool:
    """Never serve removed, expired, or no-longer-visible chunks from Redis."""
    if not sources:
        return True
    ids = [source.get('chunk_id') for source in sources]
    if any(not isinstance(chunk_id, int) for chunk_id in ids):
        return False
    with connect() as conn, conn.cursor() as cur:
        cur.execute('''SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE c.id = ANY(%s) AND (d.is_sample = TRUE OR d.session_id IS NULL OR d.session_id = %s)
            AND (d.expires_at IS NULL OR d.expires_at > NOW())''', (list(set(ids)), session_id))
        return {row[0] for row in cur.fetchall()} == set(ids)
