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
 d.source_type, d.metadata AS document_metadata, d.created_at AS document_created_at'''


def vector_search(query: str, limit: int = 20, document_ids: list[int] | None = None) -> list[Candidate]:
    vector = embed_query(query)
    scope = 'WHERE c.document_id = ANY(%s)' if document_ids else ''
    params = [json.dumps(vector)] + ([document_ids] if document_ids else []) + [json.dumps(vector), limit]
    with connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(f'''SELECT {COLUMNS}, 1 - (c.embedding <=> %s::vector) AS similarity
            FROM chunks c JOIN documents d ON d.id = c.document_id
            {scope} ORDER BY c.embedding <=> %s::vector LIMIT %s''', params)
        return list(cur.fetchall())


def keyword_search(query: str, limit: int = 20, document_ids: list[int] | None = None) -> list[Candidate]:
    scope = 'AND c.document_id = ANY(%s)' if document_ids else ''
    params = [query] + ([document_ids] if document_ids else []) + [limit]
    with connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(f'''SELECT {COLUMNS}, ts_rank_cd(c.context_search_vector, q.query) AS keyword_score
            FROM chunks c JOIN documents d ON d.id = c.document_id,
            websearch_to_tsquery('english', %s) q(query)
            WHERE c.context_search_vector @@ q.query {scope}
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


def retrieve(query: str, document_ids: list[int] | None = None) -> list[Candidate]:
    settings = get_settings()
    # Both database queries (and embedding request) execute concurrently.
    with ThreadPoolExecutor(max_workers=2) as pool:
        dense = pool.submit(vector_search, query, 20, document_ids)
        sparse = pool.submit(keyword_search, query, 20, document_ids)
        return fuse(dense.result(), sparse.result(), settings.rrf_vector_weight,
                    settings.rrf_keyword_weight, settings.rrf_k)
