"""Independent dense and PostgreSQL full-text retrieval, fused by weighted RRF."""
from concurrent.futures import ThreadPoolExecutor
import json
from typing import Any

from langchain_openai import OpenAIEmbeddings
from psycopg.rows import dict_row

from backend.config import get_settings
from backend.services.db import connect

Candidate = dict[str, Any]
COLUMNS = '''c.id AS chunk_id, c.document_id, c.chunk_index, c.section_heading,
 c.page_number, c.content, c.char_start, c.char_end, d.title AS document_title,
 d.source_type, d.metadata AS document_metadata, d.created_at AS document_created_at'''


def vector_search(query: str, limit: int = 20) -> list[Candidate]:
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError('OPENAI_API_KEY is required')
    vector = OpenAIEmbeddings(model=settings.openai_embedding_model, api_key=settings.openai_api_key,
                              dimensions=1536).embed_query(query)
    if len(vector) != 1536:
        raise RuntimeError('Unexpected query embedding dimension')
    with connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(f'''SELECT {COLUMNS}, 1 - (c.embedding <=> %s::vector) AS similarity
            FROM chunks c JOIN documents d ON d.id = c.document_id
            ORDER BY c.embedding <=> %s::vector LIMIT %s''', (json.dumps(vector), json.dumps(vector), limit))
        return list(cur.fetchall())


def keyword_search(query: str, limit: int = 20) -> list[Candidate]:
    with connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(f'''SELECT {COLUMNS}, ts_rank_cd(c.search_vector, q.query) AS keyword_score
            FROM chunks c JOIN documents d ON d.id = c.document_id,
            websearch_to_tsquery('english', %s) q(query)
            WHERE c.search_vector @@ q.query
            ORDER BY keyword_score DESC, c.id ASC LIMIT %s''', (query, limit))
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
            combined[chunk_id]['rrf_score'] += weight / (k + rank)
    return sorted(combined.values(), key=lambda c: (-c['rrf_score'], c['chunk_id']))[:limit]


def retrieve(query: str) -> list[Candidate]:
    settings = get_settings()
    # Both database queries (and embedding request) execute concurrently.
    with ThreadPoolExecutor(max_workers=2) as pool:
        dense = pool.submit(vector_search, query)
        sparse = pool.submit(keyword_search, query)
        return fuse(dense.result(), sparse.result(), settings.rrf_vector_weight,
                    settings.rrf_keyword_weight, settings.rrf_k)
