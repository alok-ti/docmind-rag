"""Versioned hot-context cache; ingestion invalidates context through a shared epoch."""
import hashlib
import json
import logging
import re
from datetime import date, datetime, timezone

from redis import Redis

from backend.config import get_settings
from backend.services.db import connect
from backend.services.retriever import Candidate

logger = logging.getLogger(__name__)
VERSION_KEY = 'docmind:cache_epoch:global'


def client() -> Redis:
    return Redis.from_url(get_settings().redis_url, decode_responses=True,
                          socket_connect_timeout=2, socket_timeout=2)


def normalize_query(query: str) -> str:
    # Preserve case and punctuation: they can change names, quoted phrases and meaning.
    return re.sub(r'\s+', ' ', query).strip()


def key(query: str, version: str, document_ids: list[int] | None = None, session_id: str | None = None, route: str = 'fact_lookup') -> str:
    s = get_settings()
    material = json.dumps(['v3', session_id, route, normalize_query(query), sorted(set(document_ids or [])), version, s.gemini_embedding_model, s.embedding_dimensions, s.reranker_provider, bool(s.cohere_api_key.strip()),
                           s.cohere_rerank_model, s.rerank_relevance_threshold, s.rrf_vector_weight,
                           s.rrf_keyword_weight, s.rrf_k], ensure_ascii=False)
    return 'docmind:context:' + hashlib.sha256(material.encode()).hexdigest()


def bump_epoch(cur, session_id: str | None) -> None:
    """Run inside the same transaction as a document mutation."""
    scope = 'session:' + session_id if session_id else 'global'
    cur.execute('''INSERT INTO document_cache_epochs (scope, epoch) VALUES (%s, 1)
        ON CONFLICT (scope) DO UPDATE SET epoch = document_cache_epochs.epoch + 1, updated_at = now()''', (scope,))


def durable_version(session_id: str | None) -> str:
    scopes = ['global'] + (['session:' + session_id] if session_id else [])
    with connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT scope, epoch FROM document_cache_epochs WHERE scope = ANY(%s)', (scopes,))
        epochs = dict(cur.fetchall())
    return ':'.join(str(epochs.get(scope, 0)) for scope in scopes)


def get_context(query: str, document_ids: list[int] | None = None, session_id: str | None = None, route: str = 'fact_lookup') -> tuple[list[Candidate] | None, str | None]:
    try:
        with client() as r:
            version = durable_version(session_id) + ':' + (r.get(VERSION_KEY) or '0') + ':' + (r.get('docmind:cache_epoch:' + session_id) or '0' if session_id else '0')
            cache_key = key(query, version, document_ids, session_id, route)
            value = r.get(cache_key)
            rows = json.loads(value) if value is not None else None
            if rows is not None and (not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows)):
                raise ValueError('Invalid cached context')
            if rows and any(row.get('document_expires_at') and datetime.fromisoformat(row['document_expires_at']) <= datetime.now(timezone.utc) for row in rows):
                rows = None
            return rows, cache_key
    except Exception:
        logger.warning('Context cache read failed', exc_info=True)
        return None, None


def set_context(cache_key: str | None, context: list[Candidate]) -> None:
    if cache_key is None:
        return
    try:
        with client() as r:
            r.set(cache_key, json.dumps(context, default=lambda x: x.isoformat() if isinstance(x, (date, datetime)) else str(x)),
                  ex=get_settings().cache_ttl_seconds)
    except Exception:
        logger.warning('Context cache write failed', exc_info=True)


def invalidate(session_id: str | None = None) -> None:
    try:
        with client() as r:
            r.incr('docmind:cache_epoch:' + session_id if session_id else VERSION_KEY)
    except Exception:
        # The transactional database epoch prevents stale cache hits after recovery.
        logger.warning('Could not invalidate context cache', exc_info=True)
