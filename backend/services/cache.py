"""Versioned hot-context cache; ingestion invalidates context through a shared epoch."""
import hashlib
import json
import logging
import re
from datetime import date, datetime

from redis import Redis
from redis.exceptions import RedisError

from backend.config import get_settings
from backend.services.retriever import Candidate

logger = logging.getLogger(__name__)
VERSION_KEY = 'docmind:corpus-version'


def client() -> Redis:
    return Redis.from_url(get_settings().redis_url, decode_responses=True,
                          socket_connect_timeout=2, socket_timeout=2)


def normalize_query(query: str) -> str:
    # Preserve case and punctuation: they can change names, quoted phrases and meaning.
    return re.sub(r'\s+', ' ', query).strip()


def key(query: str, version: str, document_ids: list[int] | None = None) -> str:
    s = get_settings()
    material = json.dumps(['v2', normalize_query(query), sorted(set(document_ids or [])), version, s.gemini_embedding_model, s.embedding_dimensions, s.reranker_provider, bool(s.cohere_api_key.strip()),
                           s.cohere_rerank_model, s.rerank_relevance_threshold, s.rrf_vector_weight,
                           s.rrf_keyword_weight, s.rrf_k], ensure_ascii=False)
    return 'docmind:context:' + hashlib.sha256(material.encode()).hexdigest()


def get_context(query: str, document_ids: list[int] | None = None) -> tuple[list[Candidate] | None, str | None]:
    try:
        with client() as r:
            version = r.get(VERSION_KEY) or '0'
            cache_key = key(query, version, document_ids)
            value = r.get(cache_key)
            return (json.loads(value) if value is not None else None), cache_key
    except (RedisError, ValueError):
        logger.warning('Context cache read failed', exc_info=True)
        return None, None


def set_context(cache_key: str | None, context: list[Candidate]) -> None:
    if cache_key is None:
        return
    try:
        with client() as r:
            r.set(cache_key, json.dumps(context, default=lambda x: x.isoformat() if isinstance(x, (date, datetime)) else str(x)),
                  ex=get_settings().cache_ttl_seconds)
    except RedisError:
        logger.warning('Context cache write failed', exc_info=True)


def invalidate() -> None:
    try:
        with client() as r:
            r.incr(VERSION_KEY)
    except RedisError:
        # Cached data remains bounded by TTL if Redis is temporarily unavailable.
        logger.warning('Could not invalidate context cache', exc_info=True)
