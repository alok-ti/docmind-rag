"""Cross-encoder reranking with a resilient, explicitly labeled RRF fallback."""
from functools import lru_cache
import logging
import math
from typing import Any

import httpx

from backend.config import get_settings
from backend.services.retriever import Candidate

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _local_model() -> Any:
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError('Install requirements-local.txt for the local reranker') from exc
    return CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512)


def ranking_method() -> str:
    settings = get_settings()
    return 'rrf_fallback' if settings.reranker_provider == 'api' and not settings.cohere_api_key.strip() else 'cross_encoder'


def fallback(candidates: list[Candidate]) -> list[Candidate]:
    return [{**c, 'rerank_score': None, 'ranking_method': 'rrf_fallback'} for c in candidates[:5]]


def rerank(query: str, candidates: list[Candidate]) -> list[Candidate]:
    if not candidates:
        return []
    settings = get_settings()
    if settings.reranker_provider == 'local':
        import torch
        raw = _local_model().predict([(query, c['content']) for c in candidates], activation_fn=torch.nn.Identity())
        scores = [float(x) for x in raw]
        if len(scores) != len(candidates) or any(not math.isfinite(s) for s in scores):
            raise RuntimeError('Incomplete or invalid reranker scores')
    else:
        if not settings.cohere_api_key.strip():
            logger.warning('Cohere key missing; using RRF fallback')
            return fallback(candidates)
        try:
            response = httpx.post('https://api.cohere.com/v2/rerank',
                                  headers={'Authorization': f'Bearer {settings.cohere_api_key}'},
                                  json={'model': settings.cohere_rerank_model, 'query': query,
                                        'documents': [c['content'] for c in candidates], 'top_n': len(candidates)},
                                  timeout=5.0)
            response.raise_for_status()
            scores = [float('-inf')] * len(candidates)
            for item in response.json()['results']:
                index = item['index']
                if not isinstance(index, int) or not 0 <= index < len(candidates):
                    raise ValueError('Invalid reranker index')
                scores[index] = float(item['relevance_score'])
            if any(not math.isfinite(s) for s in scores):
                raise ValueError('Incomplete or invalid reranker scores')
        except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError) as exc:
            logger.warning('Cohere reranking unavailable (%s); using RRF fallback', type(exc).__name__)
            return fallback(candidates)
    ranked = [{**c, 'rerank_score': s, 'ranking_method': 'cross_encoder'} for c, s in zip(candidates, scores)
              if s >= settings.rerank_relevance_threshold]
    return sorted(ranked, key=lambda c: (-c['rerank_score'], c['chunk_id']))[:5]


def confidence_gate(candidates: list[Candidate]) -> list[Candidate]:
    settings = get_settings()
    return [c for c in candidates if (
        c.get('rrf_score', 0) >= settings.min_rrf_score if c.get('ranking_method') in ('rrf', 'rrf_fallback')
        else c.get('rerank_score') is not None and c['rerank_score'] >= settings.min_rerank_score
    )]
