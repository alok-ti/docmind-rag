"""Cross-encoder reranking; local logits and Cohere relevance scores use different scales."""
from functools import lru_cache
import math
from typing import Any

import httpx

from backend.config import get_settings
from backend.services.retriever import Candidate


@lru_cache(maxsize=1)
def _local_model() -> Any:
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError('Install requirements-local.txt for the local reranker') from exc
    return CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512)


def ranking_method() -> str:
    settings = get_settings()
    return 'rrf' if settings.reranker_provider == 'api' and not settings.cohere_api_key.strip() else 'cross_encoder'


def rerank(query: str, candidates: list[Candidate]) -> list[Candidate]:
    if not candidates:
        return []
    settings = get_settings()
    if settings.reranker_provider == 'local':
        import torch
        raw = _local_model().predict([(query, c['content']) for c in candidates], activation_fn=torch.nn.Identity())
        scores = [float(x) for x in raw]
    else:
        if not settings.cohere_api_key.strip():
            # RRF scores are not cross-encoder relevance scores; no threshold applies.
            return [{**c, 'rerank_score': None, 'ranking_method': 'rrf'} for c in candidates[:5]]
        response = httpx.post('https://api.cohere.com/v2/rerank',
                              headers={'Authorization': f'Bearer {settings.cohere_api_key}'},
                              json={'model': settings.cohere_rerank_model, 'query': query,
                                    'documents': [c['content'] for c in candidates], 'top_n': len(candidates)},
                              timeout=30.0)
        response.raise_for_status()
        results = response.json()['results']
        scores = [float('-inf')] * len(candidates)
        for item in results:
            index = item['index']
            if not isinstance(index, int) or not 0 <= index < len(candidates):
                raise RuntimeError('Invalid reranker response')
            scores[index] = float(item['relevance_score'])
    if len(scores) != len(candidates) or any(not math.isfinite(s) for s in scores):
        raise RuntimeError('Incomplete or invalid reranker scores')
    ranked = [{**c, 'rerank_score': s, 'ranking_method': 'cross_encoder'} for c, s in zip(candidates, scores)
              if s >= settings.rerank_relevance_threshold]
    return sorted(ranked, key=lambda c: (-c['rerank_score'], c['chunk_id']))[:5]
