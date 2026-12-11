import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.cache import key
from backend.services.reranker import confidence_gate, rerank
from backend.services.retriever import keyword_search, vector_search


def parse(text):
    return [(lines[0][7:], json.loads(lines[1][6:])) for block in text.strip().split('\n\n') if (lines := block.splitlines())]


def test_scope_cache_keys():
    assert key('question', '0') != key('question', '0', [1])
    assert key('question', '0', [2, 1]) == key('question', '0', [1, 2, 2])
    assert key('question', '0', []) == key('question', '0')


def test_scope_is_parameterized_in_both_queries():
    calls = []
    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def execute(self, sql, params): calls.append((sql, params))
        def fetchall(self): return []
    class Connection:
        def cursor(self, **kwargs): return Cursor()
    @contextmanager
    def connect(): yield Connection()
    with patch('backend.services.retriever.connect', connect), patch('backend.services.retriever.embed_query', return_value=[0.1, 0.2]):
        vector_search('q', document_ids=[2, 7])
        keyword_search('q', document_ids=[2, 7])
    assert all('c.document_id = ANY(%s)' in sql and [2, 7] in params for sql, params in calls)


def test_cohere_rate_limit_and_timeout_fall_back():
    settings = SimpleNamespace(reranker_provider='api', cohere_api_key='key', cohere_rerank_model='model')
    candidates = [{'chunk_id': 1, 'content': 'x', 'rrf_score': 0.03}]
    request = httpx.Request('POST', 'https://api.cohere.com/v2/rerank')
    errors = [httpx.ReadTimeout('timeout', request=request), httpx.HTTPStatusError('rate limit', request=request, response=httpx.Response(429, request=request))]
    with patch('backend.services.reranker.get_settings', return_value=settings):
        for error in errors:
            with patch('backend.services.reranker.httpx.post', side_effect=error):
                assert rerank('q', candidates)[0]['ranking_method'] == 'rrf_fallback'


def test_confidence_gate():
    settings = SimpleNamespace(min_rrf_score=0.02, min_rerank_score=0.2)
    with patch('backend.services.reranker.get_settings', return_value=settings):
        rows = [{'ranking_method': 'rrf_fallback', 'rrf_score': .019}, {'ranking_method': 'rrf_fallback', 'rrf_score': .021},
                {'ranking_method': 'cross_encoder', 'rerank_score': .19}, {'ranking_method': 'cross_encoder', 'rerank_score': .21}]
        assert confidence_gate(rows) == [rows[1], rows[3]]


def test_stream_scope_rewrite_ttft_and_invalid_citation():
    source = {'chunk_id': 1, 'document_id': 7, 'content': 'evidence', 'rerank_score': .9, 'ranking_method': 'cross_encoder'}
    history = [{'role': 'user', 'content': str(i)} for i in range(8)]
    def tokens(*args):
        yield 'Claim ['
        yield '99] and [1].'
    with patch('backend.services.gateway.check_limit', return_value=(True, 0)), \
         patch('backend.main.cache.get_context', return_value=(None, 'key')) as get, \
         patch('backend.main.cache.set_context'), patch('backend.main.retrieve', return_value=[source]) as retrieve, \
         patch('backend.main.rerank', return_value=[source]), \
         patch('backend.main.rewrite_query', return_value='Standalone question') as rewrite, \
         patch('backend.main.stream_answer', side_effect=tokens):
        response = TestClient(app).post('/api/v1/chat/stream', json={'query': 'What about it?', 'document_ids': [7, 7], 'history': history})
    assert response.status_code == 200
    assert len(rewrite.call_args.args[1]) == 6
    get.assert_called_once_with('Standalone question', [7], None, 'fact_lookup')
    retrieve.assert_called_once_with('Standalone question', [7], None)
    meta = parse(response.text)[-1][1]
    assert meta['rewritten_query'] == 'Standalone question'
    assert meta['ttft_ms'] is not None and meta['ttft_ms'] >= 0
    assert meta['refused'] is False and meta['invalid_citations'] == [99]


def test_confidence_refusal_skips_generation():
    source = {'chunk_id': 1, 'content': 'weak', 'ranking_method': 'cross_encoder', 'rerank_score': 0.01}
    with patch('backend.services.gateway.check_limit', return_value=(True, 0)), \
         patch('backend.main.cache.get_context', return_value=([source], 'key')), patch('backend.main.cached_sources_visible', return_value=True), \
         patch('backend.main.stream_answer') as generate:
        response = TestClient(app).post('/api/v1/chat/stream', json={'query': 'q'})
    output = parse(response.text)
    assert output[0][1]['sources'] == []
    assert output[-1][1]['refused'] is True and output[-1][1]['ttft_ms'] is not None
    generate.assert_not_called()


def test_cors_preflight_does_not_require_redis():
    response = TestClient(app).options('/api/v1/chat/stream', headers={'Origin': 'https://example.com', 'Access-Control-Request-Method': 'POST', 'Access-Control-Request-Headers': 'content-type'})
    assert response.status_code == 200
    assert response.headers['access-control-allow-origin'] in ('*', 'https://example.com')


def test_pool_initializes_schema_and_closes():
    from backend.services import db
    calls = []
    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def execute(self, sql, *args): calls.append(sql)
    class Connection:
        def cursor(self): return Cursor()
    class Pool:
        check_connection = staticmethod(lambda conn: None)
        def __init__(self, **kwargs):
            calls.append(kwargs)
        def open(self, **kwargs): calls.append('open')
        def close(self): calls.append('close')
        @contextmanager
        def connection(self): yield Connection()
    settings = SimpleNamespace(database_url='postgresql://test', db_pool_min_size=1, db_pool_max_size=3)
    with patch('backend.services.db.ConnectionPool', Pool), patch('backend.services.db.get_settings', return_value=settings):
        db.open_pool()
        with db.connect() as conn:
            assert isinstance(conn, Connection)
        db.close_pool()
    assert calls[0]['kwargs']['prepare_threshold'] is None
    assert any(isinstance(item, str) and 'CREATE EXTENSION IF NOT EXISTS vector' in item and 'vector(768)' in item for item in calls)
    assert calls[-1] == 'close'


def test_rewrite_failure_falls_back_to_original_query():
    from backend.services.generator import rewrite_query
    settings = SimpleNamespace(gemini_api_key='key', gemini_chat_model='gemini-3.5-flash-lite')
    with patch('backend.services.generator.get_settings', return_value=settings), patch('backend.services.generator.genai.Client', side_effect=RuntimeError('offline')):
        assert rewrite_query('question', [{'role': 'user', 'content': 'previous'}]) is None


def test_fallback_is_streamed_and_not_cached():
    candidates = [{'chunk_id': 1, 'document_id': 1, 'content': 'text', 'rrf_score': .03}]
    fallback = [{**candidates[0], 'ranking_method': 'rrf_fallback', 'rerank_score': None}]
    with patch('backend.services.gateway.check_limit', return_value=(True, 0)), \
         patch('backend.main.get_settings', return_value=SimpleNamespace(cohere_api_key='key')), \
         patch('backend.main.cache.get_context', return_value=(None, 'cache-key')), \
         patch('backend.main.cache.set_context') as store, \
         patch('backend.main.retrieve', return_value=candidates), \
         patch('backend.main.rerank', return_value=fallback), \
         patch('backend.main.stream_answer', return_value=iter(['supported [1]'])):
        response = TestClient(app).post('/api/v1/chat/stream', json={'query': 'question'})
    output = parse(response.text)
    assert output[0][1]['sources'][0]['ranking_method'] == 'rrf_fallback'
    assert output[-1][1]['ranking_method'] == 'rrf_fallback'
    assert output[-1][1]['refused'] is False
    store.assert_not_called()


def test_no_key_fallback_is_cacheable():
    source = {'chunk_id': 1, 'document_id': 1, 'content': 'text', 'rrf_score': .03,
              'ranking_method': 'rrf_fallback', 'rerank_score': None}
    with patch('backend.services.gateway.check_limit', return_value=(True, 0)), \
         patch('backend.main.get_settings', return_value=SimpleNamespace(cohere_api_key='')), \
         patch('backend.main.cache.get_context', return_value=(None, 'cache-key')), \
         patch('backend.main.cache.set_context') as store, \
         patch('backend.main.retrieve', return_value=[source]), \
         patch('backend.main.rerank', return_value=[source]), \
         patch('backend.main.stream_answer', return_value=iter(['answer [1]'])):
        response = TestClient(app).post('/api/v1/chat/stream', json={'query': 'question'})
    assert response.status_code == 200
    store.assert_called_once_with('cache-key', [source])
