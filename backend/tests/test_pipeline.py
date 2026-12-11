import json
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import app
from backend.services.cache import key, normalize_query
from backend.services.generator import REFUSAL, stream_answer
from backend.services.retriever import fuse


def row(n):
    return {'chunk_id': n, 'content': f'passage {n}'}


def test_weighted_rrf_deduplicates_and_orders():
    result = fuse([row(1), row(2)], [row(2), row(3)], 1, 1, k=60)
    assert [x['chunk_id'] for x in result] == [2, 1, 3]
    assert abs(result[0]['rrf_score'] - (1 / 62 + 1 / 61)) < 1e-9
    assert [x['chunk_id'] for x in fuse([row(1)], [row(2)], 0, 1)] == [2]


def test_cache_normalizes_whitespace_but_preserves_case():
    assert normalize_query('  What\n is   this? ') == 'What is this?'
    assert key('A  b', '1') == key('A b', '1')
    assert key('a b', '1') != key('A b', '1')
    assert key('A b', '1') != key('A b', '2')


def test_empty_context_refuses_without_model():
    assert list(stream_answer('anything', [])) == [REFUSAL]


def events(text):
    result = []
    for block in text.strip().split('\n\n'):
        lines = block.splitlines()
        result.append((lines[0].removeprefix('event: '), json.loads(lines[1].removeprefix('data: '))))
    return result


def test_stream_and_cache_hit():
    source = {**row(7), 'document_title': 'Guide', 'rerank_score': 0.9}
    with patch('backend.services.gateway.check_limit', return_value=(True, 0)), \
         patch('backend.main.cache.get_context', return_value=([source], 'key')), patch('backend.main.cached_sources_visible', return_value=True), \
         patch('backend.main.retrieve') as retrieve, \
         patch('backend.main.stream_answer', return_value=iter(['Fact ', '[1].'])):
        response = TestClient(app).post('/api/v1/chat/stream', json={'query': 'hello'})
    assert response.status_code == 200
    output = events(response.text)
    assert [e[0] for e in output] == ['sources', 'token', 'token', 'meta']
    assert output[0][1]['sources'][0]['citation'] == 1
    assert output[-1][1]['cache_hit'] is True
    retrieve.assert_not_called()


def test_cache_miss_refusal_and_limit():
    with patch('backend.services.gateway.check_limit', return_value=(True, 0)), \
         patch('backend.main.cache.get_context', return_value=(None, 'key')), \
         patch('backend.main.cache.set_context') as set_cache, \
         patch('backend.main.retrieve', return_value=[]):
        response = TestClient(app).post('/api/v1/chat/stream', json={'query': 'unknown'})
    output = events(response.text)
    assert output[1] == ('token', {'text': REFUSAL})
    assert output[-1][1]['cache_hit'] is False
    set_cache.assert_called_once_with('key', [])
    with patch('backend.services.gateway.check_limit', return_value=(False, 5)):
        response = TestClient(app).get('/api/v1/documents')
    assert response.status_code == 429
    assert response.headers['retry-after'] == '5'


def test_api_reranking_filters_and_orders():
    from types import SimpleNamespace
    from backend.services.reranker import rerank

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {'results': [{'index': 0, 'relevance_score': 0.2},
                                {'index': 1, 'relevance_score': 0.9},
                                {'index': 2, 'relevance_score': 0.05}]}

    settings = SimpleNamespace(reranker_provider='api', cohere_api_key='test',
                               cohere_rerank_model='model', rerank_relevance_threshold=0.1)
    with patch('backend.services.reranker.get_settings', return_value=settings), \
         patch('backend.services.reranker.httpx.post', return_value=Response()):
        result = rerank('query', [row(1), row(2), row(3)])
    assert [x['chunk_id'] for x in result] == [2, 1]


def test_stream_reports_generation_error():
    def broken(*args):
        yield 'partial'
        raise RuntimeError('provider failure')

    with patch('backend.services.gateway.check_limit', return_value=(True, 0)), \
         patch('backend.main.cache.get_context', return_value=([{**row(1), 'rerank_score': 0.9}], 'key')), patch('backend.main.cached_sources_visible', return_value=True), \
         patch('backend.main.stream_answer', side_effect=broken):
        response = TestClient(app).post('/api/v1/chat/stream', json={'query': 'hello'})
    assert [name for name, _ in events(response.text)] == ['sources', 'token', 'error', 'meta']


def test_missing_cohere_key_falls_back_without_threshold():
    from types import SimpleNamespace
    from backend.services.reranker import rerank
    candidates = [{**row(i), 'rrf_score': 0.02 / i} for i in range(1, 8)]
    with patch('backend.services.reranker.get_settings', return_value=SimpleNamespace(reranker_provider='api', cohere_api_key='')):
        result = rerank('question', candidates)
    assert [item['chunk_id'] for item in result] == [1, 2, 3, 4, 5]
    assert all(item['rerank_score'] is None and item['ranking_method'] == 'rrf_fallback' for item in result)


def test_gemini_embeddings_batch_task_type_and_dimensions():
    from types import SimpleNamespace
    from backend.services.embeddings import embed_documents, embed_query
    calls = []

    class Client:
        def __init__(self, api_key):
            self.models = self
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def embed_content(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0]) for _ in kwargs['contents']])

    settings = SimpleNamespace(gemini_api_key='key', gemini_embedding_model='model', embedding_dimensions=2)
    with patch('backend.services.embeddings.get_settings', return_value=settings), patch('backend.services.embeddings.genai.Client', Client):
        assert embed_documents(['a'] * 33) == [[0.6, 0.8]] * 33
        assert embed_query('q') == [0.6, 0.8]
    assert [len(call['contents']) for call in calls] == [32, 1, 1]
    assert calls[0]['config'].task_type == 'RETRIEVAL_DOCUMENT'
    assert calls[-1]['config'].task_type == 'RETRIEVAL_QUERY'
    assert calls[0]['config'].output_dimensionality == 2


def test_gemini_streaming_yields_provider_deltas():
    from types import SimpleNamespace
    settings = SimpleNamespace(gemini_api_key='key', gemini_chat_model='model')
    calls = []

    class Client:
        def __init__(self, api_key):
            self.models = self
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def generate_content_stream(self, **kwargs):
            calls.append(kwargs)
            yield SimpleNamespace(text='Hello ', candidates=[])
            yield SimpleNamespace(text='[1]', candidates=[SimpleNamespace(finish_reason=SimpleNamespace(value='STOP'))])

    with patch('backend.services.generator.get_settings', return_value=settings), patch('backend.services.generator.genai.Client', Client):
        assert list(stream_answer('q', [{'content': 'a'}])) == ['Hello ', '[1]']
    assert calls[0]['model'] == 'model'
    assert 'Question: q' in calls[0]['contents']


def test_default_gemini_embedding_model_and_768_dimensions(monkeypatch):
    from types import SimpleNamespace
    from backend.config import Settings
    from backend.services.embeddings import embed_query

    monkeypatch.delenv('GEMINI_EMBEDDING_MODEL', raising=False)
    monkeypatch.delenv('EMBEDDING_DIMENSIONS', raising=False)
    settings = Settings(_env_file=None, gemini_api_key='test')
    assert settings.gemini_embedding_model == 'gemini-embedding-001'
    assert settings.embedding_dimensions == 768
    calls = []

    class Client:
        def __init__(self, api_key):
            self.models = self
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def embed_content(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0] * 768)])

    with patch('backend.services.embeddings.get_settings', return_value=settings), patch('backend.services.embeddings.genai.Client', Client):
        assert len(embed_query('query')) == 768
    assert calls[0]['model'] == 'gemini-embedding-001'
    assert calls[0]['config'].output_dimensionality == 768
    assert calls[0]['config'].task_type == 'RETRIEVAL_QUERY'
