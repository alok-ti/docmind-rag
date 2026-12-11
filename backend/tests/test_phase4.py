import json
from contextlib import contextmanager
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import app
from backend.services.cache import key
from backend.services.insights import route_query
from backend.services.ingestion import ingest
from backend.services.retriever import keyword_search, vector_search


def events(response):
    return {lines[0][7:]: json.loads(lines[1][6:]) for block in response.text.strip().split('\n\n') if (lines := block.splitlines())}


def test_routes_and_scoped_cache_keys():
    route, sub = route_query('Compare SEV1 vs SEV2')
    assert route == 'comparison' and len(sub) >= 2
    assert route_query('Summarize this document')[0] == 'doc_summary'
    assert route_query('What is the policy?')[0] == 'fact_lookup'
    assert key('q', '0', session_id='a') != key('q', '0', session_id='b')
    assert key('q', '0', session_id='a', route='comparison') != key('q', '0', session_id='a')


def test_sql_scope_is_parameterized_on_both_retrievers():
    calls = []
    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def execute(self, sql, args): calls.append((sql, args))
        def fetchall(self): return []
    class Conn:
        def cursor(self, **kw): return Cursor()
    @contextmanager
    def connection(): yield Conn()
    with patch('backend.services.retriever.connect', connection), patch('backend.services.retriever.embed_query', return_value=[0.1]):
        vector_search('q', document_ids=[12], session_id='sessionA')
        keyword_search('q', document_ids=[12], session_id='sessionA')
    for sql, args in calls:
        assert 'd.session_id = %s' in sql and 'd.expires_at > NOW()' in sql
        assert 'sessionA' in args and [12] in args


def test_duplicate_skips_all_work():
    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def execute(self, sql, args): self.sql, self.args = sql, args
        def fetchone(self): return (42, 'existing', 5)
    class Conn:
        def cursor(self): return Cursor()
    @contextmanager
    def connection(): yield Conn()
    with patch('backend.services.ingestion.connect', connection), patch('backend.services.ingestion.split_document') as split, patch('backend.services.ingestion.embed_documents') as embed:
        result = ingest('doc.txt', b'hello', 'sessionA')
    assert result == {'document_id': 42, 'title': 'existing', 'chunks': 5, 'deduplicated': True}
    split.assert_not_called()
    embed.assert_not_called()


def test_routes_in_stream_and_subqueries_deduplicated():
    src = {'chunk_id': 1, 'document_id': 7, 'content': 'evidence', 'rrf_score': .03}
    ranked = [{**src, 'ranking_method': 'rrf_fallback', 'rerank_score': None}]
    with patch('backend.services.gateway.check_limit', return_value=(True, 0)), \
         patch('backend.services.gateway.client', side_effect=RuntimeError('offline')), \
         patch('backend.main.cache.get_context', return_value=(None, 'key')), patch('backend.main.cache.set_context'), \
         patch('backend.main.retrieve', return_value=[src]) as retrieve, patch('backend.main.rerank', return_value=ranked) as rerank, \
         patch('backend.main.stream_answer', return_value=iter(['Answer [1]'])):
        response = TestClient(app).post('/api/v1/chat/stream', headers={'X-Session-Id': 'a'}, json={'query': 'Compare SEV1 vs SEV2'})
    assert response.status_code == 200
    assert events(response)['meta']['route'] == 'comparison'
    assert len(events(response)['meta']['sub_queries']) >= 2
    assert retrieve.call_count >= 2
    assert len(rerank.call_args.args[1]) == 1
    assert all(call.args[2] == 'a' for call in retrieve.call_args_list)


def test_limits_fail_open_and_return_retry_after():
    class Redis:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def eval(self, *args): return [0, 60000]
    with patch('backend.services.gateway.check_limit', return_value=(True, 0)), patch('backend.services.gateway.client', return_value=Redis()):
        response = TestClient(app).post('/api/v1/chat/stream', headers={'X-Forwarded-For': '1.2.3.4'}, json={'query': 'q'})
    assert response.status_code == 429 and response.headers['Retry-After'] == '60'
    with patch('backend.services.gateway.check_limit', return_value=(True, 0)), patch('backend.services.gateway.client', side_effect=RuntimeError('offline')), \
         patch('backend.main.cache.get_context', return_value=([], None)):
        assert TestClient(app).post('/api/v1/chat/stream', json={'query': 'q'}).status_code == 200


def test_upload_guard_and_invalid_session():
    with patch('backend.services.gateway.check_limit', return_value=(True, 0)), patch('backend.services.gateway.client', side_effect=RuntimeError('offline')):
        client = TestClient(app)
        assert client.get('/api/v1/documents', headers={'X-Session-Id': '../invalid'}).status_code == 400
        response = client.post('/api/v1/documents/ingest', headers={'X-Session-Id': 'a'}, files={'file': ('x.txt', b'x' * (5 * 1024 * 1024 + 1))})
        assert response.status_code == 413


def test_overview_stream_preserves_summary_route():
    src = {'chunk_id': 7, 'document_id': 12, 'content': 'intro', 'ranking_method': 'summary', 'rerank_score': None,
           'document_metadata': {'summary': ['first', 'second', 'third']}}
    with patch('backend.services.gateway.check_limit', return_value=(True, 0)), patch('backend.services.gateway.client', side_effect=RuntimeError('offline')), \
         patch('backend.main.cache.get_context', return_value=(None, None)), patch('backend.main.cache.set_context'), \
         patch('backend.main.retrieve', return_value=[src]), patch('backend.main.overview_chunks', return_value=[src]) as overview, \
         patch('backend.main.rerank') as rerank, patch('backend.main.stream_answer', return_value=iter(['Overview [1]'])):
        response = TestClient(app).post('/api/v1/chat/stream', headers={'X-Session-Id': 'a'}, json={'query': 'Summarize this document', 'document_ids': [12]})
    assert response.status_code == 200
    assert events(response)['meta']['route'] == 'doc_summary'
    assert events(response)['sources']['sources'][0]['document_metadata']['summary'][0] == 'first'
    overview.assert_called_once_with('a', [12])
    rerank.assert_not_called()


def test_delete_blocks_other_sessions_and_shared_docs():
    data = {'row': ('owner', False), 'deleted': False}
    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def execute(self, sql, args):
            if sql.startswith('DELETE'): data['deleted'] = True
        def fetchone(self): return data['row']
    class Conn:
        def cursor(self): return Cursor()
    @contextmanager
    def connection(): yield Conn()
    with patch('backend.services.gateway.check_limit', return_value=(True, 0)), patch('backend.main.connect', connection), patch('backend.main.cache.invalidate') as invalidated:
        client = TestClient(app)
        assert client.delete('/api/v1/documents/1', headers={'X-Session-Id': 'other'}).status_code == 404
        data['row'] = (None, True)
        assert client.delete('/api/v1/documents/1', headers={'X-Session-Id': 'other'}).status_code == 403
        assert not data['deleted']
        data['row'] = ('owner', False)
        assert client.delete('/api/v1/documents/1', headers={'X-Session-Id': 'owner'}).status_code == 200
        invalidated.assert_called_once_with('owner')


def test_headerless_upload_gets_private_persistent_cookie():
    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def execute(self, *args): pass
    class Conn:
        def cursor(self): return Cursor()
    @contextmanager
    def connection(): yield Conn()
    with patch('backend.services.gateway.check_limit', return_value=(True, 0)), \
         patch('backend.services.gateway.client', side_effect=RuntimeError('offline')), \
         patch('backend.main.connect', connection), \
         patch('backend.main.ingest', return_value={'document_id': 1, 'title': 'doc', 'chunks': 1, 'deduplicated': False}) as save, \
         patch('backend.main.cache.get_context', return_value=([], None)) as cache:
        client = TestClient(app)
        response = client.post('/api/v1/documents/ingest', files={'file': ('doc.txt', b'hello')})
        assert response.status_code == 201
        session = response.headers['X-Session-Id']
        assert len(session) == 32 and response.json()['session_id'] == session
        assert 'HttpOnly' in response.headers['set-cookie']
        assert save.call_args.args[2] == session
        assert client.post('/api/v1/chat/stream', json={'query': 'what is it?'}).status_code == 200
        assert cache.call_args.args[2] == session
        other = TestClient(app)
        assert other.post('/api/v1/chat/stream', json={'query': 'what is it?'}).status_code == 200
        assert cache.call_args.args[2] is None


def test_stale_cached_chunks_are_retrieved_again():
    stale = {'chunk_id': 22, 'document_id': 1, 'content': 'deleted text', 'ranking_method': 'rrf_fallback', 'rrf_score': .03}
    with patch('backend.services.gateway.check_limit', return_value=(True, 0)), \
         patch('backend.services.gateway.client', side_effect=RuntimeError('offline')), \
         patch('backend.main.cache.get_context', return_value=([stale], 'key')), \
         patch('backend.main.cached_sources_visible', return_value=False) as visible, \
         patch('backend.main.retrieve', return_value=[]) as retrieve, \
         patch('backend.main.rerank', return_value=[]), patch('backend.main.cache.set_context'):
        response = TestClient(app).post('/api/v1/chat/stream', headers={'X-Session-Id': 'a'}, json={'query': 'What happened?'})
    assert response.status_code == 200
    assert events(response)['sources']['sources'] == []
    assert not events(response)['meta']['cache_hit']
    visible.assert_called_once_with([stale], 'a')
    retrieve.assert_called_once()


def test_cache_visibility_checks_session_and_expiry():
    from backend.services.retriever import cached_sources_visible
    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def execute(self, sql, args):
            assert 'd.session_id = %s' in sql and 'd.expires_at > NOW()' in sql
            assert args[1] == 'a'
        def fetchall(self): return [(1,)]
    class Conn:
        def cursor(self): return Cursor()
    @contextmanager
    def connection(): yield Conn()
    with patch('backend.services.retriever.connect', connection):
        assert cached_sources_visible([{'chunk_id': 1}], 'a')
        assert not cached_sources_visible([{'chunk_id': 1}, {'chunk_id': 2}], 'a')


def test_seed_backfill_requires_matching_covered_content():
    from backend.scripts.seed_docs import mark_existing_seed
    queries = []
    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def execute(self, sql, args):
            self.sql = sql
            queries.append((sql, args))
        def fetchall(self):
            if 'SELECT id' in self.sql: return [(7,)]
            return [('old content', 0, 11)]
    class Conn:
        def cursor(self): return Cursor()
    @contextmanager
    def connection(): yield Conn()
    with patch('backend.scripts.seed_docs.connect', connection), patch('backend.scripts.seed_docs.invalidate'):
        assert mark_existing_seed('sample.md', b'new content')
    assert next(args for sql, args in queries if 'UPDATE documents SET is_sample' in sql)[0] is False  # Never claim an edited file is the existing document.
    queries.clear()
    with patch('backend.scripts.seed_docs.connect', connection), patch('backend.scripts.seed_docs.invalidate'):
        assert mark_existing_seed('sample.md', b'old content')
    assert next(args for sql, args in queries if 'UPDATE documents SET is_sample' in sql)[0] is True


def test_transactional_epoch_prevents_stale_cache_after_redis_outage():
    from backend.services import cache
    epochs = {'global': 0, 'session:a': 0}
    values = {}
    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def execute(self, sql, args): self.scopes = args[0]
        def fetchall(self): return [(scope, epochs[scope]) for scope in self.scopes if scope in epochs]
    class Conn:
        def cursor(self): return Cursor()
    @contextmanager
    def connection(): yield Conn()
    class Redis:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def get(self, key): return values.get(key)
        def set(self, key, value, ex): values[key] = value
    with patch('backend.services.cache.connect', connection), patch('backend.services.cache.client', return_value=Redis()):
        value, old_key = cache.get_context('q', session_id='a')
        assert value is None
        cache.set_context(old_key, [{'chunk_id': 1}])
        assert cache.get_context('q', session_id='a')[0] == [{'chunk_id': 1}]
        # A document transaction committed while Redis INCR was unavailable.
        epochs['session:a'] += 1
        value, new_key = cache.get_context('q', session_id='a')
        assert old_key != new_key and value is None
        epochs['global'] += 1
        assert cache.get_context('q', session_id='a')[1] != new_key
