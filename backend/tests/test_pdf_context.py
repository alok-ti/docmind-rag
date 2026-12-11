from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf

from backend.services.chunker import ENCODING, split_document
from backend.services.contextualizer import contextualize, indexed_text


def pdf_fixture() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), 'Incident Table', fontsize=18)
    page.insert_text((50, 75), 'Severity timing policy', fontsize=10)
    # Draw a ruled table recognizable by pdfplumber.
    for x in (50, 180, 310):
        page.draw_line((x, 100), (x, 175))
    for y in (100, 125, 150, 175):
        page.draw_line((50, y), (310, y))
    for y, left, right in [(117, 'Level', 'Minutes'), (142, 'SEV1', '5'), (167, 'SEV2', '30')]:
        page.insert_text((58, y), left, fontsize=10)
        page.insert_text((188, y), right, fontsize=10)
    page = doc.new_page()
    page.insert_text((50, 50), 'Recovery', fontsize=18)
    page.insert_text((50, 75), 'Check health before closing.', fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def test_pdf_page_table_and_offsets():
    text, chunks = split_document(pdf_fixture(), 'pdf', 100)
    assert {c.page_number for c in chunks} == {1, 2}
    table = next(c for c in chunks if '| SEV1 | 5 |' in c.content)
    assert '| Level | Minutes |' in table.content and '| SEV2 | 30 |' in table.content
    assert table.page_number == 1
    assert any(c.section_heading == 'Recovery' and c.page_number == 2 for c in chunks)
    for chunk in chunks:
        assert text[chunk.char_start:chunk.char_end] == chunk.content


def test_large_markdown_table_splits_only_between_rows():
    data = ('# Table\n\n| Header | Value |\n| --- | --- |\n' + ''.join(f'| row{i} | data{i} |\n' for i in range(30))).encode()
    text, chunks = split_document(data, 'md', 25)
    tables = [c for c in chunks if c.content.lstrip().startswith('|')]
    assert len(tables) > 1
    assert all(all(line.startswith('|') and line.endswith('|') for line in c.content.strip().splitlines()) for c in tables)
    assert all(text[c.char_start:c.char_end] == c.content for c in chunks)
    assert all(len(ENCODING.encode(c.content)) <= 25 for c in tables)


def test_contextualizer_provider_failure_falls_back():
    _, chunks = split_document(b'# Title\n\nHello world.', 'md')
    settings = SimpleNamespace(enable_contextual_retrieval=True, gemini_api_key='test', contextual_max_concurrency=3, gemini_chat_model='gemini-3.5-flash-lite')
    with patch('backend.services.contextualizer.get_settings', return_value=settings), \
         patch('backend.services.contextualizer.genai.Client', side_effect=TimeoutError('offline')), \
         patch('backend.services.contextualizer.time.sleep'):
        assert contextualize('Title', 'Hello world.', chunks) == [None] * len(chunks)
    assert indexed_text(None, 'raw') == 'raw'
    assert indexed_text('context', 'raw') == 'context\n\nraw'


def test_ingestion_embeds_context_but_stores_raw():
    from backend.services.ingestion import ingest
    calls = []
    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def execute(self, sql, values): calls.append(('document', values))
        def fetchone(self): return (7,)
        def executemany(self, sql, values): calls.append(('chunks', sql, values))
    class Conn:
        def cursor(self): return Cursor()
    @contextmanager
    def connection(): yield Conn()
    vectors = [[1.0] * 768]
    with patch('backend.services.ingestion.find_duplicate', return_value=None), patch('backend.services.ingestion.insights', return_value={}), \
         patch('backend.services.ingestion.contextualize', return_value=['situated context']), \
         patch('backend.services.ingestion.embed_documents', return_value=vectors) as embed, \
         patch('backend.services.ingestion.connect', connection), \
         patch('backend.services.cache.invalidate'):
        result = ingest('doc.md', b'# Title\n\nSome text.', 'test-session')
    assert result['chunks'] == 1
    assert embed.call_args.args[0][0].startswith('situated context\n\n')
    insert = next(call for call in calls if call[0] == 'chunks')
    assert 'context_prefix' in insert[1]
    assert insert[2][0][4] == '# Title\n\nSome text.'
    assert insert[2][0][-1] == 'situated context'


def test_benchmark_api_preserves_not_run_and_live_stats():
    from fastapi.testclient import TestClient
    from backend.main import app
    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def execute(self, sql): assert 'count(*)' in sql
        def fetchone(self): return (8, 40)
    class Conn:
        def cursor(self): return Cursor()
    @contextmanager
    def connection(): yield Conn()
    with patch('backend.services.gateway.check_limit', return_value=(True, 0)), patch('backend.main.connect', connection):
        response = TestClient(app).get('/api/v1/benchmarks')
    assert response.status_code == 200
    assert response.json()['schema_version'] == 1
    assert response.json()['live']['total_documents'] == 8
    assert response.json()['live']['total_chunks'] == 40
    assert 'contextual_retrieval_enabled' in response.json()['live']


def test_ingestion_continues_if_context_service_itself_raises():
    from backend.services.ingestion import ingest
    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def execute(self, *args): pass
        def fetchone(self): return (1,)
        def executemany(self, *args): pass
    class Conn:
        def cursor(self): return Cursor()
    @contextmanager
    def connection(): yield Conn()
    with patch('backend.services.ingestion.find_duplicate', return_value=None), patch('backend.services.ingestion.insights', return_value={}), \
         patch('backend.services.ingestion.contextualize', side_effect=RuntimeError('provider failure')), \
         patch('backend.services.ingestion.embed_documents', return_value=[[1.0] * 768]) as embed, \
         patch('backend.services.ingestion.connect', connection), patch('backend.services.cache.invalidate'):
        assert ingest('doc.md', b'# Title\n\nRaw text.', 'test-session')['chunks'] == 1
    assert embed.call_args.args[0] == ['# Title\n\nRaw text.']


def test_context_call_limit_is_three():
    import threading
    import time
    from backend.services.chunker import Chunk
    lock = threading.Lock()
    state = {'active': 0, 'maximum': 0}
    class Client:
        def __init__(self, **kwargs): self.models = self
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def generate_content(self, **kwargs):
            with lock:
                state['active'] += 1
                state['maximum'] = max(state['maximum'], state['active'])
            time.sleep(.01)
            with lock: state['active'] -= 1
            return SimpleNamespace(text='Relevant context.')
    settings = SimpleNamespace(enable_contextual_retrieval=True, gemini_api_key='test', contextual_max_concurrency=3, gemini_chat_model='gemini-3.5-flash-lite')
    chunks = [Chunk('text', None, None, 0, 4) for _ in range(10)]
    with patch('backend.services.contextualizer.get_settings', return_value=settings), patch('backend.services.contextualizer.genai.Client', Client):
        result = contextualize('title', 'text', chunks)
    assert result == ['Relevant context.'] * 10
    assert 1 <= state['maximum'] <= 3
