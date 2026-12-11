import json
import hmac
from concurrent.futures import ThreadPoolExecutor
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator, Literal

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from psycopg.rows import dict_row

from backend.config import get_settings
from backend.services import cache
from backend.services.db import close_pool, connect, health_check, open_pool
from backend.services.gateway import gateway, hourly_limit
from backend.services.generator import REFUSAL, rewrite_query, stream_answer
from backend.services.ingestion import ingest
from backend.services.reranker import confidence_gate, ranking_method, rerank
from backend.services.retriever import retrieve, overview_chunks, cached_sources_visible
from backend.services.insights import route_query

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await run_in_threadpool(open_pool)
    try:
        yield
    finally:
        await run_in_threadpool(close_pool)


app = FastAPI(title='DocMind — RAG Document Intelligence', version='2.0.0', lifespan=lifespan)
app.middleware('http')(gateway)


@app.middleware('http')
async def request_timer(request: Request, call_next):
    request.state.started_at = time.perf_counter()
    return await call_next(request)


origins = [item.strip() for item in get_settings().cors_origins.split(',') if item.strip()]
if not origins or '*' in origins:
    origins = ['*']
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False,
                   allow_methods=['*'], allow_headers=['*'], expose_headers=['Retry-After', 'X-Session-Id'])


class HistoryItem(BaseModel):
    role: Literal['user', 'assistant']
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    document_ids: list[int] | None = Field(default=None, max_length=100)
    history: list[HistoryItem] | None = None

    @field_validator('query')
    @classmethod
    def valid_query(cls, value: str) -> str:
        value = cache.normalize_query(value)
        if not value:
            raise ValueError('Query must not be blank')
        return value

    @field_validator('document_ids')
    @classmethod
    def valid_document_ids(cls, value: list[int] | None) -> list[int] | None:
        if value and any(item <= 0 for item in value):
            raise ValueError('Document IDs must be positive')
        return sorted(set(value)) if value else None

    @field_validator('history', mode='before')
    @classmethod
    def recent_history(cls, value: Any) -> Any:
        return value[-6:] if isinstance(value, list) else value


def event(name: str, data: Any) -> str:
    return f'event: {name}\ndata: {json.dumps(data, ensure_ascii=False, default=lambda o: o.isoformat() if isinstance(o, (date, datetime)) else str(o))}\n\n'


@app.get('/health')
def health():
    checks = health_check()
    ok = checks['postgres'] == 'ok' and checks['redis'] == 'ok' and checks['pgvector'] not in ('missing', 'unavailable')
    return JSONResponse(status_code=200 if ok else 503, content={'status': 'ok' if ok else 'unhealthy', 'checks': checks})

@app.get('/api/v1/benchmarks')
def benchmarks():
    path = Path(__file__).resolve().parent / 'data' / 'benchmarks.json'
    try:
        artifact = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(artifact, dict):
            raise ValueError('Benchmark artifact is not an object')
    except (OSError, ValueError):
        logger.warning('Benchmark artifact missing or invalid')
        artifact = {'schema_version': 1, 'status': 'not_run', 'strategies': {}, 'scale': None}
    settings = get_settings()
    live = {'total_documents': None, 'total_chunks': None, 'embedding_model': settings.gemini_embedding_model,
            'chat_model': settings.gemini_chat_model, 'contextual_retrieval_enabled': settings.enable_contextual_retrieval}
    try:
        with connect() as conn, conn.cursor() as cur:
            cur.execute('SELECT (SELECT count(*) FROM documents), (SELECT count(*) FROM chunks)')
            live['total_documents'], live['total_chunks'] = cur.fetchone()
        status = 'ok'
    except Exception:
        logger.warning('Live benchmark counts unavailable', exc_info=True)
        status = 'unavailable'
    return {**artifact, 'live': live, 'live_status': status}


def session_header(request: Request) -> str | None:
    value = request.headers.get('X-Session-Id')
    if value is None:
        value = request.cookies.get('docmind_session_id')
    if value is not None and not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', value):
        raise HTTPException(status_code=400, detail='Invalid X-Session-Id')
    return value


@app.get('/api/v1/documents')
def documents(session_id: str | None = Depends(session_header)):
    with connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute('''SELECT d.id, d.title, d.source_type, d.metadata, d.created_at,
                       d.is_sample, d.session_id, d.expires_at, count(c.id) AS chunk_count FROM documents d
                       LEFT JOIN chunks c ON c.document_id = d.id
                       WHERE (d.is_sample = TRUE OR d.session_id IS NULL OR d.session_id = %s)
                       AND (d.expires_at IS NULL OR d.expires_at > NOW())
                       GROUP BY d.id ORDER BY d.created_at DESC, d.id DESC''', (session_id,))
        return {'documents': cur.fetchall()}


@app.get('/api/v1/documents/{document_id}')
def get_document(document_id: int, session_id: str | None = Depends(session_header)):
    with connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute('''SELECT d.id, d.title, d.source_type, d.metadata, d.created_at,
            d.is_sample, d.session_id, d.expires_at, count(c.id) AS chunk_count FROM documents d
            LEFT JOIN chunks c ON c.document_id=d.id WHERE d.id=%s
            AND (d.is_sample=TRUE OR d.session_id IS NULL OR d.session_id=%s)
            AND (d.expires_at IS NULL OR d.expires_at > NOW()) GROUP BY d.id''', (document_id, session_id))
        row = cur.fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail='Document not found')
        return row


@app.post('/api/v1/documents/ingest', status_code=201, dependencies=[Depends(hourly_limit('ingest'))])
async def ingest_document(request: Request, response: Response, file: UploadFile = File(...), session_id: str | None = Depends(session_header)):
    try:
        # Legacy clients without a header receive a private random session cookie.
        # Stateless clients must retain the cookie or the returned session identifier.
        generated_session = session_id is None
        if generated_session:
            session_id = uuid.uuid4().hex
        limit = get_settings().max_upload_size_mb * 1024 * 1024
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(status_code=413, detail='File exceeds the configured upload size limit')
        def cleanup():
            with connect() as conn, conn.cursor() as cur:
                cur.execute('DELETE FROM documents WHERE expires_at IS NOT NULL AND expires_at < NOW()')
        await run_in_threadpool(cleanup)
        result = await run_in_threadpool(ingest, file.filename or '', data, session_id)
        if result.get('deduplicated'):
            response.status_code = 200
        if generated_session:
            secure = request.url.scheme == 'https' or request.headers.get('x-forwarded-proto', '').split(',')[0].strip().lower() == 'https'
            response.set_cookie('docmind_session_id', session_id, max_age=86400, httponly=True, secure=secure, samesite='lax')
            response.headers['X-Session-Id'] = session_id
            result['session_id'] = session_id
        return result
    except HTTPException:
        raise
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception('Ingestion failed')
        raise HTTPException(status_code=500, detail='Ingestion failed; check server logs and configuration') from exc
    finally:
        await file.close()


@app.delete('/api/v1/documents/{document_id}')
def delete_document(document_id: int, request: Request, session_id: str | None = Depends(session_header)):
    admin = request.headers.get('X-Admin-Api-Key', '')
    expected = get_settings().admin_api_key
    authorized = bool(expected and admin and hmac.compare_digest(admin, expected))
    with connect() as conn, conn.cursor() as cur:
        cur.execute('''SELECT session_id, is_sample FROM documents WHERE id=%s
            AND (expires_at IS NULL OR expires_at > NOW()) FOR UPDATE''', (document_id,))
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail='Document not found')
        owner, sample = row
        if sample or owner is None:
            if not authorized:
                raise HTTPException(status_code=403, detail='Shared documents are read-only')
        elif owner != session_id and not authorized:
            raise HTTPException(status_code=404, detail='Document not found')
        cur.execute('DELETE FROM documents WHERE id=%s', (document_id,))
        cache.bump_epoch(cur, None if sample or owner is None else owner)
    cache.invalidate(None if sample or owner is None else owner)
    return {'deleted': True, 'document_id': document_id}


@app.post('/api/v1/chat/stream', dependencies=[Depends(hourly_limit('chat'))])
def chat_stream(body: ChatRequest, request: Request, session_id: str | None = Depends(session_header)):
    start = getattr(request.state, 'started_at', time.perf_counter())
    rewritten = rewrite_query(body.query, [item.model_dump() for item in body.history]) if body.history else None
    effective_query = cache.normalize_query(rewritten or body.query)
    route, sub_queries = route_query(effective_query)
    sources, cache_key = cache.get_context(effective_query, body.document_ids, session_id, route)
    cache_hit = sources is not None
    retrieval_ms = rerank_ms = 0.0
    try:
        # Epoch updates can fail during Redis outages; revalidate cached chunk visibility.
        if sources and not cached_sources_visible(sources, session_id):
            sources = None
            cache_hit = False
        if sources is None:
            mark = time.perf_counter()
            if route == 'comparison':
                with ThreadPoolExecutor(max_workers=3) as pool:
                    batches = list(pool.map(lambda q: retrieve(q, body.document_ids, session_id), sub_queries or [effective_query]))
                unique = {}
                for batch in batches:
                    for candidate in batch:
                        existing = unique.get(candidate['chunk_id'])
                        if existing is None or candidate.get('rrf_score', 0) > existing.get('rrf_score', 0):
                            unique[candidate['chunk_id']] = candidate
                candidates = sorted(unique.values(), key=lambda c: -c.get('rrf_score', 0))[:30]
            else:
                candidates = retrieve(effective_query, body.document_ids, session_id)
            if route == 'doc_summary':
                ids = body.document_ids or list(dict.fromkeys(c['document_id'] for c in candidates[:5]))
                sources = overview_chunks(session_id, ids) if ids else []
            retrieval_ms = (time.perf_counter() - mark) * 1000
            mark = time.perf_counter()
            if route != 'doc_summary':
                sources = rerank(effective_query, candidates)
            rerank_ms = (time.perf_counter() - mark) * 1000
            # Cache the intentional no-key mode, but retry transient Cohere failures.
            transient_fallback = bool(get_settings().cohere_api_key.strip()) and any(
                c.get('ranking_method') == 'rrf_fallback' for c in sources)
            if not transient_fallback:
                cache.set_context(cache_key, sources)
    except Exception as exc:
        logger.exception('Retrieval or reranking failed')
        raise HTTPException(status_code=503, detail='Retrieval or reranking unavailable; check server logs and configuration') from exc

    method = sources[0].get('ranking_method', ranking_method()) if sources else ranking_method()
    sources = sources if route == 'doc_summary' else confidence_gate(sources)
    refused = not sources

    def generate() -> Iterator[str]:
        numbered = [{**source, 'citation': i} for i, source in enumerate(sources, 1)]
        yield event('sources', {'sources': numbered})
        ttft_ms = None
        emitted: list[str] = []
        try:
            tokens = [REFUSAL] if refused else stream_answer(effective_query, sources)
            for token in tokens:
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - start) * 1000, 2)
                emitted.append(token)
                yield event('token', {'text': token})
        except Exception:
            logger.exception('Generation stream failed')
            yield event('error', {'message': 'Generation failed; please retry.'})
        invalid = sorted({int(n) for n in re.findall(r'\[(\d+)\]', ''.join(emitted))
                          if not 1 <= int(n) <= len(sources)})
        yield event('meta', {'latency_ms': round((time.perf_counter() - start) * 1000, 2),
                             'cache_hit': cache_hit, 'ranking_method': method,
                             'retrieval_ms': round(retrieval_ms, 2), 'rerank_ms': round(rerank_ms, 2),
                             'rewritten_query': rewritten, 'ttft_ms': ttft_ms, 'refused': refused,
                             'invalid_citations': invalid, 'route': route, 'sub_queries': sub_queries})
    return StreamingResponse(generate(), media_type='text/event-stream',
                             headers={'Cache-Control': 'no-cache, no-transform', 'X-Accel-Buffering': 'no'})
