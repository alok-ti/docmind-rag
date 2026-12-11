import json
import logging
import re
import time
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator, Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from psycopg.rows import dict_row

from backend.config import get_settings
from backend.services import cache
from backend.services.db import close_pool, connect, health_check, open_pool
from backend.services.gateway import gateway
from backend.services.generator import REFUSAL, rewrite_query, stream_answer
from backend.services.ingestion import MAX_FILE_BYTES, ingest
from backend.services.reranker import confidence_gate, ranking_method, rerank
from backend.services.retriever import retrieve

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
                   allow_methods=['*'], allow_headers=['*'])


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

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # ya apna exact Vercel URL, e.g. ["https://docmind.vercel.app"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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


@app.get('/api/v1/documents')
def documents():
    with connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute('''SELECT d.id, d.title, d.source_type, d.metadata, d.created_at,
                       count(c.id) AS chunk_count FROM documents d
                       LEFT JOIN chunks c ON c.document_id = d.id
                       GROUP BY d.id ORDER BY d.created_at DESC, d.id DESC''')
        return {'documents': cur.fetchall()}


@app.post('/api/v1/documents/ingest', status_code=201)
async def ingest_document(file: UploadFile = File(...)):
    try:
        data = await file.read(MAX_FILE_BYTES + 1)
        return await run_in_threadpool(ingest, file.filename or '', data)
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception('Ingestion failed')
        raise HTTPException(status_code=500, detail='Ingestion failed; check server logs and configuration') from exc
    finally:
        await file.close()


@app.post('/api/v1/chat/stream')
def chat_stream(body: ChatRequest, request: Request):
    start = getattr(request.state, 'started_at', time.perf_counter())
    rewritten = rewrite_query(body.query, [item.model_dump() for item in body.history]) if body.history else None
    effective_query = cache.normalize_query(rewritten or body.query)
    sources, cache_key = cache.get_context(effective_query, body.document_ids)
    cache_hit = sources is not None
    retrieval_ms = rerank_ms = 0.0
    try:
        if sources is None:
            mark = time.perf_counter()
            candidates = retrieve(effective_query, body.document_ids)
            retrieval_ms = (time.perf_counter() - mark) * 1000
            mark = time.perf_counter()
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
    sources = confidence_gate(sources)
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
                             'invalid_citations': invalid})
    return StreamingResponse(generate(), media_type='text/event-stream',
                             headers={'Cache-Control': 'no-cache, no-transform', 'X-Accel-Buffering': 'no'})
