import json
import logging
import time
from datetime import date, datetime
from typing import Any, Iterator

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from psycopg.rows import dict_row

from backend.services import cache
from backend.services.db import connect, health_check
from backend.services.gateway import gateway
from backend.services.generator import stream_answer
from backend.services.ingestion import MAX_FILE_BYTES, ingest
from backend.services.reranker import ranking_method, rerank
from backend.services.retriever import retrieve

app = FastAPI(title='DocMind — RAG Document Intelligence', version='2.0.0')
app.middleware('http')(gateway)
logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)

    @field_validator('query')
    @classmethod
    def valid_query(cls, value: str) -> str:
        value = cache.normalize_query(value)
        if not value:
            raise ValueError('Query must not be blank')
        return value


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
def chat_stream(body: ChatRequest):
    start = time.perf_counter()
    sources, cache_key = cache.get_context(body.query)
    cache_hit = sources is not None
    retrieval_ms = rerank_ms = 0.0
    try:
        if sources is None:
            mark = time.perf_counter()
            candidates = retrieve(body.query)
            retrieval_ms = (time.perf_counter() - mark) * 1000
            mark = time.perf_counter()
            sources = rerank(body.query, candidates)
            rerank_ms = (time.perf_counter() - mark) * 1000
            cache.set_context(cache_key, sources)
    except Exception as exc:
        logger.exception('Retrieval or reranking failed')
        raise HTTPException(status_code=503, detail='Retrieval or reranking unavailable; check server logs and configuration') from exc

    def generate() -> Iterator[str]:
        numbered = [{**source, 'citation': i} for i, source in enumerate(sources, 1)]
        yield event('sources', {'sources': numbered})
        try:
            for token in stream_answer(body.query, sources):
                yield event('token', {'text': token})
        except Exception:
            logger.exception('Generation stream failed')
            yield event('error', {'message': 'Generation failed; please retry.'})
        yield event('meta', {'latency_ms': round((time.perf_counter() - start) * 1000, 2),
                                 'cache_hit': cache_hit, 'ranking_method': sources[0].get('ranking_method', ranking_method()) if sources else ranking_method(), 'retrieval_ms': round(retrieval_ms, 2),
                                 'rerank_ms': round(rerank_ms, 2)})
    return StreamingResponse(generate(), media_type='text/event-stream',
                             headers={'Cache-Control': 'no-cache, no-transform', 'X-Accel-Buffering': 'no'})
