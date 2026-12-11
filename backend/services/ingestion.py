from pathlib import Path
import hashlib
import json
import logging

from psycopg.types.json import Jsonb

from backend.config import get_settings
from backend.services.chunker import split_document
from backend.services.contextualizer import contextualize, indexed_text
from backend.services.db import connect
from backend.services.embeddings import embed_documents
from backend.services.insights import insights
from backend.services.cache import bump_epoch

# Historical constant retained for imports; HTTP reads the configured maximum.
MAX_FILE_BYTES = 5 * 1024 * 1024


def find_duplicate(cur, content_hash: str, session_id: str | None) -> dict | None:
    cur.execute('''SELECT d.id, d.title, (SELECT count(*) FROM chunks c WHERE c.document_id=d.id)
        FROM documents d WHERE d.content_hash=%s AND
        (d.is_sample=TRUE OR d.session_id IS NULL OR d.session_id=%s)
        AND (d.expires_at IS NULL OR d.expires_at > NOW()) ORDER BY d.id LIMIT 1''', (content_hash, session_id))
    row = cur.fetchone()
    return {'document_id': row[0], 'title': row[1], 'chunks': row[2], 'deduplicated': True} if row else None


def ingest(filename: str, data: bytes, session_id: str | None = None, is_sample: bool = False) -> dict:
    if session_id is None and not is_sample:
        raise ValueError('Non-sample documents require a session')
    filename = Path(filename).name
    source_type = Path(filename).suffix.lower().lstrip('.')
    if source_type not in {'pdf', 'md', 'txt'}:
        raise ValueError('Supported file types: pdf, md, txt')
    if len(data) > get_settings().max_upload_size_mb * 1024 * 1024:
        raise ValueError('File exceeds the configured size limit')
    digest = hashlib.sha256(data).hexdigest()
    title = Path(filename).stem
    with connect() as conn, conn.cursor() as cur:
        duplicate = find_duplicate(cur, digest, session_id)
        if duplicate:
            return duplicate
    text, chunks = split_document(data, source_type, get_settings().chunk_max_tokens)
    if not chunks:
        raise ValueError('Document has no extractable text')
    try:
        prefixes = contextualize(title, text, chunks)
        if len(prefixes) != len(chunks):
            raise ValueError('Invalid contextualization result count')
    except Exception:
        logging.getLogger(__name__).warning('Contextualization unavailable; indexing raw document', exc_info=True)
        prefixes = [None] * len(chunks)
    try:
        generated_insights = insights(title, text)
    except Exception:
        logging.getLogger(__name__).warning('Document insights unavailable', exc_info=True)
        generated_insights = {}
    metadata = {'filename': filename, 'offset_basis': 'extracted_text', **generated_insights}
    vectors = embed_documents([indexed_text(prefix, c.content) for c, prefix in zip(chunks, prefixes)])
    if len(vectors) != len(chunks):
        raise ValueError('Incomplete embedding response')
    with connect() as conn, conn.cursor() as cur:
        # Same-session concurrent writes serialize for duplicate/version checks.
        cur.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))', ('docmind-ingest:' + (session_id or 'global'),))
        duplicate = find_duplicate(cur, digest, session_id)
        if duplicate:
            return duplicate
        if session_id:
            cur.execute('DELETE FROM documents WHERE session_id=%s AND is_sample=FALSE AND title=%s', (session_id, title))
        cur.execute('''INSERT INTO documents (title, source_type, metadata, content_hash, session_id, is_sample, expires_at)
            VALUES (%s,%s,%s,%s,%s,%s,CASE WHEN %s THEN NULL ELSE NOW() + INTERVAL '24 hours' END) RETURNING id''',
            (title, source_type, Jsonb(metadata), digest, session_id, is_sample, is_sample))
        document_id = cur.fetchone()[0]
        cur.executemany('''INSERT INTO chunks (document_id, chunk_index, section_heading, page_number, content, char_start, char_end, embedding, context_prefix)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s)''',
            [(document_id, i, c.section_heading, c.page_number, c.content, c.char_start, c.char_end, json.dumps(v), prefix)
             for i, (c, v, prefix) in enumerate(zip(chunks, vectors, prefixes))])
        bump_epoch(cur, session_id)
    from backend.services.cache import invalidate
    invalidate(session_id)
    return {'document_id': document_id, 'title': title, 'chunks': len(chunks), 'deduplicated': False}
