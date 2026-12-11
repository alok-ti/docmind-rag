from pathlib import Path
import json
import logging

from psycopg.types.json import Jsonb

from backend.config import get_settings
from backend.services.chunker import split_document
from backend.services.contextualizer import contextualize, indexed_text
from backend.services.db import connect
from backend.services.embeddings import embed_documents

MAX_FILE_BYTES = 20 * 1024 * 1024


def ingest(filename: str, data: bytes) -> dict:
    filename = Path(filename).name
    source_type = Path(filename).suffix.lower().lstrip('.')
    if source_type not in {'pdf', 'md', 'txt'}:
        raise ValueError('Supported file types: pdf, md, txt')
    if len(data) > MAX_FILE_BYTES:
        raise ValueError('File exceeds the 20 MiB limit')
    text, chunks = split_document(data, source_type, get_settings().chunk_max_tokens)
    if not chunks:
        raise ValueError('Document has no extractable text')
    try:
        prefixes = contextualize(Path(filename).stem, text, chunks)
        if len(prefixes) != len(chunks):
            raise ValueError('Invalid contextualization result count')
    except Exception:
        logging.getLogger(__name__).warning('Contextualization unavailable; indexing raw document', exc_info=True)
        prefixes = [None] * len(chunks)
    vectors = embed_documents([indexed_text(prefix, c.content) for c, prefix in zip(chunks, prefixes)])
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute('INSERT INTO documents (title, source_type, metadata) VALUES (%s, %s, %s) RETURNING id',
                        (Path(filename).stem, source_type, Jsonb({'filename': filename, 'offset_basis': 'extracted_text'})))
            document_id = cur.fetchone()[0]
            cur.executemany('''INSERT INTO chunks (document_id, chunk_index, section_heading, page_number, content, char_start, char_end, embedding, context_prefix)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s)''',
                [(document_id, i, c.section_heading, c.page_number, c.content, c.char_start, c.char_end, json.dumps(v), prefix)
                 for i, (c, v, prefix) in enumerate(zip(chunks, vectors, prefixes))])
    # Invalidate only after the transaction commits. Shared by HTTP and CLI ingestion.
    from backend.services.cache import invalidate
    invalidate()
    return {'document_id': document_id, 'title': Path(filename).stem, 'chunks': len(chunks)}
