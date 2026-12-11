from pathlib import Path
import json

from langchain_openai import OpenAIEmbeddings
from psycopg.types.json import Jsonb

from backend.config import get_settings
from backend.services.chunker import split_document
from backend.services.db import connect

MAX_FILE_BYTES = 20 * 1024 * 1024


def ingest(filename: str, data: bytes) -> dict:
    filename = Path(filename).name
    source_type = Path(filename).suffix.lower().lstrip('.')
    if source_type not in {'pdf', 'md', 'txt'}:
        raise ValueError('Supported file types: pdf, md, txt')
    if len(data) > MAX_FILE_BYTES:
        raise ValueError('File exceeds the 20 MiB limit')
    _, chunks = split_document(data, source_type, get_settings().chunk_max_tokens)
    if not chunks:
        raise ValueError('Document has no extractable text')
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError('OPENAI_API_KEY is required to generate embeddings')
    embedder = OpenAIEmbeddings(model=settings.openai_embedding_model, api_key=settings.openai_api_key, dimensions=1536)
    vectors = embedder.embed_documents([c.content for c in chunks])
    if len(vectors) != len(chunks) or any(len(v) != 1536 for v in vectors):
        raise RuntimeError('Embedding provider returned unexpected dimensions or count')
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute('INSERT INTO documents (title, source_type, metadata) VALUES (%s, %s, %s) RETURNING id',
                        (Path(filename).stem, source_type, Jsonb({'filename': filename, 'offset_basis': 'extracted_text'})))
            document_id = cur.fetchone()[0]
            cur.executemany('''INSERT INTO chunks (document_id, chunk_index, section_heading, page_number, content, char_start, char_end, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)''',
                [(document_id, i, c.section_heading, c.page_number, c.content, c.char_start, c.char_end, json.dumps(v))
                 for i, (c, v) in enumerate(zip(chunks, vectors))])
    # Invalidate only after the transaction commits. Shared by HTTP and CLI ingestion.
    from backend.services.cache import invalidate
    invalidate()
    return {'document_id': document_id, 'title': Path(filename).stem, 'chunks': len(chunks)}
