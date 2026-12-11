import hashlib
from pathlib import Path

from backend.services.db import connect
from backend.services.cache import bump_epoch, invalidate
from backend.services.ingestion import ingest


def mark_existing_seed(filename: str, data: bytes) -> bool:
    """Preserve older seed rows; backfill a hash only when their chunks cover the file."""
    text = data.decode('utf-8-sig')
    with connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT id FROM documents WHERE session_id IS NULL
            AND metadata->>'filename' = %s ORDER BY id""", (filename,))
        ids = [row[0] for row in cur.fetchall()]
        for document_id in ids:
            cur.execute('SELECT content, char_start, char_end FROM chunks WHERE document_id=%s ORDER BY char_start, char_end', (document_id,))
            rows = cur.fetchall()
            covered = 0
            matches = bool(rows)
            for content, start, end in rows:
                if start < 0 or end > len(text) or start > end or text[start:end] != content:
                    matches = False
                    break
                # Unindexed whitespace between chunks is harmless, other gaps are not.
                if start > covered and text[covered:start].strip():
                    matches = False
                    break
                covered = max(covered, end)
            if text[covered:].strip():
                matches = False
            cur.execute('''UPDATE documents SET is_sample=TRUE, expires_at=NULL,
                content_hash = CASE WHEN %s THEN %s ELSE content_hash END WHERE id=%s''',
                (matches, hashlib.sha256(data).hexdigest(), document_id))
        if ids:
            bump_epoch(cur, None)
    if ids:
        invalidate()
    return bool(ids)


def main():
    directory = Path(__file__).resolve().parents[2] / 'sample_docs'
    files = sorted(directory.glob('*.md'))
    if not files:
        raise SystemExit(f'No Markdown documents found in {directory}')
    for path in files:
        data = path.read_bytes()
        if mark_existing_seed(path.name, data):
            print(f'{path.name}: existing shared document preserved', flush=True)
            continue
        result = ingest(path.name, data, is_sample=True)
        print(f"{path.name}: document {result['document_id']}, {result['chunks']} chunks", flush=True)


if __name__ == '__main__':
    main()
