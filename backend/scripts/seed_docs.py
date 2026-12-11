from pathlib import Path

from backend.services.ingestion import ingest


def main():
    directory = Path(__file__).resolve().parents[2] / 'sample_docs'
    files = sorted(directory.glob('*.md'))
    if not files:
        raise SystemExit(f'No Markdown documents found in {directory}')
    for path in files:
        result = ingest(path.name, path.read_bytes())
        print(f"{path.name}: document {result['document_id']}, {result['chunks']} chunks", flush=True)


if __name__ == '__main__':
    main()
