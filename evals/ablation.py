"""Three-way retrieval ablation against document-level golden references."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import uuid

from google import genai

from backend.config import get_settings
from backend.services.db import connect
from backend.services.generator import stream_answer
from backend.services.reranker import confidence_gate, rerank
from backend.services.retriever import fuse
from evals.run_eval import dense_search, judge, percentile, setup_index, sparse_search

MODES = ('dense_only', 'hybrid_rrf', 'hybrid_rrf_rerank')


def retrieval_metrics(case: dict, sources: list[dict]) -> tuple[float | None, float | None]:
    """The dataset annotates documents, not chunks; metrics are document-level proxies."""
    refs = {Path(name).stem for name in case.get('reference_documents', [])}
    if not case['answerable'] or not refs:
        return None, None
    titles = [source['document_title'] for source in sources[:5]]
    recall = len(refs.intersection(titles)) / len(refs)
    rank = next((i for i, title in enumerate(titles, 1) if title in refs), None)
    return recall, 1 / rank if rank else 0.0


def summarize_ablation(rows: list[dict], mode: str, total: int) -> dict:
    subset = [r for r in rows if r['system'] == mode and r.get('available')]
    if not subset:
        return {'status': 'unavailable', 'n': 0, 'recall_at_5': None, 'mrr': None,
                'citation_precision': None, 'refusal_accuracy': None, 'p50_retrieval_ms': None, 'p95_retrieval_ms': None}
    def mean(values):
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else None
    cited = sum(r['judge']['citation_count'] for r in subset)
    supported = sum(len(r['judge']['supported_citation_indices']) for r in subset)
    timings = [r['retrieval_ms'] for r in subset]
    total_timings = [r['total_ms'] for r in subset if r.get('total_ms') is not None]
    return {'status': 'complete' if len(subset) == total else 'partial', 'n': len(subset),
            'recall_at_5': mean([r['recall_at_5'] for r in subset]), 'mrr': mean([r['mrr'] for r in subset]),
            'citation_precision': supported / cited if cited else None, 'citation_count': cited,
            'refusal_accuracy': mean([r['refusal_correct'] for r in subset]),
            'p50_retrieval_ms': round(percentile(timings, .5), 2),
            'p95_retrieval_ms': round(percentile(timings, .95), 2),
            'p50_total_ms': round(percentile(total_timings, .5), 2) if total_timings else None,
            'p95_total_ms': round(percentile(total_timings, .95), 2) if total_timings else None}


def retrieve_variant(schema: str, mode: str, question: str) -> tuple[list[dict], bool]:
    if mode == 'dense_only':
        return dense_search(schema, 'hybrid', question, 5), True
    settings = get_settings()
    with ThreadPoolExecutor(max_workers=2) as pool:
        dense = pool.submit(dense_search, schema, 'hybrid', question, 20)
        sparse = pool.submit(sparse_search, schema, question)
        candidates = fuse(dense.result(), sparse.result(), settings.rrf_vector_weight, settings.rrf_keyword_weight, settings.rrf_k)
    if mode == 'hybrid_rrf':
        return candidates[:5], True
    if not settings.cohere_api_key.strip() and settings.reranker_provider == 'api':
        return [], False
    reranked = rerank(question, candidates)
    if any(c.get('ranking_method') == 'rrf_fallback' for c in reranked):
        return [], False
    return confidence_gate(reranked), True


def run_ablation(cases: list[dict], total_cases: int, raw: bytes, output: Path, artifact: Path, scale_path: Path, judge_model: str) -> None:
    settings = get_settings()
    schema = 'eval_' + uuid.uuid4().hex
    client = genai.Client(api_key=settings.gemini_api_key)
    results: list[dict] = []
    try:
        counts = setup_index(schema, ('hybrid',))
        print(f'Indexed isolated evaluation corpus: {counts}', flush=True)
        for index, case in enumerate(cases):
            modes = MODES[index % 3:] + MODES[:index % 3]
            for mode in modes:
                start = time.perf_counter()
                sources, available = retrieve_variant(schema, mode, case['question'])
                retrieval_ms = round((time.perf_counter() - start) * 1000, 2)
                if not available:
                    results.append({'id': case['id'], 'system': mode, 'available': False})
                    print(f"{case['id']} {mode}: unavailable (no cross-encoder result)", flush=True)
                    continue
                answer = ''.join(stream_answer(case['question'], sources))
                total_ms = round((time.perf_counter() - start) * 1000, 2)
                evaluated = judge(client, judge_model, case, {'answer': answer, 'sources': sources})
                recall, mrr = retrieval_metrics(case, sources)
                results.append({'id': case['id'], 'system': mode, 'available': True, 'question': case['question'],
                                'answerable': case['answerable'], 'sources': sources, 'answer': answer, 'judge': evaluated,
                                'recall_at_5': recall, 'mrr': mrr, 'retrieval_ms': retrieval_ms, 'total_ms': total_ms,
                                'refusal_correct': bool(evaluated['clean_refusal']) == (not case['answerable'])})
                print(f"{index + 1}/{len(cases)} {case['id']} {mode}: {retrieval_ms:.0f} ms", flush=True)
        strategies = {mode: summarize_ablation(results, mode, len(cases)) for mode in MODES}
        full = len(cases) == total_cases and all(s['status'] == 'complete' for s in strategies.values())
        try:
            scale = json.loads(scale_path.read_text()) if scale_path.exists() else None
            if scale is not None and (not isinstance(scale, dict) or scale.get('kind') != 'synthetic'):
                raise ValueError('Scale result must be a synthetic benchmark object')
            if scale is not None:
                scale = {key: scale.get(key) for key in ('kind', 'chunks', 'queries', 'seed', 'dimensions', 'p50_hybrid_retrieval_ms', 'p95_hybrid_retrieval_ms', 'note')}
        except (OSError, ValueError) as exc:
            raise RuntimeError('Invalid scale benchmark artifact') from exc
        corpus = hashlib.sha256()
        for path in sorted((Path(__file__).resolve().parents[1] / 'sample_docs').glob('*.md')):
            corpus.update(path.name.encode() + b'\0' + path.read_bytes() + b'\0')
        summary = {'schema_version': 1, 'status': 'complete' if full else 'partial',
                   'timestamp': datetime.now(timezone.utc).isoformat(), 'dataset_size': len(cases),
                   'total_dataset_size': total_cases, 'dataset_sha256': hashlib.sha256(raw).hexdigest(),
                   'sample_docs_sha256': corpus.hexdigest(), 'chunk_counts': counts,
                   'models': {'embedding': settings.gemini_embedding_model, 'dimensions': settings.embedding_dimensions,
                              'chat': settings.gemini_chat_model, 'judge': judge_model,
                              'reranker': settings.cohere_rerank_model if settings.reranker_provider == 'api' else 'local'},
                   'contextual_retrieval_enabled': settings.enable_contextual_retrieval,
                   'methodology': 'Recall@5 and MRR are document-level proxies from reference_documents, not chunk-level labels. Citation and refusal metrics are model-judged. Retrieval latency excludes generation and judging; total latency includes generation but excludes judging.',
                   'strategies': strategies, 'scale': scale}
        output.parent.mkdir(parents=True, exist_ok=True)
        artifact.parent.mkdir(parents=True, exist_ok=True)
        for path, payload in ((output, {**summary, 'cases': results}), (artifact, summary)):
            temp = path.with_name(path.name + '.tmp')
            temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
            temp.replace(path)
        print('\n| Strategy | Recall@5 | MRR | Citation precision | Refusal accuracy | p50 retrieval ms | p95 retrieval ms |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        def fmt(n): return f'{n:.3f}' if n is not None else 'N/A'
        for mode, data in strategies.items():
            print('| ' + mode + ' | ' + ' | '.join(fmt(data[k]) for k in ('recall_at_5', 'mrr', 'citation_precision', 'refusal_accuracy', 'p50_retrieval_ms', 'p95_retrieval_ms')) + ' |')
        print(f'\nSaved {output} and {artifact}')
    finally:
        client.close()
        with connect() as conn, conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS {schema} CASCADE')
