import json
from pathlib import Path
from types import SimpleNamespace

from evals.run_eval import fixed_chunks, judge, percentile, summarize


def test_dataset_covers_all_requested_categories():
    dataset = json.loads((Path(__file__).parent / 'qa_dataset.json').read_text())
    assert len(dataset) == 30
    assert len({row['id'] for row in dataset}) == 30
    assert {category: sum(r['category'] == category for r in dataset) for category in ('single', 'multi', 'unanswerable')} == {'single': 10, 'multi': 10, 'unanswerable': 10}
    sample_docs = Path(__file__).resolve().parents[1] / 'sample_docs'
    for row in dataset:
        assert row['answerable'] == (row['expected_answer'] is not None)
        assert all((sample_docs / name).is_file() for name in row['reference_documents'])


def test_percentile_and_fixed_windows():
    assert percentile([1, 2, 3, 4], .5) == 2.5
    assert percentile([1, 2, 3, 4], .95) == 3.8499999999999996
    assert len(fixed_chunks('hello world ' * 50, 16)) > 1


def test_metrics_and_absent_denominator():
    rows = [
        {'system': 'baseline', 'answerable': True, 'latency_ms': 100, 'judge': {'correct_and_grounded': True, 'citation_count': 2, 'supported_citation_indices': [0]}},
        {'system': 'baseline', 'answerable': False, 'latency_ms': 200, 'judge': {'clean_refusal': True, 'citation_count': 0, 'supported_citation_indices': []}},
    ]
    s = summarize(rows, 'baseline')
    assert s['grounded_answer_accuracy'] == 1
    assert s['citation_precision'] == .5
    assert s['hallucination_refusal_rate'] == 1
    assert summarize(rows, 'hybrid')['citation_precision'] is None


def test_invalid_citation_cannot_pass_even_if_judge_says_so():
    response = SimpleNamespace(text=json.dumps({'correct_and_grounded': True, 'clean_refusal': False, 'supported_citation_indices': [0], 'reason': 'yes'}))
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kwargs: response))
    verdict = judge(client, 'model', {'question': 'q', 'answerable': True, 'expected_answer': 'a'}, {'answer': 'a [2]', 'sources': [{'content': 'a'}]})
    assert verdict['supported_citation_indices'] == []
    assert verdict['correct_and_grounded'] is False


def test_ablation_metrics_are_document_level_and_ignore_unanswerable():
    from evals.ablation import retrieval_metrics, summarize_ablation
    case = {'answerable': True, 'reference_documents': ['a.md', 'b.md']}
    assert retrieval_metrics(case, [{'document_title': 'other'}, {'document_title': 'a'}, {'document_title': 'a'}]) == (.5, .5)
    assert retrieval_metrics({'answerable': False, 'reference_documents': []}, []) == (None, None)
    rows = [{'system': 'dense_only', 'available': True, 'recall_at_5': .5, 'mrr': .5, 'retrieval_ms': 10,
             'refusal_correct': True, 'judge': {'citation_count': 2, 'supported_citation_indices': [0]}}]
    result = summarize_ablation(rows, 'dense_only', 2)
    assert result['status'] == 'partial'
    assert result['recall_at_5'] == .5 and result['citation_precision'] == .5
    assert summarize_ablation(rows, 'hybrid_rrf_rerank', 2)['status'] == 'unavailable'


def test_ablation_artifact_never_labels_missing_reranker_complete(tmp_path):
    from contextlib import contextmanager
    from unittest.mock import patch
    from backend.config import get_settings
    from evals.ablation import run_ablation
    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def execute(self, sql): assert sql.startswith('DROP SCHEMA')
    class Conn:
        def cursor(self): return Cursor()
    @contextmanager
    def connection(): yield Conn()
    class Client:
        def __init__(self, **kwargs): pass
        def close(self): pass
    source = {'document_title': 'incident-response', 'content': 'Evidence'}
    case = {'id': 'qa-test', 'question': 'q?', 'answerable': True, 'reference_documents': ['incident-response.md']}
    verdict = {'citation_count': 1, 'supported_citation_indices': [0], 'clean_refusal': False}
    def retrieve(schema, mode, question):
        return ([], False) if mode == 'hybrid_rrf_rerank' else ([source], True)
    config = get_settings().model_copy(update={'gemini_api_key': 'test'})
    with patch('evals.ablation.get_settings', return_value=config), patch('evals.ablation.genai.Client', Client), \
         patch('evals.ablation.setup_index', return_value={'hybrid': 1}), patch('evals.ablation.retrieve_variant', side_effect=retrieve), \
         patch('evals.ablation.stream_answer', return_value=iter(['Answer [1]'])), \
         patch('evals.ablation.judge', return_value=verdict), patch('evals.ablation.connect', connection):
        run_ablation([case], 1, b'dataset', tmp_path / 'details.json', tmp_path / 'benchmarks.json', tmp_path / 'no-scale.json', 'gemini-3.5-flash-lite')
    output = json.loads((tmp_path / 'benchmarks.json').read_text())
    assert output['status'] == 'partial'
    assert output['strategies']['hybrid_rrf_rerank']['status'] == 'unavailable'
    assert output['strategies']['hybrid_rrf_rerank']['recall_at_5'] is None
    assert output['strategies']['dense_only']['recall_at_5'] == 1
