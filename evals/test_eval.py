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
    message = SimpleNamespace(content=json.dumps({'correct_and_grounded': True, 'clean_refusal': False, 'supported_citation_indices': [0], 'reason': 'yes'}), refusal=None)
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response)))
    verdict = judge(client, 'model', {'question': 'q', 'answerable': True, 'expected_answer': 'a'}, {'answer': 'a [2]', 'sources': [{'content': 'a'}]})
    assert verdict['supported_citation_indices'] == []
    assert verdict['correct_and_grounded'] is False
