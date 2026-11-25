import asyncio
from pathlib import Path

from cheetsheet.core import AnswerDelta
from cheetsheet.eval_engine import (
    check_gates,
    compare_reports,
    format_markdown,
    load_report,
    load_suite,
    run_suite,
    save_report,
)
from cheetsheet.intent import Intent, IntentPart, IntentPlanner
from cheetsheet.llm import LLMConfig
from eval.runners.run_eval import main as run_eval_cli

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUITE = REPO_ROOT / 'eval' / 'suites' / 'default.json'


def test_retrieval_stage_is_offline_deterministic_and_passes_default_gates(tmp_path):
    suite = load_suite(DEFAULT_SUITE)
    report = asyncio.run(run_suite(DEFAULT_SUITE, stage='retrieval', repo_root=REPO_ROOT))
    assert report.stage == 'retrieval'
    assert report.model is None
    assert report.summary.failed == 0
    assert report.summary.retrieval_count > 0
    assert report.summary.no_retrieval_count > 0
    assert report.summary.unexpected_retrieval == 0
    assert check_gates(report, suite.gates['retrieval']) == []
    assert set(report.summary.by_group) == {'aoba-demo', 'niihama-beverage'}

    saved = save_report(report, tmp_path / 'retrieval.json')
    reloaded = load_report(saved)
    assert reloaded == report
    md = format_markdown(report)
    assert 'Recall@3' in md and 'niihama-beverage' in md


def test_intent_stage_computes_per_class_f1_confusion_and_diff():
    async def weak_classifier(question, _history):
        # Always predict experience to generate predictable TP/FP/FN and confusions.
        return [IntentPart(Intent.EXPERIENCE, 0, len(question))]

    async def strong_classifier(question, _history):
        if '自己紹介' in question:
            return [IntentPart(Intent.INTRO, 0, len(question))]
        if '聞いておきたい' in question:
            return [IntentPart(Intent.REVERSE, 0, len(question))]
        return [IntentPart(Intent.EXPERIENCE, 0, len(question))]

    base = asyncio.run(run_suite(
        DEFAULT_SUITE, stage='intent', repo_root=REPO_ROOT,
        groups={'aoba-demo'}, classifier=weak_classifier, concurrency=2,
    ))
    cur = asyncio.run(run_suite(
        DEFAULT_SUITE, stage='intent', repo_root=REPO_ROOT,
        groups={'aoba-demo'}, classifier=strong_classifier, concurrency=2,
    ))
    assert base.summary.total == 6
    assert base.summary.per_intent['experience'].recall == 1.0
    assert base.summary.per_intent['self_intro'].recall == 0.0
    assert base.summary.confusion['self_intro']['experience'] == 1
    assert cur.summary.intent_exact_match > base.summary.intent_exact_match

    diff = compare_reports(base, cur)
    assert len(diff.improved) >= 2
    assert len(diff.regressed) == 0
    md = format_markdown(cur, diff=diff)
    assert 'Per-Intent Metrics' in md and 'Top Confusions' in md and 'Diff vs Baseline' in md


def test_e2e_stage_runs_generation_and_captures_answers_and_citations():
    class DummyModel:
        async def stream(self, request):
            citation = (request.evidence[0].id,) if request.evidence else ()
            yield AnswerDelta('テスト回答案です。', citation)

    async def classify(question, _history):
        return [IntentPart(Intent.EXPERIENCE, 0, len(question))]

    report = asyncio.run(run_suite(
        DEFAULT_SUITE,
        stage='e2e',
        repo_root=REPO_ROOT,
        llm_config=LLMConfig('http://localhost:8000/v1', 'dummy-model'),
        groups={'aoba-demo'},
        model_factory=lambda _cfg: IntentPlanner(classify, lambda _prompt: DummyModel()),
    ))
    assert report.summary.total == 6
    assert report.summary.failed == 0
    assert all(row.answer == 'テスト回答案です。' for row in report.cases)
    assert any(row.cited_record_ids for row in report.cases)


def test_cli_retrieval_gate_and_outputs(tmp_path):
    out_json = tmp_path / 'out.json'
    out_md = tmp_path / 'out.md'
    rc = run_eval_cli([
        '--stage', 'retrieval',
        '--gate',
        '--quiet',
        '--output', str(out_json),
        '--markdown', str(out_md),
    ])
    assert rc == 0
    assert out_json.is_file() and out_md.is_file()
    loaded = load_report(out_json)
    assert loaded.stage == 'retrieval'
    assert 'PASS' in out_md.read_text(encoding='utf-8')
