import asyncio
from pathlib import Path

import pytest

from cheetsheet.classifiers import (
    DEFAULT_CLASSIFIER,
    ClassifierSpec,
    build_classifier,
    full_span_parts,
    get_classifier_spec,
    list_classifiers,
    register_classifier,
    unregister_classifier,
)
from cheetsheet.classifiers.llm_v2 import resolve_v2_parts
from cheetsheet.core import Cutoff, InterviewSettings, Speaker, Utterance
from cheetsheet.eval_engine import run_suite
from cheetsheet.intent import Intent, IntentPlanner, validate_parts
from cheetsheet.search import DocumentIndex
from eval.runners.run_eval import main as run_eval_cli

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUITE = REPO_ROOT / 'eval' / 'suites' / 'default.json'


def test_baseline_classifier_is_registered_by_default():
    ids = [spec.id for spec in list_classifiers()]
    assert DEFAULT_CLASSIFIER in ids and 'llm_v2' in ids
    spec = get_classifier_spec(DEFAULT_CLASSIFIER)
    assert spec.requires_llm is True
    with pytest.raises(ValueError, match='未知の判定器'):
        get_classifier_spec('does-not-exist')
    with pytest.raises(ValueError, match='LLM 設定が必要'):
        build_classifier(DEFAULT_CLASSIFIER, None)


def test_llm_v2_resolver_filters_incidental_labels_and_falls_back_on_span_mismatch():
    q = 'こんにちは。音声は大丈夫ですか？自己紹介をお願いします。'
    parts = resolve_v2_parts(q, [
        {'intent': 'greeting', 'span': 'こんにちは。'},
        {'intent': 'no_action', 'span': '音声は大丈夫ですか？'},
        {'intent': 'self_intro', 'span': ''},
    ])
    assert [(p.intent, p.start, p.end) for p in parts] == [(Intent.INTRO, 0, len(q))]

    # Exact spans preserved for compound knowledge + experience.
    compound = 'DNSの仕組みと、あなたの実装を教えてください。'
    exact = resolve_v2_parts(compound, [
        {'intent': 'knowledge', 'span': 'DNSの仕組み'},
        {'intent': 'experience', 'span': 'あなたの実装を教えてください。'},
    ])
    assert [(p.intent, compound[p.start:p.end]) for p in exact] == [
        (Intent.KNOWLEDGE, 'DNSの仕組み'),
        (Intent.EXPERIENCE, 'あなたの実装を教えてください。'),
    ]

    # Paraphrased / mismatched spans fall back to full-span multilabel instead of crashing to unknown.
    recovered = resolve_v2_parts(compound, [
        {'intent': 'knowledge', 'span': '言い換えたスパン'},
        {'intent': 'experience', 'span': '別の言い換え'},
    ])
    assert [(p.intent, p.start, p.end) for p in recovered] == [
        (Intent.KNOWLEDGE, 0, len(compound)),
        (Intent.EXPERIENCE, 0, len(compound)),
    ]
    assert validate_parts(compound, recovered) == recovered


def test_validate_parts_allows_full_span_multilabel_without_duplicates():
    q = '他社の選考状況と、弊社の志望度を教えてください。'
    parts = full_span_parts(q, [Intent.LOGISTICS, Intent.MOTIVATION])
    validated = validate_parts(q, parts)
    assert [p.intent for p in validated] == [Intent.LOGISTICS, Intent.MOTIVATION]


def test_custom_offline_classifier_is_swappable_across_planner_engine_and_cli(tmp_path, capsys):
    spec = ClassifierSpec(
        id='test-offline-rule',
        label='Test Offline Rule',
        description='テスト用のオフライン簡易判定器',
        requires_llm=False,
    )

    class RuleClassifier:
        def __init__(self):
            self.spec = spec
            self.seen_settings = []

        async def classify(self, cutoff, settings):
            self.seen_settings.append(settings.target_id)
            q = cutoff.question
            if '自己紹介' in q:
                return full_span_parts(q, [Intent.INTRO])
            if '志望' in q or '競合' in q:
                return full_span_parts(q, [Intent.MOTIVATION])
            if '聞いておきたい' in q:
                return full_span_parts(q, [Intent.REVERSE])
            return full_span_parts(q, [Intent.EXPERIENCE])

    instance = RuleClassifier()
    register_classifier(spec, lambda _cfg: instance, replace=True)
    try:
        # 1. IntentPlanner accepts IntentClassifier directly and forwards full cutoff + settings.
        planner = IntentPlanner(instance, lambda _p: None)
        assert planner.classifier_id == 'test-offline-rule'
        cutoff = Cutoff(1, (Utterance(Speaker.INTERVIEWER, 0, 1, '自己紹介をお願いします。'),), '自己紹介をお願いします。')
        plan = asyncio.run(planner.prepare(cutoff, InterviewSettings(target_id='aoba'), DocumentIndex()))
        assert plan.intents == ('self_intro',)
        assert instance.seen_settings[-1] == 'aoba'

        # 2. Eval engine runs stage=intent without llm_config when classifier.requires_llm is False.
        report = asyncio.run(run_suite(
            DEFAULT_SUITE,
            stage='intent',
            repo_root=REPO_ROOT,
            groups={'aoba-demo'},
            classifier_name='test-offline-rule',
        ))
        assert report.classifier == 'test-offline-rule'
        assert report.model is None
        assert report.summary.intent_exact_match == 1.0

        # 3. CLI supports --list-classifiers and --classifier without --base-url/--model.
        assert run_eval_cli(['--list-classifiers']) == 0
        listed = capsys.readouterr().out
        assert 'test-offline-rule' in listed and 'baseline' in listed

        out_json = tmp_path / 'offline-intent.json'
        rc = run_eval_cli([
            '--stage', 'intent',
            '--classifier', 'test-offline-rule',
            '--group', 'aoba-demo',
            '--quiet',
            '--output', str(out_json),
        ])
        assert rc == 0 and out_json.is_file()
    finally:
        unregister_classifier('test-offline-rule')
