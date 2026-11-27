import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from cheetsheet.analyzers import (
    DEFAULT_ANALYZER,
    AnalyzerSpec,
    build_analyzer,
    get_analyzer_spec,
    list_analyzers,
    register_analyzer,
    run_analyzers_parallel,
    unregister_analyzer,
)
from cheetsheet.core import InterviewSettings, Speaker, Utterance
from cheetsheet.dialogue import AnalyzedPart, DialogueState, TurnAction, TurnAnalysis
from cheetsheet.llm import LLMConfig
from eval.runners.run_eval import main as run_eval_cli


def test_builtin_analyzers_registered_and_llm_config_enforced():
    ids = [spec.id for spec in list_analyzers()]
    assert DEFAULT_ANALYZER in ids and 'heuristic_offline' in ids
    spec = get_analyzer_spec(DEFAULT_ANALYZER)
    assert spec.requires_llm is True
    with pytest.raises(ValueError, match='LLM 設定が必要'):
        build_analyzer(DEFAULT_ANALYZER, None)
    assert run_eval_cli(['--list-analyzers']) == 0


@pytest.mark.parametrize(('parent_id', 'candidate_id', 'heading'), [
    ('llm_stateful_v1', 'llm_explicit_request_v1', '質問確定の優先判定'),
    ('llm_explicit_request_v1', 'llm_question_fidelity_v1', '確定した質問の統合'),
])
def test_candidate_changes_only_system_prompt(monkeypatch, parent_id, candidate_id, heading):
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content='{"action":"shift","topic_label":"自己紹介","resolved_question":"自己紹介をお願いします。",'
        '"parts":[{"intent":"self_intro","question":""}]}',
    ))])
    create = AsyncMock(return_value=response)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    context = MagicMock()
    context.__aenter__.return_value = client
    monkeypatch.setattr('cheetsheet.analyzers.llm_stateful_v1.AsyncOpenAI', lambda **_kwargs: context)
    config = LLMConfig(base_url='http://localhost/v1', model='test-model')
    state = DialogueState()
    state.record('t0001', Utterance(Speaker.INTERVIEWER, 0, 10, '自己紹介をお願いします。'))
    settings = InterviewSettings()

    assert build_analyzer(config=config).spec.id == 'llm_product_fidelity_v1'
    baseline = build_analyzer(parent_id, config)
    candidate = build_analyzer(candidate_id, config)
    assert candidate.spec.id == candidate_id
    assert candidate.spec.timeout_s == baseline.spec.timeout_s
    expected = asyncio.run(baseline.analyze(state, settings))
    actual = asyncio.run(candidate.analyze(state, settings))
    assert expected.action == TurnAction.SHIFT
    assert actual == expected
    assert state.pending_interviewer_ids == ('t0001',)

    base_request, candidate_request = (dict(call.kwargs) for call in create.await_args_list)
    base_system, base_user = base_request.pop('messages')
    candidate_system, candidate_user = candidate_request.pop('messages')
    assert candidate_request == base_request
    assert candidate_user == base_user
    assert candidate_system['role'] == base_system['role'] == 'system'
    assert candidate_system['content'].startswith(base_system['content'] + '\n\n')
    assert heading in candidate_system['content']
    assert heading not in base_system['content']


def test_custom_analyzer_registration_and_parallel_execution():
    spec = AnalyzerSpec(
        id='custom_parallel_test',
        label='Custom Parallel Test Analyzer',
        description='並列実行テスト用アナライザ',
        requires_llm=False,
    )

    class CustomAnalyzer:
        def __init__(self):
            self.spec = spec

        async def analyze(self, state, _settings, *, catalog=()):
            del catalog
            pending = state.pending_interviewer_utterances()
            q = pending[-1].utterance.text if pending else ''
            return TurnAnalysis(
                action=TurnAction.SHIFT,
                topic_label='カスタム話題',
                resolved_question=q,
                parts=(AnalyzedPart('motivation'),),
                utterance_ids=tuple(r.turn_id for r in pending),
            )

    register_analyzer(spec, lambda _cfg, _tags: CustomAnalyzer(), replace=True)
    try:
        with pytest.raises(ValueError, match='重複'):
            register_analyzer(spec, lambda _cfg, _tags: CustomAnalyzer(), replace=False)

        state = DialogueState()
        state.record('t0001', Utterance(Speaker.INTERVIEWER, 0, 10, '弊社を志望された理由を教えてください。'))
        results = asyncio.run(run_analyzers_parallel(
            ('heuristic_offline', 'custom_parallel_test'),
            state,
            InterviewSettings(),
        ))
        assert set(results.keys()) == {'heuristic_offline', 'custom_parallel_test'}
        assert results['heuristic_offline'].intents == ('motivation',)
        assert results['custom_parallel_test'].topic_label == 'カスタム話題'
        # Original state must not be mutated by parallel runs.
        assert state.topics == ()
        assert state.pending_interviewer_ids == ('t0001',)
    finally:
        unregister_analyzer('custom_parallel_test')
