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
    assert set(ids) == {'llm_product_fidelity_v1', 'llm_stateful_v1', 'heuristic_offline'}
    assert DEFAULT_ANALYZER == 'llm_product_fidelity_v1'
    spec = get_analyzer_spec(DEFAULT_ANALYZER)
    assert spec.requires_llm is True
    with pytest.raises(ValueError, match='LLM 設定が必要'):
        build_analyzer(DEFAULT_ANALYZER, None)
    assert run_eval_cli(['--list-analyzers']) == 0


def test_default_analyzer_builds_product_fidelity():
    config = LLMConfig(base_url='http://localhost/v1', model='test-model')
    assert build_analyzer(config=config).spec.id == 'llm_product_fidelity_v1'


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
