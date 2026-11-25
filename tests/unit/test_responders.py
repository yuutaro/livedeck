import asyncio
from time import monotonic_ns

import pytest

from cheetsheet.core import AnswerDelta, Cutoff, InterviewSettings, Source, Speaker, Utterance
from cheetsheet.generation import generate_parallel_answers
from cheetsheet.intent import Intent, IntentPart, IntentPlanner
from cheetsheet.responders import (
    DEFAULT_RESPONDER,
    get_responder,
    list_responders,
    register_responder,
    unregister_responder,
)
from cheetsheet.responders.cue_card import parse_cue_card
from cheetsheet.responders.keyword_flow import KeywordFlowResponder, parse_keyword_flow
from cheetsheet.responders.plain import PlainResponder
from cheetsheet.search import DocumentIndex
from eval.runners.run_eval import main as run_eval_cli


def test_cue_card_is_the_only_active_default_responder(capsys):
    ids = [spec.id for spec in list_responders()]
    assert ids == ['cue_card']
    assert DEFAULT_RESPONDER == 'cue_card'
    with pytest.raises(ValueError, match='未知の回答戦略'):
        get_responder('nonexistent-responder')
    assert run_eval_cli(['--list-responders']) == 0
    out = capsys.readouterr().out
    assert 'cue_card' in out


def test_cue_card_and_keyword_flow_streaming_parsers():
    card = parse_cue_card(
        '一言: スマホ時計で数回測った目安です\n'
        '順1: 最後尾の服を目印に確認\n'
        '順2: 巡回の先輩へ事後共有\n'
        '注意: 厳密な計測と言い切らない'
    )
    assert card['hook'] == 'スマホ時計で数回測った目安です'
    assert card['steps'] == ['最後尾の服を目印に確認', '巡回の先輩へ事後共有']
    assert card['caution'] == '厳密な計測と言い切らない'
    assert parse_cue_card('単なるテキスト') is None

    flow = parse_keyword_flow(
        '流れ: スマホ時計の目安 -> 最後尾の服で確認 -> 巡回先輩へ共有\n'
        '鍵: 12分→7分 / 4人班 / 現場判断\n'
        'NG: 厳密計測と断定'
    )
    assert flow['flows'] == [['スマホ時計の目安', '最後尾の服で確認', '巡回先輩へ共有']]
    assert flow['chips'] == ['12分→7分', '4人班', '現場判断']
    assert flow['ng'] == '厳密計測と断定'


def test_parallel_answers_share_single_classification_when_multiple_responders_registered():
    register_responder(PlainResponder(), replace=True)
    register_responder(KeywordFlowResponder(), replace=True)
    try:
        classify_calls = []

        async def classify(question, _history):
            classify_calls.append(question)
            return [IntentPart(Intent.EXPERIENCE, 0, len(question))]

        class FakeModel:
            def __init__(self, prompt: str):
                self.prompt = prompt

            async def stream(self, request):
                assert request.evidence
                if 'カンペカード' in self.prompt:
                    yield AnswerDelta('一言: 目安の計測です\n', ('S1',))
                    yield AnswerDelta('順1: スマホ時計で確認\n注意: 厳密と言い切らない')
                elif 'キーワードフロー' in self.prompt:
                    yield AnswerDelta('流れ: スマホ時計 -> 数回確認 -> 先輩共有\n鍵: 12分→7分 / 4人班', ('S1',))
                else:
                    yield AnswerDelta('スマホ時計で数回確認した目安です。', ('S1',))

        planner = IntentPlanner(classify, lambda prompt: FakeModel(prompt))
        cutoff = Cutoff(
            1,
            (Utterance(Speaker.INTERVIEWER, 0, 1, '12分から7分はどう測りましたか？'),),
            '12分から7分はどう測りましたか？',
        )
        index = DocumentIndex([Source('S1', 'exp.md', 1, 2, '学園祭受付の待ち時間をスマホ時計で12分から7分へ短縮。', 'r1', 'experience')])
        updates = {}
        outcomes = {}
        now = monotonic_ns()
        asyncio.run(generate_parallel_answers(
            cutoff,
            InterviewSettings(),
            index,
            None,
            ('plain', 'cue_card', 'keyword_flow'),
            now,
            now,
            lambda rid, proposal: updates.setdefault(rid, []).append(proposal),
            lambda rid, timing, error: outcomes.__setitem__(rid, (timing, error)),
            planner=planner,
        ))

        assert len(classify_calls) == 1
        assert set(outcomes) == {'plain', 'cue_card', 'keyword_flow'}
        assert all(error == '' and timing is not None for timing, error in outcomes.values())
        assert updates['cue_card'][-1].format_id == 'cue_card'
        assert updates['cue_card'][-1].payload['hook'] == '目安の計測です'
    finally:
        unregister_responder('plain')
        unregister_responder('keyword_flow')
