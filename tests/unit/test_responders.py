import pytest

from cheetsheet.responders import (
    DEFAULT_RESPONDER,
    ResponderSpec,
    get_responder,
    list_responders,
    register_responder,
    unregister_responder,
)
from cheetsheet.responders.cue_card import parse_cue_card
from cheetsheet.responders.strategy_card import parse_strategy_card
from eval.runners.run_eval import main as run_eval_cli


def test_builtin_responders_and_default(capsys):
    ids = {spec.id for spec in list_responders()}
    assert ids == {'strategy_card', 'cue_card', 'knowledge_card', 'choice_cards'}
    assert DEFAULT_RESPONDER == 'strategy_card'
    with pytest.raises(ValueError, match='Unknown responder'):
        get_responder('nonexistent-responder')
    assert run_eval_cli(['--list-responders']) == 0
    out = capsys.readouterr().out
    assert 'strategy_card' in out and 'cue_card' in out and 'knowledge_card' in out and 'choice_cards' in out

    strat = parse_strategy_card(
        '方針: 混雑気づき→同期3人と相談し案内専任化\n'
        '要素1: スマホ時計で待ち時間を確認\n'
        '要素2: 同期3人に相談・合意\n'
        '注意: 数値は目安（断定しない）'
    )
    assert strat is not None
    assert strat['strategy'] == '混雑気づき→同期3人と相談し案内専任化'
    assert strat['points'] == ['スマホ時計で待ち時間を確認', '同期3人に相談・合意']
    assert strat['caution'] == '数値は目安（断定しない）'


def test_cue_card_streaming_parser_and_custom_responder_registration():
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

    class DummyResponder:
        spec = ResponderSpec('custom_test', 'Custom', 'テスト用回答戦略', 'plain')

        def build_prompt(self, instruction: str, *, effort: str = 'fast') -> str:
            del effort
            return instruction

        def parse(self, text: str) -> dict | None:
            del text
            return None

    register_responder(DummyResponder(), replace=True)
    try:
        assert get_responder('custom_test').spec.id == 'custom_test'
    finally:
        unregister_responder('custom_test')
