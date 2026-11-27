"""Tests for Step B responders (knowledge_card, choice_cards) and AnswerViewHost 6-mode rendering."""

import asyncio
from time import monotonic_ns

from PySide6.QtCore import QCoreApplication, QEvent

from cheetsheet.answer_view import AnswerViewHost
from cheetsheet.core import AnswerDelta, Cutoff, Interview, InterviewSettings, Proposal
from cheetsheet.cue_card_eval import evaluate_cue_card
from cheetsheet.generation import _StaticPlanner, generate_answer
from cheetsheet.intent import IntentPlanner
from cheetsheet.responders import get_responder
from cheetsheet.responders.choice_cards import parse_choice_cards
from cheetsheet.responders.knowledge_card import parse_knowledge_card
from cheetsheet.search import DocumentIndex


def test_parse_knowledge_card_flow_and_compare():
    flow_text = (
        '結論: URL入力から描画までは名前解決・接続・通信・描画の順で進む\n'
        '流れ: DNS解決(IP取得) -> TCP接続(3ウェイ) -> TLS(暗号化) -> HTTP通信 -> 描画(DOM構築)\n'
        '補足: HTTPSではTCP直後にTLSが入る'
    )
    parsed = parse_knowledge_card(flow_text)
    assert parsed is not None
    assert parsed['conclusion'].startswith('URL入力')
    assert len(parsed['flow']) == 5
    assert parsed['flow'][0] == {'title': 'DNS解決', 'note': 'IP取得'}
    assert parsed['flow'][3] == {'title': 'HTTP通信', 'note': ''}
    assert 'TLS' in parsed['caution']

    q = evaluate_cue_card(flow_text, intents=['knowledge'], format_id='knowledge_card')
    assert q.applicable is True and q.structure_ok is True and q.glanceable_ok is True

    compare_text = (
        '結論: TCPは信頼性重視、UDPは速度重視\n'
        '比較: 観点 | TCP | UDP\n'
        '比較: 信頼性 | 高い（再送あり） | 低い\n'
        '比較: 用途 | HTTP・メール | 動画配信・DNS\n'
    )
    cmp_parsed = parse_knowledge_card(compare_text)
    assert cmp_parsed is not None
    assert cmp_parsed['compare_header'] == ['観点', 'TCP', 'UDP']
    assert len(cmp_parsed['compare_rows']) == 2
    assert get_responder('knowledge_card').parse(compare_text) == cmp_parsed


def test_parse_choice_cards():
    text = (
        '候補1: 新人1年目で一番つまずきやすい業務は何ですか？ | 現場の実態と育成体制を確認\n'
        '候補2: 量販店向け提案で最近成功した事例はありますか？ | 評価される行動軸を把握\n'
        '注意: 転勤制度は既に説明済みなので重複質問を避ける'
    )
    parsed = parse_choice_cards(text)
    assert parsed is not None
    assert len(parsed['choices']) == 2
    assert parsed['choices'][0]['aim'] == '現場の実態と育成体制を確認'
    assert '転勤制度' in parsed['caution']
    assert get_responder('choice_cards').parse(text) == parsed

    q = evaluate_cue_card(text, intents=['reverse_question'], format_id='choice_cards')
    assert q.applicable is True and q.structure_ok is True and q.glanceable_ok is True


def test_answer_view_host_renders_all_six_modes_with_tag_accents(qt_app):
    host = AnswerViewHost()
    cutoff = Cutoff(1, (), '質問')

    # 1. no_action
    host.set_proposal(Proposal(cutoff, '', intents=('no_action',)))
    assert host.stack.currentWidget() is host.rich_view
    assert '応答不要' in host.rich_view.toHtml()

    # 2. fixed_phrase (opening -> #81d4fa)
    host.set_proposal(Proposal(cutoff, 'よろしくお願いいたします。', intents=('opening',), format_id='fixed_phrase'))
    assert host.stack.currentWidget() is host.rich_view
    html_phrase = host.rich_view.toHtml()
    assert '定型フレーズ' in html_phrase and '#81d4fa' in html_phrase.lower()

    # 3. fixed_script (self_intro -> #a9baff)
    host.set_proposal(Proposal(cutoff, '水野と申します。', intents=('self_intro',), format_id='fixed_script'))
    assert host.stack.currentWidget() is host.rich_view
    html_script = host.rich_view.toHtml()
    assert '固定台本' in html_script and '#a9baff' in html_script.lower()

    # 4. cue_card (motivation -> #ffc477)
    host.set_proposal(Proposal(cutoff, '一言: 地域密着に共感\n順1: 店頭POPの経験', intents=('motivation',), format_id='cue_card'))
    html_cue = host.rich_view.toHtml()
    assert '一言目' in html_cue and '#ffc477' in html_cue.lower()

    # 5. knowledge_card (knowledge -> #c9a7ff)
    host.set_proposal(Proposal(
        cutoff,
        '結論: 名前解決から描画までの流れ\n流れ: DNS(IP) -> TCP -> HTTP\n比較: 観点 | A | B\n比較: 速度 | 速い | 遅い',
        intents=('knowledge',),
        format_id='knowledge_card',
    ))
    html_know = host.rich_view.toHtml()
    assert 'フロー図' in html_know and '比較テーブル' in html_know and '#c9a7ff' in html_know.lower()

    # 6. choice_cards (reverse_question -> #c2db89)
    host.set_proposal(Proposal(
        cutoff,
        '候補1: 入社1年目の目標は？ | 期待役割の確認\n候補2: チームの雰囲気は？ | 働き方の確認',
        intents=('reverse_question',),
        format_id='choice_cards',
    ))
    html_choice = host.rich_view.toHtml()
    assert '質問候補' in html_choice and '候補 1' in html_choice and '#c2db89' in html_choice.lower()

    host.close()
    host.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_knowledge_card_strips_step_numbers_and_normalizes_compare_header():
    text = (
        '結論: リクエストから応答までの流れ\n'
        '流れ: 1. URL解析(ドメイン抽出) -> ②DNS解決(IP取得) -> 3）TCP接続(3ウェイ)\n'
        '比較: SOAP | REST\n'
        '比較: データ形式 | XML | JSON\n'
        '比較: 呼び出し | 独自規約 | HTTP標準\n'
    )
    parsed = parse_knowledge_card(text)
    assert parsed is not None
    assert [s['title'] for s in parsed['flow']] == ['URL解析', 'DNS解決', 'TCP接続']
    assert parsed['compare_header'] == ['観点', 'SOAP', 'REST']
    assert parsed['compare_rows'] == [
        ['データ形式', 'XML', 'JSON'],
        ['呼び出し', '独自規約', 'HTTP標準'],
    ]


def test_streaming_propose_propagates_format_id_and_payload():
    class _FakeStreamModel:
        def __init__(self, text: str):
            self._text = text

        async def stream(self, request):
            del request
            yield AnswerDelta(self._text)

    async def _run(tag: str, question: str, reply: str) -> Proposal:
        planner = IntentPlanner(None, lambda prompt: _FakeStreamModel(reply))
        cutoff = Cutoff(1, (), question)
        routed, intents = planner._route_parts(cutoff, ((tag, question),), InterviewSettings(), DocumentIndex())
        plan = planner.build_plan(routed, intents)
        static_model = _StaticPlanner(plan, planner.responder)
        seen: list[Proposal] = []
        _, err = await generate_answer(
            Interview(), cutoff, InterviewSettings(), DocumentIndex(), static_model, monotonic_ns(), monotonic_ns(), seen.append,
        )
        assert err == ''
        return seen[-1]

    know = asyncio.run(_run(
        'knowledge',
        'TCPとUDPの違いは？',
        '結論: TCPは信頼性重視、UDPは速度重視\n比較: 観点 | TCP | UDP\n比較: 信頼性 | 高い | 低い\n比較: 速度 | 普通 | 高速',
    ))
    assert know.format_id == 'knowledge_card'
    assert know.payload is not None and know.payload['compare_header'] == ['観点', 'TCP', 'UDP']

    choice = asyncio.run(_run(
        'reverse_question',
        '最後に質問はありますか？',
        '候補1: 入社後の育成体制を教えてください。 | 成長環境の確認',
    ))
    assert choice.format_id == 'choice_cards'
    assert choice.payload is not None and len(choice.payload['choices']) == 1
