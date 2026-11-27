import asyncio
import json
from pathlib import Path

from cheetsheet.analyzers import AnalyzerSpec
from cheetsheet.core import AnswerDelta, AnswerRequest, Cutoff, Interview, InterviewSettings, Source, Speaker, Utterance
from cheetsheet.cue_card_eval import evaluate_cue_card
from cheetsheet.dialogue import (
    AnalyzedPart,
    DialogueState,
    TurnAction,
    TurnAnalysis,
    extract_spoken_points_local,
)
from cheetsheet.eval_engine import check_gates, format_markdown, run_suite
from cheetsheet.generation import analyze_and_generate
from cheetsheet.intent import IntentPlanner
from cheetsheet.llm import LLMConfig, _payload
from cheetsheet.search import DocumentIndex

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUITE = REPO_ROOT / 'eval' / 'suites' / 'default.json'


def test_cue_card_quality_passes_clean_grounded_card():
    answer = (
        '一言: スマホ時計で数回測った目安です\n'
        '順1: 最後尾の服を目印に12分から7分を確認\n'
        '順2: 巡回の先輩へ現場判断を事後共有\n'
        '注意: 厳密な計測値と言い切らない'
    )
    q = evaluate_cue_card(
        answer,
        intents=['experience'],
        grounding_texts=['待ち時間が12分から7分に減ったことをスマホ時計で数回確認した。'],
        prior_spoken_texts=['受付班で1人を前に出して案内専任にしました。'],
    )
    assert q.applicable is True
    assert q.structure_ok is True
    assert q.glanceable_ok is True
    assert q.citation_clean is True
    assert q.caution_present is True
    assert q.ungrounded_numbers == []
    assert q.warnings == []


def test_cue_card_quality_detects_id_leaks_ungrounded_numbers_and_redundancy():
    answer = (
        '一言: S19の提案営業で売上が35%増えましたと胸を張って言い切る長い話し出しのテスト文\n'
        '順1: 案内POPを設置したら売上が50万円伸びた [[S18]]\n'
        '順2: S29の通り現場で地道に頑張りました'
    )
    q = evaluate_cue_card(
        answer,
        intents=['experience'],
        grounding_texts=['無糖飲料の案内POPを設置したところ、場所を聞かれる回数が減った。売上は未計測。'],
        prior_spoken_texts=[],
    )
    assert q.structure_ok is True
    assert q.glanceable_ok is False  # hook > 35 chars
    assert q.citation_clean is False
    assert set(q.raw_id_leaks) >= {'S19', '[[S18]]', 'S29'}
    assert '35%' in q.ungrounded_numbers and '50万円' in q.ungrounded_numbers
    assert len(q.warnings) >= 3

    # High overlap with prior spoken utterance triggers redundancy warning.
    repeated = (
        '一言: 受付班で案内専任を配置しました\n'
        '順1: 受付班で案内専任を配置して列を分離しました'
    )
    q_dup = evaluate_cue_card(
        repeated,
        intents=['experience'],
        grounding_texts=['受付班で案内専任を配置した。'],
        prior_spoken_texts=['受付班で案内専任を配置して列を分離しました。'],
    )
    assert q_dup.spoken_overlap_ratio is not None and q_dup.spoken_overlap_ratio >= 0.65
    assert any('重複率' in w for w in q_dup.warnings)

    # Pure opening/closing is marked not applicable.
    q_open = evaluate_cue_card('よろしくお願いいたします。', intents=['opening'])
    assert q_open.applicable is False
    q_close = evaluate_cue_card('本日はありがとうございました。', intents=['closing'])
    assert q_close.applicable is False


def test_dialogue_state_accumulates_spoken_points_and_injects_into_answer_payload():
    state = DialogueState()
    state.record('t1', Utterance(Speaker.INTERVIEWER, 0, 1, '学園祭の受付班の工夫を教えてください。'))
    state.apply_analysis(TurnAnalysis(
        action=TurnAction.SHIFT,
        topic_label='学園祭の受付班',
        resolved_question='学園祭の受付班の工夫を教えてください。',
        parts=(AnalyzedPart('experience', '学園祭の受付班の工夫を教えてください。'),),
        utterance_ids=('t1',),
    ))
    state.record('t2', Utterance(
        Speaker.USER, 1, 2,
        'はい、受付で案内と配布が混ざって詰まっていたので、同期3人に相談して1人を案内専任にしました。',
    ))
    points = state.active_spoken_points()
    assert points and any('案内専任' in p for p in points)
    assert extract_spoken_points_local('はい、ありがとうございます。') == ()

    # Follow-up question in the same topic passes accumulated spoken_points to AnswerRequest & LLM payload.
    state.record('t3', Utterance(Speaker.INTERVIEWER, 2, 3, 'その12分から7分はどう測ったんですか？'))
    seen_requests: list[AnswerRequest] = []

    class StubAnalyzer:
        spec = AnalyzerSpec(id='stub', label='Stub', description='test', requires_llm=False)

        async def analyze(self, _state, _settings, *, catalog=()):
            del catalog
            return TurnAnalysis(
                action=TurnAction.CONTINUE,
                topic_label='学園祭の受付班',
                resolved_question='12分から7分の測り方は？',
                parts=(AnalyzedPart('experience', '12分から7分の測り方は？'),),
                utterance_ids=('t3',),
            )

    class CaptureModel:
        async def stream(self, request: AnswerRequest):
            seen_requests.append(request)
            yield AnswerDelta('一言: スマホ時計で数回測った目安です\n順1: 最後尾の服を目印に確認')

    planner = IntentPlanner(StubAnalyzer(), lambda _prompt: CaptureModel())
    index = DocumentIndex([Source('S1', 'exp.md', 1, 2, '待ち時間をスマホ時計で12分から7分に短縮。', 'r1', 'experience')])
    _, timing, err = asyncio.run(analyze_and_generate(
        Interview(), state, None, InterviewSettings(), index,
        StubAnalyzer(), planner, 0, 0, lambda _p: None,
    ))
    assert err == '' and timing is not None
    assert len(seen_requests) == 1
    assert seen_requests[0].spoken_points == points
    payload = json.loads(_payload(seen_requests[0]))
    assert payload['この話題で応募者が既に話した要点'] == list(points)

    # Disabling avoid_repetition omits spoken_points from AnswerRequest and LLM payload.
    seen_requests.clear()
    _, timing_off, err_off = asyncio.run(analyze_and_generate(
        Interview(), state, None, InterviewSettings(), index,
        StubAnalyzer(), planner, 0, 0, lambda _p: None, avoid_repetition=False,
    ))
    assert err_off == '' and timing_off is not None
    assert len(seen_requests) == 1
    assert seen_requests[0].spoken_points == ()
    payload_off = json.loads(_payload(seen_requests[0]))
    assert 'この話題で応募者が既に話した要点' not in payload_off


def test_stage4_e2e_suite_computes_cue_card_metrics_and_gates():
    class CleanCueModel:
        def __init__(self, prompt: str = ''):
            self._prompt = prompt

        async def stream(self, request):
            citation = (request.evidence[0].id,) if request.evidence else ()
            if '候補1:' in self._prompt:
                yield AnswerDelta(
                    '候補1: 入社後の育成体制について教えてください。 | 成長環境と期待役割の確認\n'
                    '注意: 説明済み事項の重複を避ける',
                    citation,
                )
                return
            yield AnswerDelta(
                '一言: 結論から簡潔にお伝えします\n'
                '順1: 資料に基づく具体点を共有\n'
                '注意: 未確認の数値は言い切らない',
                citation,
            )

    class StubAnalyzer:
        spec = AnalyzerSpec(id='stub-e2e', label='Stub E2E', description='test', requires_llm=False)

        async def analyze(self, state, _settings, *, catalog=()):
            del catalog
            pending = state.pending_interviewer_utterances()
            q = pending[-1].utterance.text if pending else ''
            intent = 'self_intro' if '自己紹介' in q else ('reverse_question' if '聞いておきたい' in q else 'experience')
            return TurnAnalysis(
                action=TurnAction.SHIFT,
                topic_label='テスト話題',
                resolved_question=q,
                parts=(AnalyzedPart(intent, q),),
                utterance_ids=state.pending_interviewer_ids,
            )

    report = asyncio.run(run_suite(
        DEFAULT_SUITE,
        stage='e2e',
        repo_root=REPO_ROOT,
        llm_config=LLMConfig('http://localhost:8000/v1', 'mock-model'),
        groups={'aoba-demo'},
        model_factory=lambda _cfg: IntentPlanner(StubAnalyzer(), lambda p: CleanCueModel(p)),
    ))
    s = report.summary
    assert s.cue_card_count == 6
    assert s.cue_card_structure_rate == 1.0
    assert s.cue_card_glanceable_rate == 1.0
    assert s.citation_clean_rate == 1.0
    assert s.ungrounded_number_rate == 0.0
    assert s.first_sentence_p50_ms is not None
    assert check_gates(report, {
        'min_cue_card_structure_rate': 0.9,
        'min_cue_card_glanceable_rate': 0.9,
        'min_citation_clean_rate': 1.0,
        'max_ungrounded_number_rate': 0.0,
    }) == []
    md = format_markdown(report)
    assert 'Cue Card Structure / Glanceable' in md
    assert 'First Sentence p50 / p95' in md
    assert 'Avoid repetition: `True`' in md

    # Running with avoid_repetition=False records the flag and skips injecting spoken_points.
    report_off = asyncio.run(run_suite(
        DEFAULT_SUITE,
        stage='e2e',
        repo_root=REPO_ROOT,
        llm_config=LLMConfig('http://localhost:8000/v1', 'mock-model'),
        groups={'aoba-demo'},
        avoid_repetition=False,
        model_factory=lambda _cfg: IntentPlanner(StubAnalyzer(), lambda p: CleanCueModel(p)),
    ))
    assert report_off.avoid_repetition is False
    assert all(c.spoken_points == [] for c in report_off.cases)
    assert 'Avoid repetition: `False`' in format_markdown(report_off)
