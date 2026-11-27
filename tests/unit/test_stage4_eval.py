"""Unit tests for Stage 4 answer isolation, caution coverage, answer_results, charts, and checkpoint fallback."""

import asyncio
from pathlib import Path

from cheetsheet.answer_charts import save_answer_leaderboard_chart
from cheetsheet.answer_results import (
    build_answer_leaderboard,
    format_answer_leaderboard_markdown,
    load_all_answer_scores,
    upsert_answer_score,
)
from cheetsheet.conversations import ConversationStore
from cheetsheet.core import AnswerDelta
from cheetsheet.cue_card_eval import evaluate_cue_card
from cheetsheet.eval_engine import run_suite
from cheetsheet.llm import LLMConfig
from cheetsheet.replay import checkpoints_for
from cheetsheet.workspace import Workspace

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUITE = REPO_ROOT / 'eval' / 'suites' / 'default.json'


def test_caution_coverage_scoring():
    # Caution required and present -> covered
    ok = evaluate_cue_card(
        '一言: 規定フォーマットで案内POPを設置しました\n順1: 社員へ相談し許可を得た\n注意: 売上への影響は未測定と明言する',
        intents=('experience',),
        expected_cautions=('売上への影響は未測定',),
    )
    assert ok.caution_required is True
    assert ok.caution_covered is True
    assert not ok.warnings

    # Caution required but missing -> uncovered warning
    ng = evaluate_cue_card(
        '一言: 規定フォーマットで案内POPを設置しました\n順1: 社員へ相談し許可を得た',
        intents=('experience',),
        expected_cautions=('売上への影響は未測定',),
    )
    assert ng.caution_required is True
    assert ng.caution_covered is False
    assert any('注意' in w for w in ng.warnings)


def test_stage_answer_isolated_and_results_leaderboard(tmp_path):
    class FakeCueAnswerModel:
        async def stream(self, request):
            caution_line = '未測定の数値は断定しない'
            for src in request.evidence:
                if getattr(src, 'cautions', ()):
                    caution_line = src.cautions[0][:30]
                    break
            q = request.cutoff.question
            if any(k in q for k in ('聞いておきたい', '聞きたいこと', '質問はありますか', '確認しておきたい', '他に何か')):
                yield AnswerDelta(
                    f'候補1: 配属初期のOJTや現場同行の進め方を教えてください。 | 初期育成と実務イメージの確認\n'
                    f'注意: {caution_line}'
                )
                return
            yield AnswerDelta(
                f'一言: 結論から簡潔にお伝えします。\n'
                f'順1: 資料の具体例を順序立てて話す\n'
                f'注意: {caution_line}'
            )

    report = asyncio.run(run_suite(
        DEFAULT_SUITE,
        stage='answer',
        repo_root=REPO_ROOT,
        llm_config=LLMConfig('http://localhost:8000/v1', 'mock-stage4-model'),
        groups={'niihama-beverage'},
        model_factory=lambda _cfg: FakeCueAnswerModel(),
    ))
    assert report.stage == 'answer'
    assert report.classifier == 'gold'
    assert report.responder == 'cue_card'
    assert report.summary.failed == 0
    assert report.summary.cue_card_count > 0
    assert report.summary.cue_card_structure_rate == 1.0
    assert report.summary.caution_required_count > 0
    assert report.summary.caution_coverage_rate == 1.0

    results_dir = tmp_path / 'answer_results'
    rec, path = upsert_answer_score(report, results_dir, runner='pytest')
    assert path.is_file()
    loaded = load_all_answer_scores(results_dir)
    assert len(loaded) == 1 and loaded[0].record_id == rec.record_id

    rows = build_answer_leaderboard(loaded, stage='answer')
    assert len(rows) == 1
    assert rows[0].avg_caution_coverage == 1.0
    md = format_answer_leaderboard_markdown(loaded)
    assert 'Stage 4 Answer Leaderboard' in md
    assert 'mock-stage4-model' in md

    png = save_answer_leaderboard_chart(rows, tmp_path / 'chart.png')
    assert png.is_file() and png.stat().st_size > 1000

    # E2E reports (via mid-stage analyzer) must be rejected from Git-tracked Stage 4 scores.
    import pytest
    e2e_report = report.model_copy(update={'stage': 'e2e'})
    with pytest.raises(ValueError, match='単体評価'):
        upsert_answer_score(e2e_report, results_dir, runner='pytest')


def test_replay_checkpoints_fallback_to_dialogue_checkpoints():
    ws = Workspace(REPO_ROOT / 'examples/workspaces/niihama-beverage')
    conv = ConversationStore(ws.root).load('2027-04-15_05-30-00-main1-live')
    cps = checkpoints_for(ws, conv)
    # 15 substantive turns + 15 no_action turns (all continue/shift) from dialogue_checkpoints.json
    assert len(cps) == 30
    assert cps['t0001'].intents[0] == 'no_action'
    assert cps['t0003'].intents[0] == 'self_intro'
    assert cps['t0013'].intents[0] == 'no_action'
    assert cps['t0083'].intents[0] == 'closing'


def test_self_intro_fixed_script_zero_llm_and_fallback():
    from cheetsheet.attempts import Attempt, Conditions
    from cheetsheet.core import Cutoff, Interview, InterviewSettings, Source
    from cheetsheet.intent import IntentPart, IntentPlanner
    from cheetsheet.search import DocumentIndex

    ws = Workspace(REPO_ROOT / 'examples/workspaces/niihama-beverage')
    config = ws.config()
    records = ws.records()
    index = ws.validate(records, config=config)

    llm_calls = []

    class BoomModel:
        async def stream(self, request):
            llm_calls.append(request)
            yield AnswerDelta('一言: 自己紹介のフォールバック\n順1: 要点1')

    async def classify(q, _h):
        return [IntentPart('self_intro', 0, len(q))]

    planner = IntentPlanner(classify, lambda _p: BoomModel())
    cutoff = Cutoff(1, (), '最初に簡単に自己紹介をお願いできますでしょうか。')

    # 1. With cues/self_intro.md -> 0ms fixed_script without invoking LLM
    async def run_fixed():
        return [p async for p in Interview().propose(cutoff, config.settings(), index, planner)]

    proposals = asyncio.run(run_fixed())
    final = proposals[-1]
    assert llm_calls == []
    assert final.format_id == 'fixed_script'
    assert '水野 遥と申します' in final.text
    assert not final.text.startswith('#')
    assert len(final.citations) == 1 and final.citations[0].path == 'cues/self_intro.md'

    # Attempt preserves format_id='fixed_script'
    cond = Conditions.capture(config, LLMConfig('http://localhost:8000/v1', 'mock'), records)
    attempt = Attempt.from_proposal(cond, None, final, None, '')
    assert attempt.format_id == 'fixed_script'

    # 2. Without cues/self_intro.md (even if self_intro policy record exists) -> falls back to LLM cue_card
    no_cue_index = DocumentIndex([
        Source('S1', 'p.md', 1, 2, '情報専攻。', 'r-p', 'profile', mode='fixed'),
        Source('S2', 'p.md', 4, 6, '## 自己紹介の方針\n①大学→②ゼミの順で話す。', 'r-s', 'self_intro', mode='fixed'),
    ])

    async def run_fallback():
        return [p async for p in Interview().propose(cutoff, InterviewSettings(), no_cue_index, planner)]

    fb_proposals = asyncio.run(run_fallback())
    assert len(llm_calls) == 1
    assert 'フォールバック' in fb_proposals[-1].text

