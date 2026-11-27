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
        async def stream(self, _request):
            yield AnswerDelta('一言: 結論から簡潔にお伝えします。\n順1: 資料の具体例を順序立てて話す\n注意: 未測定の数値は断定しない')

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


def test_replay_checkpoints_fallback_to_dialogue_checkpoints():
    ws = Workspace(REPO_ROOT / 'examples/workspaces/niihama-beverage')
    conv = ConversationStore(ws.root).load('2027-04-15_05-30-00-main1-live')
    cps = checkpoints_for(ws, conv)
    # 15 trigger turns (continue/shift) from dialogue_checkpoints.json
    assert len(cps) == 15
    assert 't0003' in cps
    assert cps['t0003'].intents[0].value == 'self_intro'
