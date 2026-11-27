from cheetsheet.dialogue_eval import (
    DialogueEvalReport,
    DialogueEvalSummary,
    DialogueEvalTopic,
    DialogueTurnResult,
)
from cheetsheet.dialogue_eval_view import DialogueEvalPage
from cheetsheet.llm import LLMConfig
from cheetsheet.title_similarity import TitlePairScore, TitleSimilarityEvaluation


def _sample_dialogue_report(analyzer: str = 'llm_stateful_v1', leak: bool = True) -> DialogueEvalReport:
    return DialogueEvalReport(
        workspace_name='niihama-beverage',
        session_id='2027-04-15_05-30-00-main1-live',
        analyzer=analyzer,
        model='nvidia/Qwen3.6-35B-A3B-NVFP4',
        summary=DialogueEvalSummary(
            total_turns_evaluated=2,
            topics_created=2,
            expected_topics_count=2,
            action_exact_match=1.0,
            trigger_precision=1.0,
            trigger_recall=1.0,
            trigger_f1=1.0,
            trigger_tp=1,
            trigger_fp=0,
            trigger_fn=0,
            intent_exact_match_on_triggers=1.0,
            live_recall_at_3=1.0,
            topic_bcubed_f1=0.75 if leak else 1.0,
            topic_boundary_f1=0.5 if leak else 1.0,
            topic_leak_count=1 if leak else 0,
            title_similarity={'gemini_embedding_001': 0.85, 'char_bigram': 0.45},
            latency_p50_ms=700,
            latency_p95_ms=900,
        ),
        topics=[
            DialogueEvalTopic(topic_id='topic-001', label='学園祭エピソード', intents=['experience'], utterance_ids=['t0017']),
            DialogueEvalTopic(topic_id='topic-002', label='スーパーPOP', intents=['experience'], utterance_ids=['t0026']),
        ],
        turns=[
            DialogueTurnResult(
                turn_index=17, turn_id='t0017', text='学園祭の工夫を教えてください。', backchannel=False,
                expected_action='shift', predicted_action='shift', action_match=True,
                expected_trigger=True, predicted_trigger=True,
                expected_topic_group='festival', expected_topic_label='学園祭受付の待機列分離',
                expected_intents=['experience'], predicted_intents=['experience'], intent_match=True,
                topic_id='topic-001', topic_label='学園祭エピソード', topic_leaked=False, latency_ms=700,
            ),
            DialogueTurnResult(
                turn_index=26, turn_id='t0026', text='なるほど、工夫されましたね。', backchannel=False,
                expected_action='wait', predicted_action='wait', action_match=True,
                expected_trigger=False, predicted_trigger=False,
                expected_topic_group='festival', expected_topic_label='学園祭受付の待機列分離',
                expected_intents=[], predicted_intents=[], intent_match=None,
                topic_id='topic-002', topic_label='スーパーPOP', topic_leaked=leak, latency_ms=650,
            ),
        ],
        title_evaluations={
            'gemini_embedding_001': TitleSimilarityEvaluation(
                evaluator_id='gemini_embedding_001',
                kind='embedding',
                model='gemini-embedding-001',
                mean_score=0.85,
                min_score=0.85,
                pair_scores=[
                    TitlePairScore(
                        topic_group='festival',
                        expected_title='学園祭受付の待機列分離',
                        predicted_topic_id='topic-001',
                        predicted_title='学園祭エピソード',
                        score=0.85,
                    )
                ],
            ),
        },
    )


def test_dialogue_eval_page_two_tabs_and_matplotlib_report(qt_app, tmp_path):
    results_dir = tmp_path / 'dialogue-results'
    page = DialogueEvalPage(
        lambda: LLMConfig('http://localhost:8000/v1', 'mock'),
        repo_root=tmp_path,
        results_dir=results_dir,
    )
    assert page.main_tabs.count() == 3
    assert page.main_tabs.tabText(0) == '会話比較'
    assert page.main_tabs.tabText(1) == '単発テスト'
    assert page.main_tabs.tabText(2) == 'レポート'

    report = _sample_dialogue_report('llm_stateful_v1', leak=True)
    page.apply_report(report)
    assert '話題 B-cubed' in page.summary_bar.text()
    assert '誤帰属 1件' in page.summary_bar.text()
    assert 'gemini_embedding_001' in page.summary_bar.text()
    assert '感想誤帰属(Leak)' in page.detail_view.toPlainText()
    assert 'gemini_embedding_001=0.850' in page.detail_view.toPlainText()

    # Completing an evaluation writes lightweight score JSON and auto-populates matplotlib chart & table
    page._on_completed(report, '')
    saved_scores = list(results_dir.glob('*.json'))
    assert len(saved_scores) == 1
    assert page.leaderboard_table.rowCount() == 1
    assert len(page.chart_canvas.figure.axes) == 4
    assert page.title_metric_combo.findData('gemini_embedding_001') >= 0

    page.close()
    page.deleteLater()
    qt_app.processEvents()
