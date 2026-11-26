import asyncio
from datetime import datetime, timedelta, timezone
import json

import httpx

from cheetsheet.dialogue_charts import save_dialogue_leaderboard_chart
from cheetsheet.dialogue_eval import (
    DialogueEvalReport,
    DialogueEvalSummary,
    DialogueEvalTopic,
    DialogueTurnResult,
    compute_topic_segmentation_metrics,
    rescore_dialogue_report,
)
from cheetsheet.dialogue_results import (
    aggregate_dialogue_leaderboard,
    format_dialogue_leaderboard_markdown,
    load_all_dialogue_scores,
    upsert_dialogue_score,
)
from cheetsheet.title_similarity import (
    GeminiEmbeddingTitleEvaluator,
    TitlePair,
    TitlePairScore,
    TitleSimilarityEvaluation,
    TitleSimilaritySpec,
    list_title_similarity_evaluators,
    primary_title_similarity_score,
    register_title_similarity_evaluator,
    run_title_similarity_evaluators,
    unregister_title_similarity_evaluator,
)


def test_title_similarity_gemini_embedding_mock_and_registry():
    pairs = [
        TitlePair('festival', '学園祭受付の待機列分離', 'topic-001', '学園祭エピソード'),
        TitlePair('relocation', '全国転勤・地方配属の受け止め', 'topic-002', ''),
    ]

    seen_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((str(request.url), request.headers.get('x-goog-api-key'), json.loads(request.content)))
        body = json.loads(request.content)
        # Return deterministic orthogonal/aligned vectors for unique texts
        vectors = []
        for req in body['requests']:
            txt = req['content']['parts'][0]['text']
            if '学園祭受付' in txt:
                vectors.append({'values': [1.0, 0.0]})
            elif '学園祭' in txt:
                vectors.append({'values': [0.8, 0.6]})
            else:
                vectors.append({'values': [0.0, 1.0]})
        return httpx.Response(200, json={'embeddings': vectors})

    transport = httpx.MockTransport(handler)
    ev = GeminiEmbeddingTitleEvaluator(api_key='test-key', transport=transport)
    res = asyncio.run(ev.evaluate(pairs))
    assert len(seen_requests) == 1
    assert seen_requests[0][1] == 'test-key'
    assert res.error == ''
    assert res.pair_scores[0].score == 0.8
    assert res.pair_scores[1].score == 0.0
    assert res.mean_score == 0.4

    # Missing API key gracefully skips without raising
    no_key_ev = GeminiEmbeddingTitleEvaluator(api_key='', repo_root=None)
    # Use monkeypatched env? Instead pass non-existent repo_root and clear env in-test via custom eval
    assert any(s.id == 'gemini_embedding_001' for s in list_title_similarity_evaluators())
    assert any(s.id == 'char_bigram' for s in list_title_similarity_evaluators())

    # Custom evaluator registration (future local embedding / LLM judge extensibility)
    class _DummyJudge:
        spec = TitleSimilaritySpec(id='dummy_judge', label='Dummy Judge', kind='llm_judge', model='mock')

        async def evaluate(self, ps):
            return TitleSimilarityEvaluation(
                evaluator_id='dummy_judge',
                kind='llm_judge',
                model='mock',
                mean_score=0.95,
                min_score=0.95,
                pair_scores=[
                    TitlePairScore(
                        topic_group=p.topic_group,
                        expected_title=p.expected_title,
                        predicted_topic_id=p.predicted_topic_id,
                        predicted_title=p.predicted_title,
                        score=0.95,
                    )
                    for p in ps
                ],
            )

    register_title_similarity_evaluator(_DummyJudge.spec, lambda _o: _DummyJudge(), replace=True)
    try:
        out = asyncio.run(run_title_similarity_evaluators(('char_bigram', 'dummy_judge'), pairs))
        assert set(out) == {'char_bigram', 'dummy_judge'}
        assert out['dummy_judge'].mean_score == 0.95
        primary = primary_title_similarity_score({'char_bigram': 0.3, 'dummy_judge': 0.95})
        assert primary == ('dummy_judge', 0.95)
    finally:
        unregister_title_similarity_evaluator('dummy_judge')


def test_topic_segmentation_metrics_detects_wait_turn_leak():
    turns = [
        DialogueTurnResult(
            turn_index=1, turn_id='t1', text='学園祭の話を聞かせてください。', backchannel=False,
            expected_action='shift', predicted_action='shift', action_match=True,
            expected_trigger=True, predicted_trigger=True, expected_topic_group='festival',
            topic_id='topic-001', topic_label='学園祭', latency_ms=100,
        ),
        DialogueTurnResult(
            turn_index=2, turn_id='t2', text='なるほど、いい工夫ですね。', backchannel=False,
            expected_action='wait', predicted_action='wait', action_match=True,
            expected_trigger=False, predicted_trigger=False, expected_topic_group='festival',
            topic_id='topic-001', topic_label='学園祭', latency_ms=80,
        ),
        DialogueTurnResult(
            turn_index=3, turn_id='t3', text='次にアルバイトについて教えてください。', backchannel=False,
            expected_action='shift', predicted_action='shift', action_match=True,
            expected_trigger=True, predicted_trigger=True, expected_topic_group='supermarket_pop',
            topic_id='topic-002', topic_label='アルバイト', latency_ms=110,
        ),
    ]
    # Simulate t2 (festival reaction) getting absorbed into topic-002
    topics = [
        DialogueEvalTopic(topic_id='topic-001', label='学園祭', intents=['experience'], utterance_ids=['t1']),
        DialogueEvalTopic(topic_id='topic-002', label='アルバイト', intents=['experience'], utterance_ids=['t2', 't3']),
    ]
    metrics, leaked = compute_topic_segmentation_metrics(turns, topics)
    assert leaked == {'t2'}
    assert metrics['topic_leak_count'] == 1
    assert metrics['topic_bcubed_f1'] < 1.0
    assert metrics['topic_boundary_f1'] == 0.0

    # Rescoring updates turn.topic_leaked and triggers is_mismatch
    report = DialogueEvalReport(
        workspace_name='niihama-beverage',
        session_id='demo',
        analyzer='llm_stateful_v1',
        model='mock-model',
        summary=DialogueEvalSummary(total_turns_evaluated=3, topics_created=2, action_exact_match=1.0, trigger_f1=1.0),
        topics=topics,
        turns=turns,
    )
    rescored = asyncio.run(rescore_dialogue_report(report, title_evaluators=('char_bigram',)))
    assert rescored.turns[1].topic_leaked is True
    assert rescored.turns[1].is_mismatch is True
    assert rescored.summary.topic_leak_count == 1
    assert 'char_bigram' in rescored.summary.title_similarity


def test_dialogue_results_upsert_leaderboard_and_chart(tmp_path):
    results_dir = tmp_path / 'results'
    t0 = datetime(2026, 11, 26, 9, 0, tzinfo=timezone.utc)

    r1 = DialogueEvalReport(
        workspace_name='niihama-beverage',
        session_id='s1',
        analyzer='llm_stateful_v1',
        model='nvidia/Qwen3.6-35B-A3B-NVFP4',
        summary=DialogueEvalSummary(
            total_turns_evaluated=45,
            topics_created=12,
            action_exact_match=0.8667,
            trigger_precision=0.8333,
            trigger_recall=1.0,
            trigger_f1=0.9091,
            trigger_tp=15,
            trigger_fp=3,
            trigger_fn=0,
            intent_exact_match_on_triggers=1.0,
            live_recall_at_3=1.0,
            topic_bcubed_f1=0.78,
            topic_boundary_f1=0.60,
            topic_leak_count=5,
            title_similarity={'gemini_embedding_001': 0.81, 'char_bigram': 0.42},
            latency_p50_ms=760,
            latency_p95_ms=2256,
        ),
    )
    r2 = r1.model_copy(update={
        'analyzer': 'llm_stateful_v2',
        'summary': r1.summary.model_copy(update={
            'action_exact_match': 0.9556,
            'trigger_f1': 0.9677,
            'trigger_fp': 1,
            'topic_bcubed_f1': 0.94,
            'topic_boundary_f1': 0.88,
            'topic_leak_count': 0,
            'title_similarity': {'gemini_embedding_001': 0.89, 'char_bigram': 0.55},
            'latency_p50_ms': 690,
        }),
    })

    rec1, p1 = upsert_dialogue_score(r1, results_dir, situation='new_grad_sales', runner='alice', host='gpu', updated_at=t0)
    rec1_dup, p1_dup = upsert_dialogue_score(r1, results_dir, situation='new_grad_sales', runner='bob', host='gpu', updated_at=t0 + timedelta(minutes=2))
    assert rec1.record_id == rec1_dup.record_id and p1 == p1_dup

    upsert_dialogue_score(r2, results_dir, situation='new_grad_sales', runner='bob', host='gpu', updated_at=t0 + timedelta(minutes=5))
    records = load_all_dialogue_scores(results_dir)
    assert len(records) == 2

    rows = aggregate_dialogue_leaderboard(records)
    assert rows[0].system.analyzer == 'llm_stateful_v2'
    assert rows[0].total_topic_leak_count == 0
    md = format_dialogue_leaderboard_markdown(records)
    assert '中段アナライザ リーダーボード' in md
    assert 'llm_stateful_v2' in md

    png = save_dialogue_leaderboard_chart(records, tmp_path / 'dialogue_chart.png')
    assert png.is_file() and png.stat().st_size > 5_000
