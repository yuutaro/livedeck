"""Unit tests for Layer 2 SpeechUnit, Stage 1.5 TranscriptRefiners, and Stage 1.5 eval stack."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from livedeck.core import Speaker, Utterance
from livedeck.dialogue import (
    AnalyzedPart, DialogueState, RefinementResult, SpeechUnit, TurnAction, TurnAnalysis,
)
from livedeck.llm import LLMConfig
from livedeck.refiner_charts import render_refiner_charts_png
from livedeck.refiner_eval import evaluate_refiner_on_stt_report
from livedeck.refiner_results import (
    aggregate_refiner_leaderboard, load_refiner_score_records, record_from_report,
    render_refiner_leaderboard_markdown, save_refiner_score_record,
)
from livedeck.refiners import DEFAULT_REFINER, build_refiner, list_refiners
from livedeck.refiners.llm_refiner_v1 import LLMTranscriptRefiner
from livedeck.stt_eval import STTChunk, STTEvalReport, STTEvalSummary, STTTurnResult
from livedeck.transcript_topics import topic_map_from_dialogue_state


def test_refiner_registry_lists_all_builtins():
    ids = [spec.id for spec in list_refiners()]
    assert DEFAULT_REFINER == 'llm_refiner_v1'
    assert ids == ['passthrough', 'merge_bubbles_v1', 'llm_refiner_v1']
    assert build_refiner('passthrough').spec.requires_llm is False
    assert build_refiner('merge_bubbles_v1').spec.requires_llm is False
    with pytest.raises(ValueError):
        build_refiner('llm_refiner_v1', None)


def test_dialogue_state_apply_refinement_merge_split_and_topic_propagation():
    state = DialogueState()
    state.record('t1', Utterance(Speaker.INTERVIEWER, 0, 1_000_000_000, 'スーパーのアルバイトで'))
    state.record('t2', Utterance(Speaker.USER, 1_100_000_000, 1_400_000_000, 'はい'))
    state.record('t3', Utterance(Speaker.INTERVIEWER, 1_500_000_000, 3_000_000_000, '無糖飲料のポップ提案について教えてください。'))

    # 1. N -> 1 merge across intervening applicant backchannel
    refiner = build_refiner('merge_bubbles_v1')
    u1, u2, u3 = (u.unit_id for u in state.units)
    res = refiner.refine_sync(state, Speaker.INTERVIEWER, target_unit_ids=(u3,))
    assert res.changed is True
    assert res.replace_unit_ids == (u1, u3)
    assert len(res.new_units) == 1
    assert res.new_units[0].source_chunk_ids == ('t1', 't3')
    assert [s.chunk_id for s in res.new_units[0].source_spans] == ['t1', 't3']
    assert 'スーパーのアルバイトで無糖飲料のポップ提案について教えてください。' == res.new_units[0].text

    updated = state.apply_refinement(res)
    assert len(updated) == 1
    merged_id = updated[0].unit_id
    assert merged_id == 'u0004'
    # Layer 1 raw_chunks remain immutable (3 chunks), Layer 2 units merged to 2 (merged + u2 backchannel)
    assert len(state.raw_chunks) == 3
    assert len(state.units) == 2
    assert state.pending_interviewer_ids == (merged_id,)

    # Apply analysis -> TopicSegment references Layer 2 unit_id
    topic = state.apply_analysis(TurnAnalysis(
        action=TurnAction.SHIFT,
        topic_label='スーパーPOP提案',
        resolved_question='スーパーのアルバイトでの無糖飲料POP提案について教えてください。',
        parts=(AnalyzedPart('experience'),),
        utterance_ids=(merged_id,),
    ))
    assert topic is not None
    assert topic.unit_ids == (merged_id,)
    assert topic.utterance_ids == (merged_id,)

    # 2. Record applicant speech and apply 1 -> 2 split + typo fix
    state.record('t4', Utterance(Speaker.USER, 3_500_000_000, 8_000_000_000, 'にい浜のスーパーで無糖茶のポップを置きました。あと売り上げが2割増えました。'))
    u4 = state.units[-1].unit_id
    split_res = RefinementResult(
        replace_unit_ids=(u4,),
        new_units=(
            SpeechUnit('', Speaker.USER, 3_500_000_000, 5_500_000_000, '新居浜のスーパーで無糖茶のPOPを置きました。', ('t4',), False, True),
            SpeechUnit('', Speaker.USER, 5_500_000_000, 8_000_000_000, 'あと売上が2割増えました。', ('t4',), False, True),
        ),
        refiner_id='llm_refiner_v1',
        changed=True,
    )
    split_units = state.apply_refinement(split_res)
    assert len(split_units) == 2
    s1, s2 = (u.unit_id for u in split_units)
    assert [u.unit_id for u in state.units] == [merged_id, u2, s1, s2]
    assert state.active_topic is not None
    assert state.active_topic.unit_ids == (merged_id, s1, s2)
    # Cutoff.history must come from purified Layer 2 SpeechUnits
    cutoff = state.cutoff_for_active_topic()
    assert cutoff is not None
    texts = [u.text for u in cutoff.history]
    assert '新居浜のスーパーで無糖茶のPOPを置きました。' in texts
    assert 'あと売上が2割増えました。' in texts
    assert not any('にい浜' in t for t in texts)
    # topic_map_from_dialogue_state maps Layer 2 unit end_ns
    tmap = topic_map_from_dialogue_state(state)
    assert 5_500_000_000 in tmap
    assert 8_000_000_000 in tmap
    assert tmap[8_000_000_000].label == 'スーパーPOP提案'


def test_merge_bubbles_does_not_merge_across_substantive_other_speaker_or_large_gap():
    state = DialogueState()
    state.record('t1', Utterance(Speaker.INTERVIEWER, 0, 1_000_000_000, '最初の質問です。'))
    state.record('t2', Utterance(Speaker.USER, 1_200_000_000, 3_000_000_000, '私は愛媛大学の学生です。'))
    state.record('t3', Utterance(Speaker.INTERVIEWER, 3_200_000_000, 4_000_000_000, '次の質問です。'))

    refiner = build_refiner('merge_bubbles_v1')
    res = refiner.refine_sync(state, Speaker.INTERVIEWER, target_unit_ids=(state.units[-1].unit_id,))
    assert res.changed is False

    # Large gap (> 6s) also prevents merging
    state2 = DialogueState()
    state2.record('t1', Utterance(Speaker.USER, 0, 1_000_000_000, '最初はこうでした。'))
    state2.record('t2', Utterance(Speaker.USER, 9_000_000_000, 10_000_000_000, '別件ですが。'))
    res2 = refiner.refine_sync(state2, Speaker.USER, target_unit_ids=(state2.units[-1].unit_id,))
    assert res2.changed is False

    # Low start-token confidence fragment merges with preceding statement within 1.8s
    state3 = DialogueState()
    state3.record('t1', Utterance(Speaker.USER, 0, 2_000_000_000, '一番具体的。'))
    state3.record('t2', Utterance(Speaker.USER, 2_200_000_000, 3_500_000_000, '気に重なったためです。'), first_token_prob=0.29)
    res3 = refiner.refine_sync(state3, Speaker.USER, target_unit_ids=(state3.units[-1].unit_id,))
    assert res3.changed is True
    assert '気に重なったためです。' in res3.new_units[0].text


def test_llm_refiner_merge_typo_fix_and_safe_fallback():
    state = DialogueState()
    state.record('t1', Utterance(Speaker.USER, 0, 2_000_000_000, 'にい浜飲料の'))
    state.record('t2', Utterance(Speaker.USER, 2_200_000_000, 4_000_000_000, 'せとうち緑茶が好きです。'))
    u1, u2 = (u.unit_id for u in state.units)

    class FakeLLMRefiner(LLMTranscriptRefiner):
        def __init__(self, reply: dict):
            super().__init__(LLMConfig('http://localhost:8000/v1', 'mock-model', ''))
            self._reply = reply

        async def _complete(self, instructions, payload, schema):
            return self._reply

    good = FakeLLMRefiner({
        'units': [{
            'text': '新居浜飲料の瀬戸内緑茶が好きです。',
            'source_unit_ids': [u1, u2],
            'merge_with_previous': False,
        }]
    })
    res = asyncio.run(good.refine(state, Speaker.USER, glossary=('新居浜飲料', '瀬戸内緑茶')))
    assert res.changed is True
    assert res.new_units[0].text == '新居浜飲料の瀬戸内緑茶が好きです。'
    assert res.new_units[0].source_chunk_ids == ('t1', 't2')

    # Partial coverage must safely degrade (changed=False)
    bad = FakeLLMRefiner({
        'units': [{
            'text': '新居浜飲料の',
            'source_unit_ids': [u1],
            'merge_with_previous': False,
        }]
    })
    res_bad = asyncio.run(bad.refine(state, Speaker.USER))
    assert res_bad.changed is False
    assert res_bad.warning == 'partial_coverage'

    # Product reading candidates are forwarded in payload when phonetically similar spans exist
    seen_payloads: list[dict] = []

    class CaptureRefiner(LLMTranscriptRefiner):
        async def _complete(self, instructions, payload, schema):
            del instructions, schema
            seen_payloads.append(payload)
            return {'units': [{'text': '澄み茶のパッケージを見ました。', 'source_unit_ids': ['u0001'], 'merge_with_previous': False}]}

    st_prod = DialogueState()
    st_prod.record('t1', Utterance(Speaker.INTERVIEWER, 0, 2_000_000_000, 'すみちゃのパッケージを見ました。'))
    cap = CaptureRefiner(LLMConfig(base_url='http://localhost/v1', model='mock'))
    res_prod = asyncio.run(cap.refine(
        st_prod,
        Speaker.INTERVIEWER,
        products=(('澄み茶', 'すみちゃ'), ('無関係飲料', 'むかんけいいんりょう')),
    ))
    assert res_prod.changed is True
    assert seen_payloads and 'product_candidates' in seen_payloads[0]
    assert any(c['product_name'] == '澄み茶' for c in seen_payloads[0]['product_candidates'])


def test_refiner_eval_results_and_charts(tmp_path: Path):
    stt_report = STTEvalReport(
        workspace_name='demo-ws',
        session_id='s01',
        backend='qwen3_asr',
        segmenter='soft_pause_6s_cap18_relax_v1',
        summary=STTEvalSummary(total_turns=2),
        turns=[
            STTTurnResult(
                turn_index=1, turn_id='t001', speaker='i',
                start_ns=0, end_ns=3_000_000_000, duration_ms=3000,
                reference='自己紹介をお願いします。',
            ),
            STTTurnResult(
                turn_index=2, turn_id='t002', speaker='u',
                start_ns=3_500_000_000, end_ns=8_000_000_000, duration_ms=4500,
                reference='愛媛大学の山本で、経済学部で学んでいます。',
            ),
        ],
        raw_chunks=[
            STTChunk(chunk_index=1, speaker='i', start_ns=0, end_ns=1_400_000_000, duration_ms=1400, text='自己紹介を'),
            STTChunk(chunk_index=2, speaker='i', start_ns=1_500_000_000, end_ns=3_000_000_000, duration_ms=1500, text='お願いします。'),
            STTChunk(chunk_index=3, speaker='u', start_ns=3_500_000_000, end_ns=5_500_000_000, duration_ms=2000, text='愛媛大学の山本で、'),
            STTChunk(chunk_index=4, speaker='u', start_ns=5_600_000_000, end_ns=8_000_000_000, duration_ms=2400, text='経済学部で学んでいます。'),
        ],
    )

    rep_pass = asyncio.run(evaluate_refiner_on_stt_report(stt_report, refiner_id='passthrough'))
    rep_merge = asyncio.run(evaluate_refiner_on_stt_report(stt_report, refiner_id='merge_bubbles_v1'))

    assert rep_pass.summary.raw_fragmentation == 2.0
    assert rep_pass.summary.refined_fragmentation == 2.0
    assert rep_merge.summary.refined_fragmentation == 1.0
    assert rep_merge.summary.boundary_f1 == 1.0
    assert rep_merge.summary.over_merge_count == 0

    results_dir = tmp_path / 'refiner_results'
    save_refiner_score_record(record_from_report(rep_pass), results_dir)
    save_refiner_score_record(record_from_report(rep_merge), results_dir)

    loaded = load_refiner_score_records(results_dir)
    assert len(loaded) == 2
    board = aggregate_refiner_leaderboard(loaded)
    assert len(board) == 2
    md = render_refiner_leaderboard_markdown(loaded)
    assert 'merge_bubbles_v1' in md
    assert 'passthrough' in md

    png = render_refiner_charts_png(loaded)
    assert png.startswith(b'\x89PNG')


def test_llm_refiner_merge_failsafe_inserts_space_for_english():
    from livedeck.core import Speaker
    from livedeck.dialogue import SpeechUnit
    from livedeck.refiners.llm_refiner_v1 import _build_units_from_llm_output

    prev_en = SpeechUnit('u0001', Speaker.INTERVIEWER, 1, 2, 'Could you tell me more about', ('t0001',))
    target_en = SpeechUnit('u0002', Speaker.INTERVIEWER, 2, 3, 'your part-time stocking job at the supermarket?', ('t0002',))
    res_en = _build_units_from_llm_output(
        {'units': [{'text': 'your part-time stocking job at the supermarket?', 'source_unit_ids': ['u0002'], 'merge_with_previous': True}]},
        speaker=Speaker.INTERVIEWER,
        prev_unit=prev_en,
        targets=(target_en,),
        refiner_id='llm_refiner_v1',
        latency_ms=5,
    )
    assert res_en.changed is True
    assert res_en.new_units[0].text == 'Could you tell me more about your part-time stocking job at the supermarket?'

    prev_ja = SpeechUnit('u0001', Speaker.INTERVIEWER, 1, 2, 'アルバイトの品出しについて', ('t0001',))
    target_ja = SpeechUnit('u0002', Speaker.INTERVIEWER, 2, 3, 'もう少し詳しく教えてください。', ('t0002',))
    res_ja = _build_units_from_llm_output(
        {'units': [{'text': 'もう少し詳しく教えてください。', 'source_unit_ids': ['u0002'], 'merge_with_previous': True}]},
        speaker=Speaker.INTERVIEWER,
        prev_unit=prev_ja,
        targets=(target_ja,),
        refiner_id='llm_refiner_v1',
        latency_ms=5,
    )
    assert res_ja.changed is True
    assert res_ja.new_units[0].text == 'アルバイトの品出しについてもう少し詳しく教えてください。'
