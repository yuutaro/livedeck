import asyncio

import pytest

from cheetsheet.core import InterviewSettings, Speaker, Utterance
from cheetsheet.dialogue import (
    AnalyzedPart,
    DialogueState,
    HeuristicDialogueAnalyzer,
    LLMDialogueAnalyzer,
    TopicStatus,
    TurnAction,
    TurnAnalysis,
    _build_llm_instructions,
    _build_llm_schema,
    _normalize_analysis,
    build_analyzer,
    is_backchannel,
)
from cheetsheet.taxonomy import DEFAULT_TAG_REGISTRY, IntentTagSpec, TagRegistry, default_tag_registry


def _u(idx: int, speaker: Speaker, text: str) -> Utterance:
    return Utterance(speaker, idx, idx + 1, text)


def test_tag_registry_supports_add_replace_remove_and_prompt_schema_sync():
    reg = default_tag_registry()
    assert reg.has('experience')
    assert len(reg) == 11

    # Add custom tag
    custom = IntentTagSpec(
        id='case_study',
        label='ケース面接',
        description='フェルミ推定やビジネスケースの口頭課題。',
        response_mode='cue_card',
        instruction='前提を置き、構造化して答える。',
        searchable=('knowledge',),
    )
    reg.register(custom)
    assert reg.has('case_study')
    assert 'case_study' in _build_llm_schema(reg)['schema']['properties']['parts']['items']['properties']['intent']['enum']
    assert '- case_study: フェルミ推定やビジネスケースの口頭課題。' in _build_llm_instructions(reg)

    # Replace tag description
    reg.replace(IntentTagSpec(id='case_study', label='ケース', description='更新後のケース面接ルール。'))
    assert '更新後のケース面接ルール。' in _build_llm_instructions(reg)

    # Round-trip JSON serialization
    restored = TagRegistry.from_dict(reg.to_dict())
    assert restored.tag_ids() == reg.tag_ids()
    assert restored.get('case_study').description == '更新後のケース面接ルール。'

    # Remove tag
    reg.unregister('case_study')
    assert not reg.has('case_study')
    assert 'case_study' not in _build_llm_schema(reg)['schema']['properties']['parts']['items']['properties']['intent']['enum']


def test_backchannel_filter_is_conservative():
    for text in ('はい。', 'なるほど。', 'はい、はい。', 'うんうん。', 'ありがとうございます。', 'はい、よろしくお願いいたします。'):
        assert is_backchannel(text), text
    for text in (
        'はい、若緒市の実家から通っています。',
        '来場者の滞留に気づいて配置を変えたんですね。',
        '何か質問はありますか？',
        'う。',
        'うん',
        'うん。',
        'あ。',
        'あー。',
        'ええと。',
        'えーと',
    ):
        assert not is_backchannel(text), text


def test_dialogue_state_merges_backchannel_split_question_and_preserves_raw_utterances():
    state = DialogueState()
    # Split interviewer question separated by user backchannel "はい。"
    state.record('t0015', _u(1, Speaker.INTERVIEWER, 'まず学園祭の受付班のお話から少しお聞きしていいですか？'))
    rec_bc = state.record('t0016', _u(2, Speaker.USER, 'はい。'))
    assert rec_bc.backchannel is True
    state.record('t0017', _u(3, Speaker.INTERVIEWER, '具体的にどういう状況で気づいて、他の3人にどう相談しましたか？'))

    # Pending interviewer buffer must retain both t0015 and t0017 across the backchannel.
    assert state.pending_interviewer_ids == ('t0015', 't0017')

    analysis = TurnAnalysis(
        action=TurnAction.SHIFT,
        topic_label='学園祭受付の待機列分離',
        resolved_question='学園祭の受付班で滞留に気づいた状況と他の3人への相談方法を教えてください。',
        parts=(AnalyzedPart('experience'),),
        utterance_ids=state.pending_interviewer_ids,
    )
    topic = state.apply_analysis(analysis)
    assert topic is not None
    assert topic.status == TopicStatus.ACTIVE
    assert topic.label == '学園祭受付の待機列分離'
    assert topic.utterance_ids == ('t0015', 't0017')
    assert state.pending_interviewer_ids == ()

    # Applicant answers while interviewer interjects a backchannel "なるほど。"
    state.record('t0018', _u(4, Speaker.USER, '大学2年の秋の学園祭当日に気づきました。'))
    rec_i_bc = state.record('t0019', _u(5, Speaker.INTERVIEWER, 'なるほど。'))
    assert rec_i_bc.backchannel is True
    assert state.pending_interviewer_ids == ()  # Interviewer backchannel does not pollute pending buffer
    state.record('t0020', _u(6, Speaker.USER, '同期3人に相談して1人を案内専任にしました。'))

    cutoff = state.cutoff_for_active_topic()
    assert cutoff is not None
    assert cutoff.question == analysis.resolved_question
    assert [u.text for u in cutoff.history] == [
        'まず学園祭の受付班のお話から少しお聞きしていいですか？',
        '具体的にどういう状況で気づいて、他の3人にどう相談しましたか？',
        '大学2年の秋の学園祭当日に気づきました。',
        '同期3人に相談して1人を案内専任にしました。',
    ]

    # Shift to a new topic closes the previous one
    state.record('t0027', _u(7, Speaker.INTERVIEWER, '次はスーパーのアルバイトについて教えてください。'))
    next_topic = state.apply_analysis(TurnAnalysis(
        action=TurnAction.SHIFT,
        topic_label='スーパーPOP提案',
        resolved_question='スーパーのアルバイトでの案内POP提案について教えてください。',
        parts=(AnalyzedPart('experience'),),
    ))
    assert next_topic is not None
    assert state.topics[0].status == TopicStatus.CLOSED
    assert state.topics[1].status == TopicStatus.ACTIVE
    assert state.active_topic == next_topic
    # Layer 1 raw utterances remain completely immutable and intact
    assert len(state.utterances) == 7


def test_normalize_analysis_drops_non_actionable_and_promotes_first_continue_to_shift():
    res = _normalize_analysis(
        {
            'action': 'continue',
            'topic_label': '自己紹介',
            'resolved_question': '',
            'parts': [{'intent': 'greeting', 'question': ''}, {'intent': 'self_intro', 'question': ''}],
        },
        pending_ids=('t0003',),
        pending_text='自己紹介をお願いします。',
        has_active_topic=False,
        tags=DEFAULT_TAG_REGISTRY,
    )
    assert res.action == TurnAction.SHIFT
    assert res.intents == ('self_intro',)
    assert res.resolved_question == '自己紹介をお願いします。'

    # no_action stays SHIFT/CONTINUE with empty resolved_question so it consumes pending turns without triggering LLM
    no_action_res = _normalize_analysis(
        {'action': 'continue', 'topic_label': '挨拶・接続確認', 'resolved_question': 'x', 'parts': [{'intent': 'no_action', 'question': ''}]},
        pending_ids=('t0001',),
        pending_text='音声届いてますか？',
        has_active_topic=False,
        tags=DEFAULT_TAG_REGISTRY,
    )
    assert no_action_res.action == TurnAction.SHIFT
    assert no_action_res.intents == ('no_action',)
    assert no_action_res.is_no_action is True
    assert no_action_res.resolved_question == ''
    assert no_action_res.utterance_ids == ('t0001',)

    # CONTINUE + no_action attaches turn to active topic without overwriting its substantive question/intents
    state = DialogueState()
    state.record('t0003', _u(3, Speaker.INTERVIEWER, '自己紹介をお願いします。'))
    state.apply_analysis(res)
    state.record('t0004', _u(4, Speaker.USER, '高橋と申します。'))
    state.record('t0005', _u(5, Speaker.INTERVIEWER, 'ありがとうございます、分かりやすかったです。'))
    reaction = _normalize_analysis(
        {'action': 'continue', 'topic_label': '', 'resolved_question': '', 'parts': [{'intent': 'no_action', 'question': ''}]},
        pending_ids=('t0005',),
        pending_text='ありがとうございます、分かりやすかったです。',
        has_active_topic=True,
        tags=DEFAULT_TAG_REGISTRY,
    )
    updated = state.apply_analysis(reaction)
    assert updated is not None
    assert updated.utterance_ids == ('t0003', 't0004', 't0005')
    assert updated.intents == ('self_intro',)
    assert updated.resolved_question == '自己紹介をお願いします。'
    assert state.pending_interviewer_ids == ()


def test_heuristic_offline_analyzer_smoke():
    analyzer = build_analyzer('heuristic_offline')
    assert isinstance(analyzer, HeuristicDialogueAnalyzer)
    state = DialogueState()
    state.record('t0001', _u(1, Speaker.INTERVIEWER, '音声と映像、問題なく届いていますか？'))
    first = asyncio.run(analyzer.analyze(state, InterviewSettings()))
    assert first.action == TurnAction.SHIFT
    assert first.intents == ('no_action',)
    assert first.is_no_action is True
    assert first.resolved_question == ''
    state.apply_analysis(first)

    state.record('t0002', _u(2, Speaker.USER, 'はい、音声も映像も問題なく届いております。'))
    state.record('t0003', _u(3, Speaker.INTERVIEWER, 'よかったです。最初に自己紹介をお願いできますでしょうか。'))
    second = asyncio.run(analyzer.analyze(state, InterviewSettings()))
    assert second.action == TurnAction.SHIFT
    assert second.intents == ('self_intro',)


def test_plan_from_analysis_and_analyze_and_generate_two_hop():
    from cheetsheet.core import AnswerDelta, Interview
    from cheetsheet.generation import analyze_and_generate
    from cheetsheet.intent import IntentPlanner
    from cheetsheet.search import DocumentIndex
    from cheetsheet.transcript_topics import topic_map_from_dialogue_state

    classify_calls = []

    async def forbidden_classify(*_args, **_kwargs):
        classify_calls.append(True)
        raise AssertionError('2-hop dialogue pipeline must not invoke standalone classifier on SHIFT/CONTINUE')

    seen_requests = []

    class DummyModel:
        def __init__(self, prompt):
            self.prompt = prompt

        async def stream(self, request):
            seen_requests.append(request)
            yield AnswerDelta('一言: 列を案内専任で分離した。')

    planner = IntentPlanner(forbidden_classify, DummyModel)
    analyzer = build_analyzer('heuristic_offline')
    state = DialogueState()
    state.record('t0001', _u(1, Speaker.INTERVIEWER, '学園祭の受付班のお話なんですけど、'))

    # 1) WAIT turn with force=False skips generation completely.
    proposals = []
    analysis, timing, err = asyncio.run(analyze_and_generate(
        Interview(), state, None, InterviewSettings(), DocumentIndex(),
        analyzer, planner, 0, 0, proposals.append, force=False,
    ))
    assert analysis is not None and analysis.action == TurnAction.WAIT
    assert timing is None and err == '' and proposals == []
    tmap_wait = topic_map_from_dialogue_state(state)
    end1 = state.utterances[0].utterance.end_ns
    assert tmap_wait[end1].waiting is True

    # 2) Subsequent question triggers SHIFT -> 2-hop plan_from_analysis -> streaming answer without calling classifier.
    state.record('t0002', _u(2, Speaker.USER, 'はい。'))
    state.record('t0003', _u(3, Speaker.INTERVIEWER, '具体的にどんな工夫をしましたか？'))
    analysis2, timing2, err2 = asyncio.run(analyze_and_generate(
        Interview(), state, None, InterviewSettings(), DocumentIndex(),
        analyzer, planner, 0, 0, proposals.append, force=False,
    ))
    assert analysis2 is not None and analysis2.action == TurnAction.SHIFT
    assert err2 == '' and timing2 is not None
    assert classify_calls == []
    assert len(seen_requests) == 1
    assert '受付班' in seen_requests[0].cutoff.question and '工夫' in seen_requests[0].cutoff.question
    assert proposals and '列を案内専任で分離した' in proposals[-1].text

    state.apply_analysis(analysis2)
    tmap_active = topic_map_from_dialogue_state(state)
    end3 = state.utterances[2].utterance.end_ns
    assert tmap_active[end1].waiting is False and tmap_active[end3].waiting is False
    assert tmap_active[end1].topic_id == tmap_active[end3].topic_id


def test_document_index_catalog_and_dialogue_eval_engine():
    from pathlib import Path
    from cheetsheet.dialogue_eval import evaluate_dialogue_session
    from cheetsheet.workspace import Workspace

    ws = Workspace(Path('examples/workspaces/niihama-beverage'))
    index = ws.load_index()
    catalog = index.catalog()
    assert catalog and any('無糖飲料' in item for item in catalog)

    report = asyncio.run(evaluate_dialogue_session(
        ws.root,
        ws.root / 'dialogue_checkpoints.json',
        analyzer_id='heuristic_offline',
    ))
    assert report.session_id == '2027-04-15_05-30-00-main1-live'
    assert report.summary.total_turns_evaluated == 45
    assert report.topics
    assert report.mismatch_turn_indices()


def test_default_attach_and_shift_only_split_with_consecutive_shift_guard():
    # Backchannel variants caught by 0ms filter
    for text in ('あーなるほど。', 'ああなるほど。', 'はいはい。', 'はいなるほど。'):
        assert is_backchannel(text) is True

    state = DialogueState()
    state.record('t1', _u(1, Speaker.INTERVIEWER, '自己紹介をお願いします。'))
    t_intro = state.apply_analysis(TurnAnalysis(
        action=TurnAction.SHIFT,
        topic_label='自己紹介',
        resolved_question='自己紹介をお願いします。',
        parts=(AnalyzedPart('self_intro'),),
    ))
    assert t_intro is not None

    # Every subsequent utterance (backchannel AND interviewer speech) default-attaches to active_topic immediately
    state.record('t2', _u(2, Speaker.USER, '水野遥と申します。経営学部4年です。'))
    state.record('t3', _u(3, Speaker.INTERVIEWER, 'あーなるほど。'))
    state.record('t4', _u(4, Speaker.INTERVIEWER, 'では次に学園祭の受付班について聞かせてください。'))
    assert 't3' in state.active_topic.utterance_ids
    assert 't4' in state.active_topic.utterance_ids

    # WAIT does not move t4 out of active_topic
    state.apply_analysis(TurnAnalysis(action=TurnAction.WAIT))
    assert 't4' in state.active_topic.utterance_ids

    # Genuine SHIFT detaches t4 from the previous topic into the newly created topic (leaving t3 backchannel behind)
    t_fest = state.apply_analysis(TurnAnalysis(
        action=TurnAction.SHIFT,
        topic_label='学園祭エピソード',
        resolved_question='学園祭の受付班について教えてください。',
        parts=(AnalyzedPart('no_action'),),
    ))
    assert t_fest is not None
    assert len(state.topics) == 2
    assert 't3' in state.topics[0].utterance_ids
    assert 't4' not in state.topics[0].utterance_ids
    assert state.topics[1].utterance_ids == ('t4',)

    # Consecutive SHIFT before any substantive applicant answer (only backchannel "はい。") is absorbed as CONTINUE
    state.record('t5', _u(5, Speaker.USER, 'はい。'))
    state.record('t6', _u(6, Speaker.INTERVIEWER, '具体的にどういう状況で滞留に気づきましたか？'))
    absorbed = state.apply_analysis(TurnAnalysis(
        action=TurnAction.SHIFT,
        topic_label='学園祭エピソード',
        resolved_question='具体的にどういう状況で滞留に気づきましたか？',
        parts=(AnalyzedPart('experience'),),
    ))
    assert absorbed is not None
    assert len(state.topics) == 2
    assert absorbed.topic_id == t_fest.topic_id
    assert absorbed.intents == ('experience',)
    assert 't5' in absorbed.utterance_ids and 't6' in absorbed.utterance_ids


def test_shift_moves_subsequent_utterances_arriving_during_async_analysis():
    state = DialogueState()
    state.record('t1', _u(1, Speaker.INTERVIEWER, '自己紹介をお願いします。'))
    state.apply_analysis(TurnAnalysis(
        action=TurnAction.SHIFT,
        topic_label='自己紹介',
        resolved_question='自己紹介をお願いします。',
        parts=(AnalyzedPart('self_intro'),),
    ))
    state.record('t2', _u(2, Speaker.USER, '水野遥と申します。'))

    # Interviewer starts a new topic question (t3); analyzer begins async analysis for ('t3',)
    state.record('t3', _u(3, Speaker.INTERVIEWER, '次に学園祭の受付班について教えてください。'))
    in_flight_ids = state.pending_interviewer_ids
    assert in_flight_ids == ('t3',)

    # While analyzer is still running, applicant starts replying (t4, t5) -> default-attached to topic 1
    state.record('t4', _u(4, Speaker.USER, 'はい。'))
    state.record('t5', _u(5, Speaker.USER, '大学2年生の秋の学園祭当日に受付を担当しました。'))
    assert 't4' in state.topics[0].utterance_ids and 't5' in state.topics[0].utterance_ids

    # Async analyzer finishes with SHIFT for t3 -> t3 AND subsequent t4, t5 must all move into topic 2
    t2 = state.apply_analysis(TurnAnalysis(
        action=TurnAction.SHIFT,
        topic_label='学園祭エピソード',
        resolved_question='学園祭の受付班について教えてください。',
        parts=(AnalyzedPart('experience'),),
        utterance_ids=in_flight_ids,
    ))
    assert t2 is not None
    assert state.topics[0].utterance_ids == ('t1', 't2')
    assert state.topics[1].utterance_ids == ('t3', 't4', 't5')
    assert state.topics[1].spoken_points  # applicant spoken points migrated to new topic


def test_shift_start_unit_id_keeps_leading_reaction_in_previous_topic():
    state = DialogueState()
    state.record('t1', _u(1, Speaker.INTERVIEWER, '学園祭の受付班について教えてください。'))
    state.apply_analysis(TurnAnalysis(
        action=TurnAction.SHIFT,
        topic_label='学園祭エピソード',
        resolved_question='学園祭の受付班について教えてください。',
        parts=(AnalyzedPart('experience'),),
    ))
    state.record('t2', _u(2, Speaker.USER, '自分の時計で目安を計って、列を分離しました。'))

    # Interviewer gives a reaction to the previous answer (t3) and immediately transitions to a new topic (t4).
    state.record('t3', _u(3, Speaker.INTERVIEWER, 'なるほどですね。すごくわかりやすくて誠実なお話でありがたいです。'))
    state.record('t4', _u(4, Speaker.INTERVIEWER, 'じゃあ次に駅前スーパーの品出しアルバイトについて詳しく教えてください。'))
    assert state.pending_interviewer_ids == ('t3', 't4')

    analysis = _normalize_analysis(
        {
            'action': 'shift',
            'topic_label': 'アルバイトエピソード',
            'resolved_question': '駅前スーパーの品出しアルバイトについて詳しく教えてください。',
            'shift_start_unit_id': 't4',
            'parts': [{'intent': 'experience', 'question': ''}],
        },
        pending_ids=state.pending_interviewer_ids,
        pending_text='...',
        has_active_topic=True,
        tags=DEFAULT_TAG_REGISTRY,
        active_topic_intents=('experience',),
    )
    assert analysis.shift_start_unit_id == 't4'

    next_topic = state.apply_analysis(analysis)
    assert next_topic is not None
    assert len(state.topics) == 2
    assert state.topics[0].utterance_ids == ('t1', 't2', 't3')
    assert state.topics[1].utterance_ids == ('t4',)
    assert state.pending_interviewer_ids == ()


def test_normalize_analysis_promotes_continue_to_shift_on_distinct_phase_change():
    res = _normalize_analysis(
        {
            'action': 'continue',
            'topic_label': '通学・運転免許',
            'resolved_question': '普段から車は運転されますか？',
            'shift_start_unit_id': '',
            'parts': [{'intent': 'logistics', 'question': ''}],
        },
        pending_ids=('t0014',),
        pending_text='普段から車は運転されますか？',
        has_active_topic=True,
        tags=DEFAULT_TAG_REGISTRY,
        active_topic_intents=('self_intro',),
    )
    assert res.action == TurnAction.SHIFT
    assert res.intents == ('logistics',)

    # Same phase (logistics -> logistics) remains CONTINUE
    same_phase = _normalize_analysis(
        {
            'action': 'continue',
            'topic_label': '通学・運転免許',
            'resolved_question': '普段から車は運転されますか？',
            'shift_start_unit_id': '',
            'parts': [{'intent': 'logistics', 'question': ''}],
        },
        pending_ids=('t0014',),
        pending_text='普段から車は運転されますか？',
        has_active_topic=True,
        tags=DEFAULT_TAG_REGISTRY,
        active_topic_intents=('logistics',),
    )
    assert same_phase.action == TurnAction.CONTINUE


def test_restore_pending_ids_recovers_interviewer_turn_cleared_by_fast_applicant_reply():
    state = DialogueState()
    state.record('t1', _u(1, Speaker.INTERVIEWER, '音声と映像、問題なく届いていますか？'))
    snapshot = state.pending_interviewer_ids
    assert snapshot == ('t1',)

    # Applicant replies immediately before flush completes -> clears pending buffer
    state.record('t2', _u(2, Speaker.USER, 'はい、音声も映像も問題なく届いております。'))
    assert state.pending_interviewer_ids == ()

    # Clone + restore recovers the unconsumed interviewer turn for analysis
    working = state.clone()
    restored = working.restore_pending_ids(snapshot)
    assert restored == ('t1',)
    assert working.pending_interviewer_ids == ('t1',)

    # Applying SHIFT on the first topic also captures already-arrived t2 in topic 1
    analysis = TurnAnalysis(
        action=TurnAction.SHIFT,
        topic_label='挨拶・接続確認',
        resolved_question='',
        parts=(AnalyzedPart('opening'),),
        utterance_ids=restored,
    )
    topic = state.apply_analysis(analysis)
    assert topic is not None
    assert topic.utterance_ids == ('t1', 't2')
    # Once consumed, restore_pending_ids must not resurrect t1
    assert state.resolve_unconsumed_interviewer_ids(snapshot) == ()


def test_apply_refinement_prevents_duplicate_unit_ids_on_repeated_split():
    from cheetsheet.dialogue import RefinementResult, SpeechUnit

    state = DialogueState()
    state.record('t0010', _u(1, Speaker.INTERVIEWER, 'ありがとうございます。今日は30分ほどお聞きします。'))
    split_result = RefinementResult(
        replace_unit_ids=('t0010',),
        new_units=(
            SpeechUnit('t0010', Speaker.INTERVIEWER, 1, 2, 'ありがとうございます。', ('t0010',), False, True),
            SpeechUnit('t0010#2', Speaker.INTERVIEWER, 2, 3, '今日は30分ほどお聞きします。', ('t0010',), False, True),
        ),
        refiner_id='llm_refiner_v1',
        changed=True,
    )
    # Apply the same split twice (simulating concurrent bg + inline refiner race)
    state.apply_refinement(split_result)
    state.apply_refinement(split_result)
    unit_ids = [u.unit_id for u in state.units]
    assert unit_ids == ['t0010', 't0010#2']
    assert len(unit_ids) == len(set(unit_ids))


def test_apply_refinement_does_not_requeue_unchanged_consumed_unit():
    from cheetsheet.dialogue import RefinementResult, SpeechUnit

    state = DialogueState()
    state.record('t0021', _u(1, Speaker.INTERVIEWER, '学園祭の受付班について教えてください。'))
    state.apply_analysis(TurnAnalysis(
        action=TurnAction.SHIFT,
        topic_label='学園祭エピソード',
        resolved_question='学園祭の受付班について教えてください。',
        parts=(AnalyzedPart('experience'),),
        utterance_ids=('t0021',),
    ))
    assert state.pending_interviewer_ids == ()

    # Same text re-refinement must not re-queue t0021
    state.apply_refinement(RefinementResult(
        replace_unit_ids=('t0021',),
        new_units=(
            SpeechUnit('t0021', Speaker.INTERVIEWER, 1, 2, '学園祭の受付班について教えてください。', ('t0021',), False, True),
        ),
        refiner_id='llm_refiner_v1',
        changed=True,
    ))
    assert state.pending_interviewer_ids == ()
    assert state.resolve_unconsumed_interviewer_ids(('t0021',)) == ()


def test_normalize_analysis_empty_resolved_question_respects_shift_start_unit_id():
    res = _normalize_analysis(
        {
            'action': 'shift',
            'topic_label': 'アルバイトエピソード',
            'resolved_question': '',
            'shift_start_unit_id': 't0045',
            'parts': [{'intent': 'experience', 'question': ''}],
        },
        pending_ids=('t0044', 't0045'),
        pending_text='なるほどですね。\n駅前スーパーの品出しアルバイトについて教えてください。',
        pending_texts=('なるほどですね。', '駅前スーパーの品出しアルバイトについて教えてください。'),
        has_active_topic=True,
        tags=DEFAULT_TAG_REGISTRY,
    )
    assert res.action == TurnAction.SHIFT
    assert res.shift_start_unit_id == 't0045'
    assert res.resolved_question == '駅前スーパーの品出しアルバイトについて教えてください。'
