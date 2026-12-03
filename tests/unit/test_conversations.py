from datetime import datetime

import pytest

from cheetsheet import conversations as c


def test_timestamp_order_and_collision_does_not_overwrite(tmp_path, monkeypatch):
    suffixes = iter(['abc12', 'abc12', 'def34', 'abc12'])
    monkeypatch.setattr(c, '_suffix', lambda: next(suffixes))
    store = c.ConversationStore(tmp_path)
    assert store.list_ids() == ()
    turns = [c.Turn(id='t0001', speaker='i', text='自己紹介をお願いします。')]
    early = c.SessionInfo(name='練習1', started_at=datetime.fromisoformat('2026-01-15T10:00:00+09:00'))
    later = c.SessionInfo(name='練習3', started_at=datetime.fromisoformat('2026-01-15T02:00:00+00:00'))
    one = store.create(early, turns)
    two = store.create(early.model_copy(update={'name': '練習2'}), turns)
    three = store.create(later, turns)
    assert one.id == '2026-01-15_01-00-00-abc12'
    assert two.id == '2026-01-15_01-00-00-def34'
    assert store.list_ids() == (three.id, two.id, one.id)
    assert store.load(one.id) == one
    assert store.load(two.id) == two


def test_import_requires_valid_turn_ids_and_plain_conversation(tmp_path):
    path = tmp_path / 'conversation.jsonl'
    path.write_text('{"id":"t0001","speaker":"i","text":"質問"}\n'
                    '{"id":"t0001","speaker":"u","text":"回答"}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='strictly ascending'):
        c.read_turns(path)
    path.write_text('{"id":"t0001","speaker":"i","text":"質問","expected_intent":"experience"}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='line 1'):
        c.read_turns(path)
    with pytest.raises(ValueError, match='Invalid session ID'):
        c.ConversationStore(tmp_path).load('../private')


def test_derived_live_and_stt_session_ids_load_cleanly(tmp_path):
    store = c.ConversationStore(tmp_path)
    base_id = '2027-04-15_05-30-00-main1'
    for sid, variant in [(f'{base_id}-live', 'live'), (f'{base_id}-live-stt', 'live_stt')]:
        sdir = tmp_path / 'sessions' / sid
        sdir.mkdir(parents=True)
        (sdir / 'session.json').write_text(
            f'{{"version":1,"name":"{variant}","kind":"example","started_at":"2027-04-15T05:30:00Z",'
            f'"variant":"{variant}","base_session_id":"{base_id}"}}\n',
            encoding='utf-8',
        )
        (sdir / 'speech_units.jsonl').write_text(
            '{"unit_id":"t0001","speaker":"i","text":"聞こえますか？"}\n',
            encoding='utf-8',
        )
        loaded = store.load(sid)
        assert loaded.id == sid
        assert loaded.info.variant == variant
        assert loaded.info.base_session_id == base_id
    assert set(store.list_ids()) == {f'{base_id}-live', f'{base_id}-live-stt'}


def test_save_dialogue_five_entity_jsonl_roundtrip_and_delete(tmp_path):
    from cheetsheet.core import Cutoff, Proposal, Speaker, Utterance
    from cheetsheet.dialogue import AnalyzedPart, DialogueState, TurnAction, TurnAnalysis

    store = c.ConversationStore(tmp_path)
    state = DialogueState()
    state.record('t0001', Utterance(Speaker.INTERVIEWER, 1_000_000, 4_000_000, '自己紹介をお願いします。'))
    state.apply_analysis(TurnAnalysis(
        action=TurnAction.SHIFT,
        topic_label='自己紹介',
        resolved_question='自己紹介をお願いします。',
        parts=(AnalyzedPart('self_intro'),),
    ))
    state.record('t0002', Utterance(Speaker.USER, 5_000_000, 20_000_000, '水野遥と申します。'))

    prop = Proposal(
        cutoff=Cutoff(4_000_000, (), '自己紹介をお願いします。'),
        text='水野遥と申します。よろしくお願いいたします。',
        intents=('self_intro',),
        format_id='fixed_script',
    )
    info = c.SessionInfo(
        name='一次面接',
        kind='interview',
        started_at=datetime.fromisoformat('2026-12-02T19:00:00+09:00'),
        variant='live_stt',
    )
    saved = store.save_dialogue(info, state, {4_000_000: ('自己紹介をお願いします。', prop, None)})
    sdir = tmp_path / 'sessions' / saved.id
    assert {p.name for p in sdir.iterdir()} == set(c.SESSION_FILES)

    loaded = store.load(saved.id)
    assert loaded.info.kind == 'interview'
    assert len(loaded.raw_chunks) == 2
    assert len(loaded.speech_units) == 2
    assert len(loaded.topics) == 1 and loaded.topics[0].label == '自己紹介'
    assert len(loaded.answers) == 1 and loaded.answers[0].format_id == 'fixed_script'

    restored_state = loaded.to_dialogue_state()
    assert len(restored_state.units) == 2
    assert restored_state.topics[0].intents == ('self_intro',)
    ans_map = loaded.answers_map()
    assert 4_000_000 in ans_map
    assert ans_map[4_000_000][1].text == '水野遥と申します。よろしくお願いいたします。'

    store.delete(saved.id)
    assert store.list_ids() == ()


def test_display_fragments_styles_backchannel_as_finalized():
    session = c.SavedConversation(
        id='2027-04-15_05-30-00-bc1',
        info=c.SessionInfo(name='bc', started_at=datetime.fromisoformat('2027-04-15T05:30:00Z')),
        turns=(),
        speech_units=(
            c.SavedSpeechUnit(
                unit_id='u0001', speaker='u', text='水野遥と申します。',
                start_ns=1_000, end_ns=2_000, backchannel=False, refined=True,
            ),
            c.SavedSpeechUnit(
                unit_id='u0002', speaker='u', text='よろしくお願いいたします。',
                start_ns=2_000, end_ns=3_000, backchannel=True, refined=False,
            ),
            c.SavedSpeechUnit(
                unit_id='u0003', speaker='u', text='普通自動車免許も取得済みです。',
                start_ns=3_000, end_ns=4_000, backchannel=False, refined=False,
            ),
        ),
    )
    frags = session.display_fragments()
    assert [f.stage for f in frags] == ['refined', 'refined', 'stt_final']
