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
    with pytest.raises(ValueError, match='重複'):
        c.read_turns(path)
    path.write_text('{"id":"t0001","speaker":"i","text":"質問","expected_intent":"experience"}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='1 行目'):
        c.read_turns(path)
    with pytest.raises(ValueError, match='セッション ID'):
        c.ConversationStore(tmp_path).load('../private')
