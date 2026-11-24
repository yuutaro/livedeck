from datetime import datetime, timezone
import json

import pytest

from cheetsheet.attempts import Attempt, AttemptStore, Conditions
from cheetsheet.conversations import ConversationStore, SessionInfo, Turn
from cheetsheet.core import Cutoff, Proposal, Source
from cheetsheet.llm import LLMConfig
from cheetsheet.workspace import Records, Workspace, WorkspaceConfig


def test_attempts_append_per_turn_without_changing_conversation(tmp_path):
    config = WorkspaceConfig(name='練習')
    ws = Workspace.create(tmp_path / 'demo', config)
    turns = [Turn(id='t0001', speaker='i', text='質問'), Turn(id='t0002', speaker='u', text='返答')]
    saved = ConversationStore(ws.root).create(SessionInfo(name='練習', started_at=datetime.now(timezone.utc)), turns)
    store = AttemptStore(ws, saved)
    assert store.load() == {} and not store.path.exists()
    conversation = store.path.with_name('conversation.jsonl')
    original = conversation.read_bytes()
    llm = LLMConfig('http://localhost:8000/v1', 'model', api_key='never-save-this', temperature=0.5)
    conditions = Conditions.capture(config, llm, Records(documents={}, records=[]))
    cutoff = Cutoff(1, (), '質問')
    source = Source('S1', '実績.md', 1, 2, '当時の引用', 'r-1', headings=('学園祭',))
    rows = [Attempt.from_proposal(conditions, None, Proposal(cutoff, '提案', (source,), ('experience',)), None, ''),
            Attempt.from_proposal(conditions, None, Proposal(cutoff, intents=('no_action',)), None, ''),
            Attempt.from_proposal(conditions, None, None, None, '接続失敗')]
    for row in rows:
        store.append('t0001', row)
    results = store.load()['t0001']
    assert [r.status for r in results] == ['completed', 'no_action', 'failed']
    assert results[0].sources() == (source,)
    assert results[1].predicted_intents == ('no_action',)
    assert all(r.conditions.temperature == 0.5 for r in results)
    raw = store.path.read_text()
    assert 'never-save-this' not in raw and 'localhost' not in raw
    assert json.loads(raw)['attempts']['t0001'][0]['answer'] == '提案'
    with pytest.raises(ValueError, match='発言 ID'):
        store.append('t0002', rows[0])
    with pytest.raises(ValueError, match='試行 ID'):
        store.append('t0001', rows[0])
    changed = type(saved)(saved.id, saved.info, (turns[0].model_copy(update={'text': '変更'}), turns[1]))
    with pytest.raises(ValueError, match='会話が異なる'):
        AttemptStore(ws, changed).load()
    assert conversation.read_bytes() == original and store.path.read_text() == raw
