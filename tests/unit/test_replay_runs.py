from datetime import datetime, timezone

import pytest

from cheetsheet.conversations import ConversationStore, SessionInfo, Turn
from cheetsheet.core import Cutoff, Proposal, Source
from cheetsheet.llm import LLMConfig
from cheetsheet.replay_runs import ReplayRunStore, RunResult
from cheetsheet.workspace import Records, Workspace, WorkspaceConfig


def test_runs_preserve_citations_and_distinguish_outcomes(tmp_path):
    config = WorkspaceConfig(name='練習')
    ws = Workspace.create(tmp_path / 'demo', config)
    turns = [Turn(id=f't{i:04}', speaker='i', text=f'質問{i}') for i in range(1, 4)]
    saved = ConversationStore(ws.root).create(SessionInfo(name='練習', started_at=datetime.now(timezone.utc)), turns)
    store = ReplayRunStore(ws, saved)
    llm = LLMConfig('http://localhost:8000/v1', 'model', api_key='never-save-this')
    run_id = store.create(config, llm, Records(documents={}, records=[]), [t.id for t in turns])
    cutoff = Cutoff(1, (), '質問')
    source = Source('S1', '実績.md', 1, 2, '当時の引用', 'r-1', headings=('学園祭',))
    rows = [RunResult.from_proposal('t0001', Proposal(cutoff, '提案', (source,), ('experience',)), None, ''),
            RunResult.from_proposal('t0002', Proposal(cutoff, intents=('no_action',)), None, ''),
            RunResult.from_proposal('t0003', None, None, '接続失敗')]
    for row in rows:
        store.save(run_id, row)
    info, results = store.load(run_id)
    assert [r.status for r in results.values()] == ['completed', 'no_action', 'failed']
    assert results['t0001'].sources() == (source,)
    assert results['t0002'].predicted_intents == ('no_action',)
    assert info.model == 'model' and 'never-save-this' not in (store.root / run_id / 'run.json').read_text()
    with pytest.raises(ValueError, match='保存済み'):
        store.save(run_id, rows[0])
    changed = type(saved)(saved.id, saved.info, (turns[0].model_copy(update={'text': '変更'}), *turns[1:]))
    snapshot = store.save_selection({'t0001': run_id, 't0002': run_id}, snapshot=True)
    store.save_selection({'t0003': run_id})
    assert store.list_replays() == (snapshot,)
    assert store.resolve(store.selection(snapshot).attempts) == {key: results[key] for key in ('t0001', 't0002')}
    assert store.selection().attempts == {'t0003': run_id}
    incomplete_run = store.create(config, llm, Records(documents={}, records=[]), ['t0001'])
    with pytest.raises(ValueError, match='参照する生成結果'):
        store.save_selection({'t0001': incomplete_run})
    assert store.selection().attempts == {'t0003': run_id}
    with pytest.raises(ValueError, match='会話が異なる'):
        ReplayRunStore(ws, changed).load(run_id)
    with pytest.raises(ValueError, match='会話が異なる'):
        ReplayRunStore(ws, changed).selection(snapshot)
