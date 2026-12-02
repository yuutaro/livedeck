import asyncio

import pytest

from cheetsheet.core import Cutoff
from cheetsheet.preparation import prepare_workspace
from cheetsheet.workspace import Workspace, WorkspaceConfig, atomic_json


def row(path, *, kind='experience', end=2):
    return {'path': path, 'ignored_lines': [], 'spans': [{'first_line': 1, 'last_line': end,
            'kind': kind, 'title': '候補', 'summary': '検索用の語句'}]}


class Fake:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    async def propose(self, originals, config, *, pending, feedback):
        self.calls.append((set(originals), pending, dict(feedback)))
        return {'files': next(self.responses)}


@pytest.fixture
def ws(tmp_path):
    ws = Workspace.create(tmp_path / 'example', WorkspaceConfig(name='青葉', target_id='aoba'))
    (ws.documents / '実績.md').write_text('### 学園祭\n受付を改善した。\n', encoding='utf-8')
    (ws.documents / '基本.md').write_text('# 概要\n情報専攻。\n', encoding='utf-8')
    return ws


def test_only_invalid_document_is_retried_and_evidence_is_original(ws):
    bad = row('基本.md', kind='profile', end=33)
    backend = Fake([row('実績.md'), bad], [row('基本.md', kind='profile')])
    result = asyncio.run(prepare_workspace(ws, backend))
    assert len(backend.calls) == 2
    assert backend.calls[1][0] == {'基本.md', '実績.md'}
    assert backend.calls[1][1] == ('基本.md',) and 'line range' in backend.calls[1][2]['基本.md']
    assert result.records[1].text == '### 学園祭\n受付を改善した。'
    assert result.records[1].headings == ['学園祭']
    index = ws.load_index()
    cutoff = Cutoff(1, (), '学園祭の受付は？')
    assert [s.document_id for s in index.for_route(cutoff, (), ('experience',), 'aoba')] == [result.records[1].id]
    assert [s.kind for s in index.for_route(cutoff, ('profile',), (), 'aoba')] == ['profile']
    assert len(result.index('aoba').sources) == 2  # standalone evaluation has no originals dependency


def test_bad_reprepare_keeps_previous_and_stale_original_is_rejected(ws):
    asyncio.run(prepare_workspace(ws, Fake([row('基本.md'), row('実績.md')])))
    before = ws.record_path.read_bytes()
    bad = Fake(*[[row('基本.md'), row('実績.md', end=60)]] * 3)
    with pytest.raises(ValueError, match='preparation failed'):
        asyncio.run(prepare_workspace(ws, bad))
    assert ws.record_path.read_bytes() == before
    (ws.documents / '実績.md').write_text('変更した本文', encoding='utf-8')
    # Independent records remain usable after document edits; strict validation still detects drift.
    assert len(ws.load_index().sources) == 2
    assert ws.originals_in_sync(ws.records()) is False
    with pytest.raises(ValueError, match='Original document changed'):
        ws.validate(ws.records(), strict_originals=True)


def test_hand_edit_preserved_on_reprepare(ws):
    records = asyncio.run(prepare_workspace(ws, Fake([row('基本.md'), row('実績.md')])))
    changed = records.records[1].model_copy(update={'title': '手修正', 'locked': True})
    atomic_json(ws.record_path, records.model_copy(update={'records': [records.records[0], changed]}))
    backend = Fake([row('基本.md')])
    result = asyncio.run(prepare_workspace(ws, backend))
    assert backend.calls[0][1] == ('基本.md',)
    assert result.records[1].title == '手修正'
    (ws.documents / '実績.md').write_text('変更', encoding='utf-8')
    with pytest.raises(ValueError, match='Protected record'):
        asyncio.run(prepare_workspace(ws, Fake()))


def test_cannot_publish_if_original_changes_in_flight(ws):
    class ChangingBackend(Fake):
        async def propose(self, *args, **kwargs):
            proposed = await super().propose(*args, **kwargs)
            (ws.documents / '基本.md').write_text('更新後', encoding='utf-8')
            return proposed

    with pytest.raises(ValueError, match='during preparation'):
        asyncio.run(prepare_workspace(ws, ChangingBackend([row('基本.md'), row('実績.md')])))
    assert not ws.record_path.exists()
