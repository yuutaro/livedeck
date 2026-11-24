import asyncio
import json

import pytest

from cheetsheet.core import AnswerDelta, Cutoff, Interview, InterviewSettings, Source, Speaker, Utterance
from cheetsheet.intent import Intent, IntentPart, IntentPlanner
from cheetsheet.search import DocumentIndex


class Model:
    def __init__(self, requests):
        self.requests = requests

    async def stream(self, request):
        self.requests.append(request)
        yield AnswerDelta('要点。', ('S1', 'S2', 'S3', 'S4', 'S5'))


def run(question, labels, index=None, settings=InterviewSettings()):
    requests, classifications = [], []
    previous = Utterance(Speaker.USER, 0, 1, '本人の非公開エピソード')
    cutoff = Cutoff(2, (previous,), question)

    async def classify(q, history):
        classifications.append((q, history))
        return [IntentPart(intent, q.index(text), q.index(text) + len(text)) for intent, text in labels]

    planner = IntentPlanner(classify, lambda _: Model(requests))

    async def collect():
        return [p async for p in Interview().propose(cutoff, settings, index or DocumentIndex(), planner)]

    return asyncio.run(collect()), requests, classifications


def test_greeting_no_action_and_invalid_classifier():
    for text, labels, expected in [
        ('本日はよろしくお願いします。', [], 'よろしくお願いいたします。'),
        ('画面を切り替えます', [(Intent.NO_ACTION, '画面を切り替えます')], ''),
        ('お聞きします', [(Intent.EXPERIENCE, '存在しない箇所')], '質問の意図を確認してから答える。'),
    ]:
        proposals, requests, classified = run(text, labels)
        assert proposals[-1].text == expected
        assert not requests
        assert bool(classified) == bool(labels)


def test_compound_knowledge_only_uses_its_own_question_and_sources():
    q = 'よろしく。DNSの仕組みと、あなたのDNSの実装について教えてください。'
    index = DocumentIndex([Source('S1', 'person.md', 1, 1, 'DNSの実装'),
                           Source('S2', 'tech.md', 1, 1, 'DNSの名前解決', 'tech', 'knowledge'),
                           Source('S3', 'other.md', 1, 1, 'DNSの実装', 'other', 'experience', 'other')])
    proposals, requests, _ = run(q, [(Intent.GREETING, 'よろしく。'), (Intent.KNOWLEDGE, 'DNSの仕組み'),
                                     (Intent.EXPERIENCE, 'あなたのDNSの実装について教えてください。')],
                                  index, InterviewSettings('個人の設定', '個人の方針', 'here'))
    knowledge, experience = requests
    assert knowledge.cutoff.question == 'DNSの仕組み'
    assert not knowledge.cutoff.history and knowledge.settings == InterviewSettings()
    assert [s.id for s in knowledge.evidence] == ['S2']
    assert experience.cutoff.history and [s.id for s in experience.evidence] == ['S1']
    assert proposals[-1].text == '要点。\n\n要点。'
    assert [s.id for s in proposals[-1].citations] == ['S2', 'S1']


def test_fixed_manifest_scope_and_legacy_files(tmp_path):
    path = tmp_path / '資料.md'
    path.write_text('# A社\n採用情報\n\n続き\n# B社\n別の企業の情報\n# 自分\n自己紹介\n', encoding='utf-8')
    rows = [{'heading': 'A社', 'id': 'company.a', 'kind': 'company', 'target_id': 'a'},
            {'heading': 'B社', 'id': 'company.b', 'kind': 'company', 'target_id': 'b'},
            {'heading': '自分', 'id': 'intro', 'kind': 'self_intro'}]
    manifest = tmp_path / '資料.md.sources.json'
    manifest.write_text(json.dumps(rows), encoding='utf-8')
    (tmp_path / '実績.md').write_text('# 製作\nDNSを実装しました。', encoding='utf-8')
    index = DocumentIndex.load([tmp_path])
    q = '何か質問はありますか？'
    for target, expected in [('a', ['company.a']), ('', []), ('b', ['company.b'])]:
        _, requests, _ = run(q, [(Intent.REVERSE, q)], index, InterviewSettings(target_id=target))
        assert [s.document_id for s in requests[0].evidence] == expected
    assert index.sources[0].kind == 'experience'
    assert '\n\n続き' in next(s for s in index.sources if s.document_id == 'company.a').text
    manifest.write_text(json.dumps(rows + [{**rows[0], 'id': 'duplicate'}]), encoding='utf-8')
    with pytest.raises(ValueError, match='重複'):
        DocumentIndex.load([tmp_path])
