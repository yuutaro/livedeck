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


def test_fixed_target_scope_across_companies():
    index = DocumentIndex([
        Source('S1', 'company_a.md', 1, 2, '# A社\n採用情報\n\n続き', 'company.a', 'company', 'a'),
        Source('S2', 'company_b.md', 1, 2, '# B社\n別の企業の情報', 'company.b', 'company', 'b'),
        Source('S3', 'intro.md', 1, 2, '# 自分\n自己紹介', 'intro', 'self_intro', ''),
    ])
    q = '何か質問はありますか？'
    for target, expected in [('a', ['company.a']), ('', []), ('b', ['company.b'])]:
        _, requests, _ = run(q, [(Intent.REVERSE, q)], index, InterviewSettings(target_id=target))
        assert [s.document_id for s in requests[0].evidence] == expected
