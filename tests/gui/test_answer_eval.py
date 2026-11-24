import asyncio
import json
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from cheetsheet.core import AnswerDelta, Cutoff, Proposal, Speaker, Utterance
from cheetsheet.gui import EvaluationPage, InterviewPage
from cheetsheet.transcript_layout import Fragment
from eval.runners.eval_answers import FLAGS, evaluate


class Model:
    def __init__(self, label):
        self.label = label
        self.requests = []

    async def stream(self, request):
        self.requests.append(request)
        text = 'Aの提案' if len(self.requests) == 1 else 'Bへの言及'
        yield AnswerDelta(self.label + text + '。')
        yield AnswerDelta('次の要点。', ('S1', 'S99'))


def report():
    data = {'title': '架空の面接', 'situation': 'テスト',
            'documents': [{'title': '研究', 'text': '研究の事例。'}],
            'turns': [{'speaker': 'i', 'text': '研究について教えてください。', 'rubric': '基準1'},
                      {'speaker': 'u', 'text': '実際にはBを担当しました。'},
                      {'speaker': 'i', 'text': '研究では何を工夫しましたか？', 'rubric': '基準2', 'expected_sources': ['S1']},
                      {'speaker': 'u', 'text': 'あとから説明したこと。'}]}
    models = {key: Model(key) for key in ('baseline', 'guidance')}

    async def judge(payload):
        assert 'あとから説明したこと' not in str(payload)
        return dict.fromkeys(FLAGS, True) | {'reason': '基準を満たす'}

    result = asyncio.run(evaluate(data, models, judge))
    for model in models.values():
        first, second = model.requests
        assert len(first.cutoff.history) == 1
        assert [turn.text for turn in second.cutoff.history] == [t['text'] for t in data['turns'][:3]]
        assert second.cutoff.question == data['turns'][2]['text']
    return result


def test_text_replay_articles_and_latency():
    result = report()
    assert len(result['cases']) == 2
    output = result['cases'][-1]['outputs']['guidance']
    assert output['retrieved'] == ['S1'] and output['missing_sources'] == []
    assert [item['id'] for item in output['citations']] == ['S1']
    assert 0 <= output['first_unit_ms'] <= output['completion_ms'] + 0.05


def click_timeline_record(view, row):
    cursor = view.history._timeline_table.cellAt(row, 1).firstCursorPosition()
    QTest.mouseClick(view.history.viewport(), Qt.MouseButton.LeftButton,
                     pos=view.history.cursorRect(cursor).center())


def test_report_gui(tmp_path):
    app = QApplication.instance() or QApplication([])
    path = tmp_path / 'r.json'
    path.write_text(json.dumps(report()), encoding='utf-8')
    view = EvaluationPage()
    view.resize(1000, 720)
    view.load_report(path)
    view.show()
    app.processEvents()
    assert 'baselineAの提案' in view.answer.toPlainText()
    click_timeline_record(view, 2)
    assert 'baselineBへの言及' in view.answer.toPlainText()
    view.variant.setCurrentIndex(1)
    assert 'guidanceBへの言及' in view.answer.toPlainText()
    assert '基準を満たす' in view.timing.text()
    assert '全項目合格 2/2' in view.status.text()
    view.close()
    view.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_live_history_not_overwritten_by_incoming_stream():
    app = QApplication.instance() or QApplication([])
    view = InterviewPage()
    turns = tuple(Utterance(Speaker.INTERVIEWER, n - 1, n, f'質問{n}') for n in (1, 2))
    view.history.set_turns(tuple(Fragment(t.speaker, t.start_ns, t.end_ns, t.text) for t in turns))
    view.live_question('質問1')
    view.live_proposal(Proposal(Cutoff(1, turns[:1], '質問1'), '最初の案'))
    view.select_answer(1)
    view.live_question('質問2')
    view.live_proposal(Proposal(Cutoff(2, turns, '質問2'), '次の案'))
    assert view.answer.toPlainText() == '最初の案'
    view.select_answer(None)
    assert view.answer.toPlainText() == '次の案'
    view.live_question('')
    assert not view._answers and not view.answer.toPlainText()
    view.close()
    view.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
