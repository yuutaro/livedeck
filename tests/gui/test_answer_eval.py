import asyncio
import json
from pathlib import Path
from shutil import copytree

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from cheetsheet.core import AnswerDelta, Cutoff, Proposal, Speaker, Utterance
from cheetsheet.conversations import ConversationStore
from cheetsheet.gui import EvaluationPage, InterviewPage, ReplayPage
from cheetsheet.intent import Intent, IntentPart, IntentPlanner
from cheetsheet.llm import LLMConfig
from cheetsheet.workspace import Workspace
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
    view.live_proposal(Proposal(Cutoff(1, turns[:1], '質問1'), '最初の案', intents=('experience',)))
    assert '経験・経歴' in [w.text() for w in view.intent_badges.dynamic]
    view.select_answer(1)
    view.live_question('質問2')
    view.live_proposal(Proposal(Cutoff(2, turns, '質問2'), '次の案'))
    assert view.answer.toPlainText() == '最初の案'
    view.select_answer(None)
    assert view.answer.toPlainText() == '次の案'
    view.live_question('')
    assert not view._answers and not view.answer.toPlainText()
    assert view.intent_badges.isHidden()
    view.close()
    view.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_replay_click_uses_prefix_and_compares_gold(tmp_path):
    app = QApplication.instance() or QApplication([])
    example = Path(__file__).resolve().parents[2] / 'examples/workspaces/aoba-demo'
    ws = Workspace(copytree(example, tmp_path / 'demo', ignore=lambda _, names: {'runs', 'replays'} & set(names)))
    saved = ConversationStore(ws.root).load('2026-01-15_01-00-00-intro')
    model = Model('テスト')
    classifier_input = []

    async def classify(text, history):
        classifier_input.append((text, history))
        return [IntentPart(Intent.VALUES, 0, len(text))]  # Deliberate mismatch.

    view = ReplayPage(lambda: LLMConfig('http://localhost:8000/v1', 'テストモデル'),
                      lambda _: IntentPlanner(classify, lambda prompt: model))
    view.load_conversation(ws, saved)
    view.resize(1000, 720)
    view.show()
    app.processEvents()
    click_timeline_record(view, 2)
    assert view._selected == 3 and '経験・経歴' in [w.text() for w in view.intent_badges.dynamic]
    table = view.history._timeline_table
    assert table.columns() == 5
    for col in range(table.columns()):
        assert len({view.history.cursorRect(table.cellAt(row, col).firstCursorPosition()).x()
                    for row in range(table.rows())}) == 1
    pos = view.history._generate_button_rect(2).center()
    first = view.history.cursorRect(table.cellAt(2, 1).firstCursorPosition())
    last = view.history.cursorRect(table.cellAt(2, 1).lastCursorPosition())
    assert pos.y() == (first.top() + last.bottom()) // 2
    assert view.history._generate_at(pos) == 3
    QTest.mouseClick(view.history.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    job = view.job
    loop = QEventLoop()
    job.finished.connect(loop.quit)
    QTimer.singleShot(3000, loop.quit)
    loop.exec()
    if view.job is not None:
        job.wait(1000)
        app.processEvents()
    assert view.job is None
    assert [t.text for t in classifier_input[0][1]] == [t.text for t in saved.turns[:3]]
    assert [t.text for t in model.requests[0].cutoff.history] == [t.text for t in saved.turns[:3]]
    assert {'価値観', '! 不一致'} <= {w.text() for w in view.intent_badges.dynamic}
    assert view.history._intent_marks[3] == ('values',)
    assert 'テストAの提案' in view.answer.toPlainText()
    single_run = view.run_id
    def wait_for_generation():
        for _ in range(3):
            if view.job is None:
                break
            loop = QEventLoop()
            view.job.finished.connect(loop.quit)
            QTimer.singleShot(3000, loop.quit)
            loop.exec()
        assert view.job is None

    QTest.mouseClick(view.generate_all, Qt.MouseButton.LeftButton)
    wait_for_generation()
    assert [len(history) for _, history in classifier_input] == [3, 1, 3, 5]
    assert '一括生成完了：3件（失敗 0件）' == view.status.text()
    batch_run = view.run_id
    assert single_run != batch_run
    batch_snapshot, = view.run_store.list_replays()
    original = view.run_store.selection(batch_snapshot).attempts
    assert set(original.values()) == {batch_run}
    view.generate_row(3)
    wait_for_generation()
    regenerated = view.run_id
    turn_id = saved.turns[2].id
    assert view._selection == original | {turn_id: regenerated}
    assert set(view.history._intent_marks) == {1, 3, 5}
    assert view.attempts.count() == 3
    assert len(classifier_input) == 5

    view.attempts.setCurrentIndex(view.attempts.findData(single_run))
    assert 'テストAの提案' in view.answer.toPlainText()
    assert set(view.history._intent_marks) == {1, 3, 5}
    view.save_replay.click()
    mixed_snapshot = view.replays.currentData()
    assert view.run_store.selection(mixed_snapshot).attempts == original | {turn_id: single_run}
    assert not view.attempts.isEnabled()

    view.generate_row(3)  # Start from the saved view, without editing it.
    wait_for_generation()
    assert view.replays.currentData() is None
    assert view._selection == original | {turn_id: view.run_id}
    working = dict(view._selection)
    view.load_conversation(ws, saved)
    view.select_answer(3)
    assert view._selection == working
    view.replays.setCurrentIndex(view.replays.findData(batch_snapshot))
    assert view._selection == original
    assert 'テストBへの言及' in view.answer.toPlainText()
    view.replays.setCurrentIndex(view.replays.findData(mixed_snapshot))
    assert view._selection == original | {turn_id: single_run}
    assert 'テストAの提案' in view.answer.toPlainText()
    assert len(classifier_input) == 6  # No API activity on restore.
    assert (ws.root / 'checkpoints.json').read_bytes() == (example / 'checkpoints.json').read_bytes()
    relative = Path('sessions') / saved.id / 'conversation.jsonl'
    assert (ws.root / relative).read_bytes() == (example / relative).read_bytes()
    view.close()
    view.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
