import asyncio
from pathlib import Path
from shutil import copytree

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, Qt, QTimer
from PySide6.QtTest import QTest

from cheetsheet.core import AnswerDelta, Cutoff, Proposal, Speaker, Utterance
from cheetsheet.conversations import ConversationStore
from cheetsheet.gui import InterviewPage, ReplayPage
from cheetsheet.intent import IntentPart, IntentPlanner
from cheetsheet.llm import LLMConfig
from cheetsheet.workspace import Workspace
from cheetsheet.transcript_layout import Fragment


class Model:
    def __init__(self, label):
        self.label = label
        self.requests = []

    async def stream(self, request):
        self.requests.append(request)
        text = 'Aの提案' if len(self.requests) == 1 else 'Bへの言及'
        yield AnswerDelta(self.label + text + '。')
        yield AnswerDelta('次の要点。', ('S1', 'S99'))


def click_timeline_record(view, row):
    cursor = view.history._timeline_table.cellAt(row, 1).firstCursorPosition()
    QTest.mouseClick(view.history.viewport(), Qt.MouseButton.LeftButton,
                     pos=view.history.cursorRect(cursor).center())


def test_live_history_not_overwritten_by_incoming_stream(qt_app):
    view = InterviewPage()
    assert view.intent_badges.compact is True
    assert view.intent_badges.legend_card is None
    assert view.intent_badges.isHidden()
    assert view.intent_badges.parentWidget() is view.answer_card
    turns = tuple(Utterance(Speaker.INTERVIEWER, n - 1, n, f'質問{n}') for n in (1, 2))
    view.history.set_turns(tuple(Fragment(t.speaker, t.start_ns, t.end_ns, t.text) for t in turns))
    view.live_question('質問1')
    view.live_proposal(Proposal(Cutoff(1, turns[:1], '質問1'), '最初の案', intents=('experience',)))
    assert not view.intent_badges.isHidden()
    assert '経験・実績・研究' in [w.text() for w in view.intent_badges.dynamic]
    view.select_answer(1)
    view.live_question('質問2')
    view.live_proposal(Proposal(Cutoff(2, turns, '質問2'), '次の案'))
    assert view.answer.toPlainText() == '最初の案'
    view.select_answer(None)
    assert view.answer.toPlainText() == '次の案'
    view.live_question('')
    assert len(view._answers) == 2
    view.reset_live_session()
    assert not view._answers and not view.answer.toPlainText()
    assert view.intent_badges.isHidden()
    assert view.intent_badges.dynamic == []
    view.close()
    view.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_replay_click_uses_prefix_and_compares_gold(tmp_path, qt_app):
    example = Path(__file__).resolve().parents[2] / 'examples/workspaces/aoba-demo'
    ws = Workspace(copytree(example, tmp_path / 'demo', ignore=lambda _, names: {'attempts.json', 'evaluations.json', 'runs', 'replays'} & set(names)))
    saved = ConversationStore(ws.root).load('2026-01-15_01-00-00-intro')
    model = Model('テスト')
    classifier_input = []

    async def classify(text, history):
        classifier_input.append((text, history))
        return [IntentPart('values', 0, len(text))]  # Deliberate mismatch.

    view = ReplayPage(lambda: LLMConfig('http://localhost:8000/v1', 'テストモデル'),
                      lambda _: IntentPlanner(classify, lambda prompt: model))
    view.history.set_mode('timeline')
    view.load_conversation(ws, saved)
    view.resize(1000, 720)
    view.show()
    qt_app.processEvents()
    click_timeline_record(view, 2)
    assert view._selected == 3 and '経験・実績・研究' in [w.text() for w in view.intent_badges.dynamic]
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
        qt_app.processEvents()
    assert view.job is None
    assert [t.text for t in classifier_input[0][1]] == [t.text for t in saved.turns[:3]]
    assert [t.text for t in model.requests[0].cutoff.history] == [t.text for t in saved.turns[:3]]
    assert {'価値観・判断軸', '! 不一致'} <= {w.text() for w in view.intent_badges.dynamic}
    assert view.history._intent_marks[3] == ('values',)
    assert 'テストAの提案' in view.answer.toPlainText()
    assert not hasattr(view, 'attempts')
    assert not hasattr(view, 'attempt_store')

    view.temperature.setValue(0.3)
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
    assert set(view.history._intent_marks) == {1, 3, 5}

    view.temperature.setValue(0.8)
    view.generate_row(3)
    wait_for_generation()
    assert set(view.history._intent_marks) == {1, 3, 5}
    assert 'テストBへの言及' in view.answer.toPlainText()

    # Session directory stays clean (no attempts.json written)
    from cheetsheet.conversations import SESSION_FILES, SPEECH_UNITS_FILE
    session_dir = ws.root / 'sessions' / saved.id
    assert {p.name for p in session_dir.iterdir()} == set(SESSION_FILES)
    assert (ws.root / 'checkpoints.json').read_bytes() == (example / 'checkpoints.json').read_bytes()
    relative = Path('sessions') / saved.id / SPEECH_UNITS_FILE
    assert (ws.root / relative).read_bytes() == (example / relative).read_bytes()
    view.close()
    view.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
