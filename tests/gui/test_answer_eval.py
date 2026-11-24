import asyncio
from pathlib import Path
from shutil import copytree

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, Qt, QTimer
from PySide6.QtTest import QTest

from cheetsheet.core import AnswerDelta, Cutoff, Proposal, Speaker, Utterance
from cheetsheet.conversations import ConversationStore
from cheetsheet.gui import InterviewPage, ReplayPage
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


def test_live_history_not_overwritten_by_incoming_stream(qt_app):
    view = InterviewPage()
    assert not view.intent_badges.isHidden()
    assert not view.intent_badges.legend_card.isHidden()
    assert [w.text() for w in view.intent_badges.dynamic] == ['未判定']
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
    assert not view.intent_badges.isHidden()
    assert [w.text() for w in view.intent_badges.dynamic] == ['未判定']
    view.close()
    view.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_replay_click_uses_prefix_and_compares_gold(tmp_path, qt_app):
    example = Path(__file__).resolve().parents[2] / 'examples/workspaces/aoba-demo'
    ws = Workspace(copytree(example, tmp_path / 'demo', ignore=lambda _, names: {'attempts.json', 'runs', 'replays'} & set(names)))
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
    qt_app.processEvents()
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
        qt_app.processEvents()
    assert view.job is None
    assert [t.text for t in classifier_input[0][1]] == [t.text for t in saved.turns[:3]]
    assert [t.text for t in model.requests[0].cutoff.history] == [t.text for t in saved.turns[:3]]
    assert {'価値観', '! 不一致'} <= {w.text() for w in view.intent_badges.dynamic}
    assert view.history._intent_marks[3] == ('values',)
    assert 'テストAの提案' in view.answer.toPlainText()
    turn_id = saved.turns[2].id
    first, = view.attempt_store.load()[turn_id]
    assert first.batch_id is None and first.conditions.temperature is None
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
    history = view.attempt_store.load()
    batch = {key: rows[-1] for key, rows in history.items()}
    batch_ids = {row.batch_id for row in batch.values()}
    assert len(batch_ids) == 1 and None not in batch_ids
    assert all(row.conditions.temperature == 0.3 for row in batch.values())

    view.temperature.setValue(0.8)
    view.generate_row(3)
    wait_for_generation()
    history = view.attempt_store.load()
    assert history[turn_id][:2] == [first, batch[turn_id]]
    assert history[turn_id][-1].batch_id is None
    assert history[turn_id][-1].conditions.temperature == 0.8
    assert all(history[key] == [row] for key, row in batch.items() if key != turn_id)
    assert set(view.history._intent_marks) == {1, 3, 5}
    assert view.attempts.count() == 3

    view.attempts.setCurrentIndex(view.attempts.findData(first.id))
    assert 'テストAの提案' in view.answer.toPlainText()
    assert set(view.history._intent_marks) == {1, 3, 5}
    session_dir = view.attempt_store.path.parent
    assert {p.name for p in session_dir.iterdir()} == {'session.json', 'conversation.jsonl', 'attempts.json'}
    view.load_conversation(ws, saved)
    view.select_answer(3)
    assert 'テストBへの言及' in view.answer.toPlainText()
    assert view.attempts.currentData() == history[turn_id][-1].id
    assert len(classifier_input) == 5  # No API activity on restore.
    QTest.mouseClick(view.run_eval, Qt.MouseButton.LeftButton)
    wait_for_generation()
    assert '評価完了：3件' in view.status.text()
    evaluation, = view.eval_store.load()
    assert evaluation.summary()['intent_accuracy'] == 0
    score = evaluation.turns[turn_id]
    assert score.recall == 1 and score.precision == 1 / 3
    assert score.ranked == ('r-33e09cc17f911fdea96b',)
    assert view.eval_picker.currentData() == evaluation
    view.select_answer(3)
    assert '学園祭受付' in view.eval_detail.toPlainText()
    assert 'Recall@3 100.0%' in view.eval_detail.toPlainText()
    view.generate_row(3)
    wait_for_generation()
    assert view.eval_picker.currentIndex() == 0
    view.load_conversation(ws, saved)
    view.eval_picker.setCurrentIndex(1)
    view.select_answer(3)
    assert view._chosen[3] == score.attempt_id
    assert view._chosen[3] != view.attempt_store.load()[turn_id][-1].id
    assert (ws.root / 'checkpoints.json').read_bytes() == (example / 'checkpoints.json').read_bytes()
    relative = Path('sessions') / saved.id / 'conversation.jsonl'
    assert (ws.root / relative).read_bytes() == (example / relative).read_bytes()
    view.close()
    view.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
