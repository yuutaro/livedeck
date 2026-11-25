from pathlib import Path
from shutil import copytree

from PySide6.QtCore import QEventLoop, QSettings, Qt, QTimer
from PySide6.QtTest import QTest

from cheetsheet.answer_view import AnswerViewHost, ParallelCompareDeck
from cheetsheet.audio import PulseCapture
from cheetsheet.conversations import ConversationStore
from cheetsheet.core import AnswerDelta, Cutoff, Proposal, Speaker, Utterance
from cheetsheet.gui import MainWindow, ReplayPage
from cheetsheet.intent import Intent, IntentPart, IntentPlanner
from cheetsheet.llm import LLMConfig
from cheetsheet.responders import DEFAULT_RESPONDER
from cheetsheet.session import Session
from cheetsheet.stt_client import LocalSTT
from cheetsheet.workspace import Workspace

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_answer_view_host_switches_formats_and_preserves_plain_text(qt_app):
    host = AnswerViewHost()
    cutoff = Cutoff(1, (Utterance(Speaker.INTERVIEWER, 0, 1, '質問'),), '質問')

    host.set_proposal(Proposal(cutoff, '通常テキスト。', format_id='plain'))
    assert host.stack.currentWidget() is host.plain_view
    assert host.toPlainText() == '通常テキスト。'

    cue_text = '一言: 結論フレーズ\n順1: 事実A\n注意: 盛らない'
    host.set_proposal(Proposal(cutoff, cue_text, format_id='cue_card'))
    assert host.stack.currentWidget() is host.rich_view
    assert host.toPlainText() == cue_text
    assert '結論フレーズ' in host.rich_view.toPlainText()

    flow_text = '流れ: A -> B -> C\n鍵: 118件 / A5'
    host.set_proposal(Proposal(cutoff, flow_text, format_id='keyword_flow'))
    assert host.stack.currentWidget() is host.rich_view
    assert host.toPlainText() == flow_text
    assert '118件' in host.rich_view.toPlainText()
    host.close()


def test_replay_parallel_compare_streams_three_panes_and_toggles_back(tmp_path, qt_app):
    example = REPO_ROOT / 'examples/workspaces/aoba-demo'
    ws = Workspace(copytree(example, tmp_path / 'demo', ignore=lambda _, names: {'attempts.json', 'evaluations.json'} & set(names)))
    saved = ConversationStore(ws.root).load('2026-01-15_01-00-00-intro')
    classify_calls = []

    async def classify(text, _history):
        classify_calls.append(text)
        return [IntentPart(Intent.EXPERIENCE, 0, len(text))]

    class FakeModel:
        def __init__(self, prompt: str):
            self.prompt = prompt

        async def stream(self, _request):
            if 'カンペカード' in self.prompt:
                yield AnswerDelta('一言: 受付列を分離しました\n順1: 案内専任を配置\n注意: 目安と明記')
            elif 'キーワードフロー' in self.prompt:
                yield AnswerDelta('流れ: 列分離 -> 案内専任 -> 混雑緩和\n鍵: 4人班')
            else:
                yield AnswerDelta('受付の列を分けて混雑を緩和しました。')

    page = ReplayPage(
        lambda: LLMConfig('http://localhost:8000/v1', 'mock-model'),
        lambda _cfg: IntentPlanner(classify, lambda prompt: FakeModel(prompt)),
    )
    page.load_conversation(ws, saved)
    page.select_answer(3)
    page.show()
    qt_app.processEvents()

    QTest.mouseClick(page.compare_responders_btn, Qt.MouseButton.LeftButton)
    assert page.parallel_job is not None
    loop = QEventLoop()
    page.parallel_job.finished.connect(loop.quit)
    QTimer.singleShot(5000, loop.quit)
    loop.exec()
    if page.parallel_job is not None:
        page.parallel_job.wait(1000)
    qt_app.processEvents()

    assert page.parallel_job is None
    assert len(classify_calls) == 1
    assert page.answer_stack.currentWidget() is page.parallel_deck
    assert '受付の列を分けて' in page.parallel_deck.panes['plain'].host.toPlainText()
    assert '受付列を分離しました' in page.parallel_deck.panes['cue_card'].host.toPlainText()
    assert '列分離' in page.parallel_deck.panes['keyword_flow'].host.toPlainText()
    assert '3案並列比較完了' in page.status.text()

    QTest.mouseClick(page.single_view_btn, Qt.MouseButton.LeftButton)
    assert page.answer_stack.currentWidget() is page.answer_card
    page.close()


def test_main_window_developer_mode_responder_selector_visibility_and_sync(tmp_path, qt_app):
    stt = LocalSTT(tmp_path)
    session = Session(stt, PulseCapture(stt.audio, stt.flush))
    storage = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    window = MainWindow(session, storage=storage, sources=lambda: [], playback_streams=lambda: [])
    window.show()
    qt_app.processEvents()
    try:
        assert window.settings.responder.isHidden()
        assert window.settings.selected_responder() == DEFAULT_RESPONDER

        window.settings.developer_mode.setChecked(True)
        qt_app.processEvents()
        assert not window.settings.responder.isHidden()

        idx = window.settings.responder.findData('cue_card')
        assert idx >= 0
        window.settings.responder.setCurrentIndex(idx)
        assert window.settings.selected_responder() == 'cue_card'
        assert window.replay.responder.currentData() == 'cue_card'
        assert window.eval_page.responder_combo.currentData() == 'cue_card'

        window.replay.responder.setCurrentIndex(window.replay.responder.findData('keyword_flow'))
        assert window.settings.responder.currentData() == 'keyword_flow'
        assert window.eval_page.responder_combo.currentData() == 'keyword_flow'

        window.settings.developer_mode.setChecked(False)
        qt_app.processEvents()
        assert window.settings.responder.isHidden()
        assert window.settings.selected_responder() == DEFAULT_RESPONDER
    finally:
        window.close()
        session.close()
