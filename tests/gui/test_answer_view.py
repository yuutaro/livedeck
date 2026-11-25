from PySide6.QtCore import QSettings

from cheetsheet.answer_view import AnswerViewHost
from cheetsheet.audio import PulseCapture
from cheetsheet.core import Cutoff, Proposal, Speaker, Utterance
from cheetsheet.gui import MainWindow
from cheetsheet.responders import DEFAULT_RESPONDER
from cheetsheet.session import Session
from cheetsheet.stt_client import LocalSTT


def test_answer_view_host_renders_cue_card_and_falls_back_for_unstructured_text(qt_app):
    host = AnswerViewHost()
    cutoff = Cutoff(1, (Utterance(Speaker.INTERVIEWER, 0, 1, '質問'),), '質問')

    host.set_proposal(Proposal(cutoff, 'よろしくお願いいたします。', format_id='cue_card'))
    assert host.stack.currentWidget() is host.plain_view
    assert host.toPlainText() == 'よろしくお願いいたします。'

    cue_text = '一言: 結論フレーズ\n順1: 事実A\n注意: 盛らない'
    host.set_proposal(Proposal(cutoff, cue_text, format_id='cue_card'))
    assert host.stack.currentWidget() is host.rich_view
    assert host.toPlainText() == cue_text
    assert '結論フレーズ' in host.rich_view.toPlainText()
    host.close()


def test_main_window_omits_non_cue_card_ui_and_uses_cue_card_default(tmp_path, qt_app):
    stt = LocalSTT(tmp_path)
    session = Session(stt, PulseCapture(stt.audio, stt.flush))
    storage = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    window = MainWindow(session, storage=storage, sources=lambda: [], playback_streams=lambda: [])
    window.show()
    qt_app.processEvents()
    try:
        assert DEFAULT_RESPONDER == 'cue_card'
        assert window.settings.selected_responder() == 'cue_card'
        assert not hasattr(window.settings, 'responder')
        assert not hasattr(window.replay, 'responder')
        assert not hasattr(window.replay, 'compare_responders_btn')
        assert not hasattr(window.eval_page, 'responder_combo')

        window.settings.developer_mode.setChecked(True)
        qt_app.processEvents()
        assert window.settings.selected_responder() == 'cue_card'
    finally:
        window.close()
        session.close()
