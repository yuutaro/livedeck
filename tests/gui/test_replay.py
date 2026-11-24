from pathlib import Path
import sys
import wave

from PySide6.QtCore import QEventLoop, QSettings, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from cheetsheet.audio import PulseCapture
from cheetsheet.core import Speaker
from cheetsheet.gui import MainWindow
from cheetsheet.session import Session
from cheetsheet.stt_client import LocalSTT


def run_until(predicate):
    if predicate():
        return
    loop = QEventLoop()
    poll = QTimer(interval=10)
    timeout = QTimer(singleShot=True)
    poll.timeout.connect(lambda: loop.quit() if predicate() else None)
    timeout.timeout.connect(loop.quit)
    poll.start()
    timeout.start(3000)
    loop.exec()
    assert predicate()


def test_ingcrowd_replay_feeds_independent_tracks_and_flushes_eof(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    import cheetsheet.gui as gui
    monkeypatch.setattr(gui, '_INGCROWD', tmp_path)
    for i, pcm in enumerate((b'\x00\x10', b'\x00\x20'), 1):
        with wave.open(str(tmp_path / f'japanese-themed-dialogue01_individual_audio{i}.wav'), 'wb') as wav:
            wav.setparams((1, 2, 16000, 0, 'NONE', ''))
            wav.writeframes(pcm * 4000)
    root = Path(__file__).resolve().parents[2]
    code = ('from cheetsheet.stt_worker import run_worker; import sys; '
            'raise SystemExit(run_worker(lambda: lambda pcm: str(pcm[1]), sys.stdin, sys.stdout))')
    stt = LocalSTT(root, command=(sys.executable, '-c', code))
    capture = PulseCapture(stt.audio, stt.flush)
    session = Session(stt, capture)
    window = MainWindow(session, storage=QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat),
                        sources=lambda: [], playback_streams=lambda: [])
    view = window.interview
    window.show()
    try:
        run_until(view.test.isEnabled)
        QTest.mouseClick(view.test, Qt.MouseButton.LeftButton)
        assert session.test_running and view.end.text() == '停止' and not view.ask.isEnabled()
        assert all(process.processId() == 0 for process in capture._processes.values())
        run_until(view.test.isEnabled)
        assert session.status == 'IngCrowd テスト完了'
        assert {item.speaker: item.text for item in session.interview.history} == {
            Speaker.INTERVIEWER: '16', Speaker.USER: '32',
        }
        transcript = view.history.toPlainText()
        assert transcript.index('16') < transcript.index('32')
        assert '面接官' not in transcript and '自分' not in transcript
    finally:
        window.close()
        app.processEvents()
