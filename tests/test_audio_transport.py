import sys
from pathlib import Path

import pytest
from PySide6.QtCore import QEventLoop, QProcess, QTimer
from PySide6.QtWidgets import QApplication

from cheetsheet.audio import CaptureBarrier
from cheetsheet.stt_client import LocalSTT


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


def test_capture_fences_both_tracks_and_keeps_late_samples():
    events = []
    barrier = CaptureBarrier(lambda s, at, pcm: not events.append((s, at, len(pcm) // 2)),
                             lambda at, id_: not events.append(("flush", at, id_)))
    barrier.feed("i", b"\x11\x02" * 30, 100)
    barrier.feed("u", b"\x22\x03" * 30, 100)
    barrier.cut(120, 5)
    barrier.feed("i", b"\x11\x02" * 40, 140)
    barrier.advance(140)
    assert events == [("i", 70, 30), ("i", 100, 20), ("u", 70, 30)]
    barrier.feed("u", b"\x22\x03" * 25 + b"\x22", 125)
    barrier.advance(145)
    assert events[-2:] == [("u", 100, 20), ("flush", 120, 5)]
    barrier.feed("u", b"\x03", 150)
    barrier.advance(1800)
    assert events[-3:] == [("i", 120, 20), ("u", 120, 5), ("u", 125, 1)]


def test_capture_stalls_without_claiming_a_flush():
    barrier = CaptureBarrier(lambda *_: True, lambda *_: pytest.fail("must not flush"))
    barrier.feed("i", b"\0\0", 10)
    barrier.feed("u", b"\0\0", 10)
    barrier.cut(20, 1)
    with pytest.raises(RuntimeError, match="止まった"):
        barrier.advance(40_000)


def test_qprocess_streams_transcript_then_flushes_and_exits(qt_app):
    root = Path(__file__).resolve().parents[1]
    code = ("from cheetsheet.stt_worker import run_worker; import sys; "
            "raise SystemExit(run_worker(lambda: lambda _pcm: '質問末尾', sys.stdin, sys.stdout))")
    client = LocalSTT(root, command=(sys.executable, "-c", code))
    loop = QEventLoop()
    events = []

    def send():
        events.append("ready")
        events.append(client.audio("i", 0, b"\x00\x10" * 2000))
        events.append(client.flush(2000, 85))

    client.ready.connect(send)
    client.failed.connect(lambda message: (events.append(message), loop.quit()))
    client.transcript.connect(lambda event: events.append((event["type"], event["text"])))
    client.flushed.connect(lambda event: (events.append(event["request_id"]), loop.quit()))
    timer = QTimer(singleShot=True)
    timer.timeout.connect(loop.quit)
    timer.start(3000)
    try:
        client.start()
        loop.exec()
        assert events == ["ready", True, True, ("final", "質問末尾"), 85]
        assert client.process.processId() > 0
    finally:
        client.stop()
    assert client.process.state() == QProcess.ProcessState.NotRunning
    assert client.process.processId() == 0


def test_qprocess_reports_missing_runtime(qt_app, tmp_path):
    client = LocalSTT(tmp_path)
    loop = QEventLoop()
    errors = []
    client.failed.connect(lambda message: (errors.append(message), loop.quit()))
    timer = QTimer(singleShot=True)
    timer.timeout.connect(loop.quit)
    timer.start(3000)
    client.start()
    loop.exec()
    client.stop()
    assert len(errors) == 1 and "起動できません" in errors[0]
