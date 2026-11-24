"""Synthetic two-source desktop acceptance test (real PipeWire, CUDA, and LLM API)."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from PySide6.QtCore import QEventLoop, QProcess, QSettings, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from cheetsheet.audio import PulseCapture
from cheetsheet.core import Speaker
from cheetsheet.gui import MainWindow
from cheetsheet.session import Session
from cheetsheet.stt_client import LocalSTT

ROOT = Path(__file__).resolve().parents[1]


def pactl(*args):
    return subprocess.check_output(["pactl", *args], text=True, timeout=4).strip()


def module(stack, kind, *args):
    ident = pactl("load-module", kind, *args)
    stack.callback(pactl, "unload-module", ident)


def until(pred, window, seconds=10):
    if pred():
        return
    loop = QEventLoop()
    poll = QTimer(interval=10)
    poll.timeout.connect(lambda: loop.quit() if pred() else None)
    timeout = QTimer(singleShot=True)
    timeout.timeout.connect(loop.quit)
    poll.start()
    timeout.start(seconds * 1000)
    loop.exec()
    if not pred():
        raise RuntimeError(f"Timed out: {window.session.status}")


def play(wav, sink, window):
    player = QProcess()
    player.start("paplay", [f"--device={sink}", str(wav)])
    try:
        until(lambda: player.state() == QProcess.ProcessState.NotRunning, window)
        if player.exitCode() != 0 or player.error() == QProcess.ProcessError.FailedToStart:
            raise RuntimeError("Could not play fixture into the virtual sink")
    finally:
        if player.state() != QProcess.ProcessState.NotRunning:
            player.kill()
            player.waitForFinished(500)


def run(args, stack):
    interview_sink = f"cheetsheet_i_{os.getpid()}"
    answer_sink = f"cheetsheet_u_{os.getpid()}"
    microphone = answer_sink + "_mic"
    module(stack, "module-null-sink", "sink_name=" + interview_sink)
    module(stack, "module-null-sink", "sink_name=" + answer_sink)
    module(stack, "module-remap-source", "master=" + answer_sink + ".monitor", "source_name=" + microphone)
    directory = Path(stack.enter_context(TemporaryDirectory()))
    (directory / "A.md").write_text("# プロジェクトA\nRust（ラスト）の開発で、研究用 UI の設計が大変だった。\n")
    (directory / "B.md").write_text("# プロジェクトB\nPython（パイソン）の新メンバー教育で、短い演習と手順書を用意し、実演で理解を確認した。\n")
    app = QApplication([])
    stt = LocalSTT(ROOT)
    capture = PulseCapture(stt.audio, stt.flush)
    session = Session(stt, capture)
    storage = QSettings(str(directory / "settings.ini"), QSettings.Format.IniFormat)
    storage.setValue('interview/documents', [str(directory / 'A.md'), str(directory / 'B.md')])
    window = MainWindow(session, storage=storage)
    panel = window.interview
    settings = window.settings
    settings.monitor.setCurrentIndex(settings.monitor.findData(interview_sink + ".monitor"))
    settings.mic.setCurrentIndex(settings.mic.findData(microphone))
    settings.url.setText(args.base_url)
    settings.model.setText(args.model)
    settings.thinking.setChecked(args.disable_qwen_thinking)
    settings.auto.setChecked(args.auto)
    timing = []
    session.timing_changed.connect(lambda value: timing.append(value) if value else None)
    click_time, first_visible = None, None

    def view_updated():
        nonlocal first_visible
        if click_time and first_visible is None and re.search(r"[。！？!?]", panel.answer.toPlainText()):
            first_visible = perf_counter() - click_time

    panel.answer.textChanged.connect(view_updated)

    def ask(wav, expected_source):
        nonlocal click_time, first_visible
        number = len(timing)
        click_time, first_visible = None, None
        play(args.fixtures / wav, interview_sink, window)
        click_time = perf_counter()
        if not args.auto:
            QTest.mouseClick(panel.ask, Qt.MouseButton.LeftButton)
        until(lambda: len(timing) > number or (not args.auto and session.can_ask), window, 35)
        until(lambda: session.can_ask, window)
        if (len(timing) == number or first_visible is None
                or expected_source not in {Path(source.path).name for source in panel._citations}):
            raise RuntimeError(f"Question failed: {session.status}, text={panel.answer.toPlainText()!r}")
        wanted_tail = {"question-a.wav": "何が大変でしたか", "question-b.wav": "どんな工夫をしましたか",
                       "question-b2.wav": "どう確認しましたか"}[wav]
        if wanted_tail not in panel.question.text():
            raise RuntimeError(f"Question ending missing: {panel.question.text()}")
        print(f"{wav}: flush={timing[-1].flush_ms / 1000:.2f}s, first displayed sentence from {'playback exit' if args.auto else 'click'}={first_visible:.2f}s, "
              f"completion={timing[-1].completion_ms / 1000:.2f}s, cited={expected_source}")
        print("  Question:", panel.question.text(), "Answer:", panel.answer.toPlainText())

    window.show()
    try:
        until(lambda: session.can_start, window, 30)
        worker_pid = stt.process.processId()
        QTest.mouseClick(panel.start, Qt.MouseButton.LeftButton)
        until(lambda: session.can_ask, window)
        ask("question-a.wav", "A.md")
        play(args.fixtures / "answer-b.wav", answer_sink, window)
        until(lambda: any(turn.speaker is Speaker.USER for turn in session.interview.history), window)
        ask("question-b.wav", "B.md")
        ask("question-b2.wav", "B.md")
        history = session.interview.history
        if [turn.speaker for turn in history] != [Speaker.INTERVIEWER, Speaker.USER, Speaker.INTERVIEWER, Speaker.INTERVIEWER]:
            raise RuntimeError(f"Unexpected separation or segmentation: {history}")
        if not all(re.search(term, history[1].text, re.IGNORECASE) for term in ("プロジェクト[ＢBビー]", "教育")):
            raise RuntimeError(f"Candidate's B response was not recognized: {history[1].text}")
        print("  Actual candidate speech:", history[1].text)
        if not re.search(r"パイソン|Python", history[1].text, re.IGNORECASE):
            print("  STT accuracy warning: Python was not recognized as spoken.")
        if args.screenshot:
            if not window.grab().save(str(args.screenshot)):
                raise RuntimeError("Could not save screenshot")
        QTest.mouseClick(panel.end, Qt.MouseButton.LeftButton)
        if capture.running or panel.ask.isEnabled() or Path(f"/proc/{worker_pid}").exists():
            raise RuntimeError("End interview did not stop audio and release the previous worker")
        until(lambda: session.can_start, window, 30)
        worker_pid = stt.process.processId()
    finally:
        window.close()
        app.processEvents()
    if stt.process.processId() or Path(f"/proc/{worker_pid}").exists():
        raise RuntimeError("STT worker survived window close")
    print("PASS: two virtual PipeWire sources, CUDA, external API and worker shutdown")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("base_url")
    parser.add_argument("model")
    parser.add_argument("--disable-qwen-thinking", action="store_true")
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--auto", action="store_true", help="Wait for automatic answer instead of clicking")
    with ExitStack() as stack:
        run(parser.parse_args(), stack)
