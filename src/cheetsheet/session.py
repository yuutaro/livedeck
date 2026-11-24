"""Qt session orchestration; STT and LLM adapters can be replaced in tests."""

import asyncio
import re
from contextlib import aclosing
from dataclasses import dataclass
from time import monotonic_ns
from typing import NamedTuple

from PySide6.QtCore import QObject, QThread, Signal, Slot

from .audio import REPLAY_EOF_ID
from .core import AnswerModel, AnswerPlanner, Cutoff, Interview, InterviewSettings, Search, Speaker, Utterance
from .llm import LLMError
from .stt_engine import FRAME_NS

_SENTENCE = re.compile(r"[。！？!?]|[^\s]\n")


class Timing(NamedTuple):
    flush_ms: int
    first_sentence_ms: int | None
    completion_ms: int


@dataclass(frozen=True, slots=True)
class _Request:
    id: int
    frame: int
    started_ns: int


class AnswerGeneration(QThread):
    update = Signal(object)
    outcome = Signal(object, str)

    def __init__(self, interview, cutoff, settings, search, model, started_ns, parent):
        super().__init__(parent)
        self.interview = interview
        self.cutoff = cutoff
        self.settings = settings
        self.search = search
        self.model = model
        self.started_ns = started_ns
        self.flush_ns = monotonic_ns()
        self._loop = None
        self._task = None
        self.has_answer = False

    def cancel(self):
        self.requestInterruption()
        loop, task = self._loop, self._task
        if loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:  # loop already closed
                pass

    async def _generate(self):
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.current_task()
        first_sentence = None
        seen = False

        def elapsed(now):
            return (now - self.started_ns) // 1_000_000

        if self.isInterruptionRequested():
            return
        async with asyncio.timeout(30), aclosing(self.interview.propose(
            self.cutoff, self.settings, self.search, self.model
        )) as proposals:
            async for proposal in proposals:
                seen = True
                if not proposal.text.strip():
                    self.update.emit(proposal)
                    continue
                self.has_answer = True
                if first_sentence is None and _SENTENCE.search(proposal.text):
                    first_sentence = elapsed(monotonic_ns())
                self.update.emit(proposal)
        if not seen:
            raise LLMError("回答案が返りませんでした。")
        self.outcome.emit(Timing(elapsed(self.flush_ns), first_sentence, elapsed(monotonic_ns())), "")

    def run(self):
        try:
            asyncio.run(self._generate())
        except asyncio.CancelledError:
            pass
        except TimeoutError:
            self.outcome.emit(None, "回答案の生成がタイムアウトしました。")
        except LLMError as exc:
            self.outcome.emit(None, str(exc))
        except Exception:
            self.outcome.emit(None, "回答案を生成できませんでした。設定と接続先を確認してください。")
        finally:
            self._task = self._loop = None


class Session(QObject):
    status_changed = Signal(str)
    capabilities_changed = Signal()
    transcript_changed = Signal()
    question_changed = Signal(str)
    proposal_changed = Signal(object)
    timing_changed = Signal(object)

    def __init__(self, stt, capture, parent=None):
        super().__init__(parent)
        self.stt, self.capture = stt, capture
        self.interview = Interview()
        self.interims: dict[Speaker, str] = {}
        self.interim_starts: dict[Speaker, int] = {}
        self.status = "文字起こしを準備しています…"
        self.status_severity = "normal"
        self._capture_ready = False
        self._auto_answer = False
        self._test_mode = False
        self._test_finished = False
        self._closing = False
        self._previous_cut_ns = None
        self._pending = None
        self._generation = None
        self._seen_requests = 0
        self._settings: InterviewSettings | None = None
        self._search: Search | None = None
        self._model: AnswerModel | None = None
        stt.ready.connect(self._stt_ready)
        stt.failed.connect(self._input_failed)
        stt.transcript.connect(self._transcript)
        stt.flushed.connect(self._flushed)
        capture.ready.connect(self._audio_ready)
        capture.failed.connect(self._input_failed)

    @property
    def can_start(self):
        return not self._closing and self.stt.is_ready and not self.capture.running and self._generation is None

    @property
    def test_running(self):
        return self._test_mode and self.capture.running

    @property
    def can_ask(self):
        return (not self._closing and not self._test_mode and self._capture_ready and self._pending is None
                and self._generation is None)

    def _status(self, label, severity="normal"):
        self.status = label
        self.status_severity = severity
        self.status_changed.emit(label)
        self.capabilities_changed.emit()

    def boot(self):
        self.stt.start()

    def start(self, monitor: str, microphone: str, settings: InterviewSettings, search: Search,
              model: AnswerModel | AnswerPlanner, *, auto_answer: bool = False):
        if not self.can_start:
            return
        self._test_mode = False
        self._test_finished = False
        self._reset_transcript()
        self._settings, self._search, self._model = settings, search, model
        self._auto_answer = auto_answer
        self._status("音声入力を開始しています…")
        try:
            self.capture.start(monitor, microphone)
        except (ValueError, RuntimeError) as exc:
            self._status(str(exc), "error")
        self.capabilities_changed.emit()

    def start_test(self, paths):
        if not self.can_start:
            return
        self._test_mode = True
        self._test_finished = False
        self._auto_answer = False
        try:
            self.capture.start_replay(paths)
        except (FileNotFoundError, EOFError, OSError, ValueError, RuntimeError) as exc:
            self._test_mode = False
            self._status(f"テストを開始できません: {exc}", "error")
        else:
            self._reset_transcript()

    def _reset_transcript(self):
        self.interview = Interview()
        self.interims.clear()
        self.interim_starts.clear()
        self._previous_cut_ns = None
        self.transcript_changed.emit()
        self.question_changed.emit("")
        self.proposal_changed.emit(None)
        self.timing_changed.emit(None)

    def ask(self):
        if not self.can_ask:
            return
        self._seen_requests += 1
        started = monotonic_ns()
        try:
            frame = self.capture.request_cut(self._seen_requests)
        except RuntimeError as exc:
            self._status(str(exc), "error")
            return
        self._pending = _Request(self._seen_requests, frame, started)
        self.question_changed.emit("")
        self.proposal_changed.emit(None)
        self.timing_changed.emit(None)
        self._status("区切りまでの文字起こしを確定しています…")

    @Slot()
    def _stt_ready(self):
        self._status("IngCrowd テスト完了" if self._test_finished else "文字起こしの準備完了。")

    @Slot()
    def _audio_ready(self):
        self._capture_ready = True
        if self._test_mode:
            self._status("IngCrowd テスト中")
            return
        self._status("聞き取り中。相手の発話が止まると自動生成します。" if self._auto_answer
                     else "聞き取り中。質問が終わったら生成ボタンを押してください。")

    @Slot(str)
    def _input_failed(self, message):
        if self._closing:
            return
        self._pending = None
        self._capture_ready = False
        self.capture.stop()
        self.stt.stop()  # a fresh capture clock cannot reuse an old STT stream
        if self._generation is not None:
            self._generation.cancel()
        self._status(f"{message} 再開するにはアプリを起動し直してください。", "error")

    @Slot(object)
    def _transcript(self, event):
        if not self.capture.running or self._closing:
            return
        speaker = Speaker(event["speaker"])
        text = event["text"].strip()
        if event["type"] == "interim":
            self.interims[speaker] = text
            self.interim_starts[speaker] = event["start_frame"] * FRAME_NS
        else:
            self.interims.pop(speaker, None)
            self.interim_starts.pop(speaker, None)
            if text:
                self.interview.record(Utterance(speaker, event["start_frame"] * FRAME_NS,
                                                event["end_frame"] * FRAME_NS, text))
        self.transcript_changed.emit()
        if (self._auto_answer and self.can_ask and speaker is Speaker.INTERVIEWER
                and text and event["type"] == "final" and event.get("pause") is True):
            self.ask()

    @Slot(object)
    def _flushed(self, event):
        if not self._closing and self._test_mode and event['request_id'] == REPLAY_EOF_ID:
            self._test_finished = True
            self.end()
            return
        pending = self._pending
        if self._closing or pending is None or (event["request_id"], event["end_frame"]) != (pending.id, pending.frame):
            return
        self._pending = None
        cutoff = self.interview.snapshot(pending.frame * FRAME_NS, after_ns=self._previous_cut_ns)
        if cutoff is None:
            self._status("新しい質問が聞き取れませんでした。音声入力を確認してください。", "warning")
            return
        self.question_changed.emit(cutoff.question)
        generation = AnswerGeneration(self.interview, cutoff, self._settings, self._search, self._model, pending.started_ns, self)
        self._generation = generation
        generation.update.connect(self._proposal)
        generation.outcome.connect(self._outcome)
        generation.finished.connect(self._finished)
        self._status("回答案を生成しています…")
        generation.start()

    @Slot(object)
    def _proposal(self, proposal):
        if not self._closing and self._capture_ready:
            self.proposal_changed.emit(proposal)

    @Slot(object, str)
    def _outcome(self, timing, error):
        if not self._closing and self._capture_ready:
            if not error and self._generation is not None:
                self._previous_cut_ns = self._generation.cutoff.time_ns
            self.timing_changed.emit(timing)
            if error:
                self._status(error, "error")
            elif self._generation is not None and self._generation.has_answer:
                self._status("回答案を表示しました。引き続き聞き取り中です。")
            else:
                self._status("聞き取り中")

    @Slot()
    def _finished(self):
        generation, self._generation = self._generation, None
        if generation is not None:
            generation.deleteLater()
        self.capabilities_changed.emit()

    @Slot()
    def end(self):
        if self._closing or not self.capture.running:
            return
        self._capture_ready = False
        self._pending = None
        self.capture.stop()
        self.stt.stop()
        if self._generation is not None:
            self._generation.cancel()
        self.interims.clear()
        self.interim_starts.clear()
        self.transcript_changed.emit()
        self._status("IngCrowd テスト完了" if self._test_finished else
                     "IngCrowd テストを停止しました。" if self._test_mode else "面接を終了しました。")
        self.boot()  # the new worker uses a fresh capture time base, but opens no devices

    def close(self):
        if self._closing:
            return
        self._closing = True
        self._pending = None
        self.capture.stop()
        self.stt.stop()
        if self._generation is not None:
            self._generation.cancel()
            self._generation.wait()
