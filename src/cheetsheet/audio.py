"""Dual-source PulseAudio/PipeWire capture and the STT flush barrier."""

from array import array
import json
import subprocess
import sys
import wave
from contextlib import ExitStack
from pathlib import Path
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic_ns

from PySide6.QtCore import QObject, QProcess, QTimer, Signal

from .stt_engine import FRAME_NS, MAX_CHUNK, SAMPLE_RATE, SPEAKERS

REPLAY_EOF_ID = 0

_BLOCK = 640  # 40 ms
_HOLDBACK = 1_600  # 100 ms
_STALL = 2 * SAMPLE_RATE


@dataclass(frozen=True, slots=True)
class AudioSource:
    name: str
    label: str
    monitor: bool


@dataclass(frozen=True, slots=True)
class PlaybackStream:
    index: int
    label: str
    monitor: str


def list_playback_streams() -> list[PlaybackStream]:
    raw = subprocess.check_output(["pactl", "--format=json", "list", "sink-inputs"],
                                  timeout=2, stderr=subprocess.DEVNULL)
    sinks = subprocess.check_output(["pactl", "--format=json", "list", "sinks"],
                                    timeout=2, stderr=subprocess.DEVNULL)
    monitors = {int(sink["index"]): sink["name"] + ".monitor" for sink in json.loads(sinks)}
    streams = []
    for stream in json.loads(raw):
        props = stream.get("properties", {})
        app = props.get("application.name") or props.get("application.process.binary") or "App"
        media = props.get("media.name")
        title = f"{app} — {media}" if media and media != app else app
        if (monitor := monitors.get(int(stream["sink"]))) is not None:
            streams.append(PlaybackStream(int(stream["index"]), title, monitor))
    return streams


def list_sources() -> list[AudioSource]:
    raw = subprocess.check_output(["pactl", "--format=json", "list", "sources"],
                                  timeout=2, stderr=subprocess.DEVNULL)
    return [AudioSource(source["name"], source.get("description", source["name"]),
                        source["name"].endswith(".monitor")) for source in json.loads(raw)]


@dataclass(slots=True)
class _Input:
    cursor: int | None = None
    last_arrival: int | None = None
    raw: bytearray = field(default_factory=bytearray)
    queue: deque[tuple[int, bytes]] = field(default_factory=deque)


class CaptureBarrier:
    """Map continuous PCM frames onto one monotonic clock and fence two streams.

    parecord provides raw PCM without hardware timestamps; anchor each source at
    the first received block (an estimate), then advance by its sample count.
    """

    def __init__(self, send: Callable[[str, int, bytes], bool],
                 flush: Callable[[int, int], bool]):
        self._send = send
        self._flush = flush
        self._inputs = {speaker: _Input() for speaker in SPEAKERS}
        self._cut: tuple[int, int, tuple[str, ...] | None] | None = None

    @property
    def ready(self) -> bool:
        return all(source.cursor is not None for source in self._inputs.values())

    def feed(self, speaker: str, data: bytes, now: int) -> None:
        source = self._inputs[speaker]
        if data:
            source.last_arrival = now
        source.raw.extend(data)
        if source.cursor is None and len(source.raw) >= 2:
            source.cursor = max(0, now - len(source.raw) // 2)
        # Preserve incomplete 16-bit samples, not whole blocks. This lets a
        # cutoff include the last partial block received from the capture pipe.
        complete = len(source.raw) & ~1
        if complete > 2 * _STALL:
            raise RuntimeError("Audio capture processing fell behind.")
        for index in range(0, complete, 2 * _BLOCK):
            pcm = bytes(source.raw[index:min(index + 2 * _BLOCK, complete)])
            source.queue.append((source.cursor, pcm))
            source.cursor += len(pcm) // 2
        del source.raw[:complete]

    def cut(self, frame: int, request_id: int, speakers: tuple[str, ...] | None = None) -> None:
        if not self.ready or self._cut is not None:
            raise RuntimeError("Audio input is not ready for a cutoff yet.")
        self._cut = frame, request_id, speakers

    def advance(self, now: int) -> None:
        for source in self._inputs.values():
            arrival = source.last_arrival if source.last_arrival is not None else 0
            if now - arrival > _STALL or (source.queue and source.cursor - source.queue[0][0] > _STALL):
                raise RuntimeError("One of the audio inputs stalled or fell behind.")
        limit = now - _HOLDBACK if self._cut is None else self._cut[0]
        if not self.ready:
            return
        for speaker, source in self._inputs.items():
            while source.queue and source.queue[0][0] < limit:
                start, pcm = source.queue.popleft()
                split = min(len(pcm), 2 * (limit - start))
                if not self._send(speaker, start, pcm[:split]):
                    raise RuntimeError("Failed to send audio to the transcription service.")
                if split < len(pcm):
                    source.queue.appendleft((limit, pcm[split:]))
        if self._cut is not None:
            cutoff, request_id, speakers = self._cut
            if all(source.cursor >= cutoff for source in self._inputs.values()):
                ok = self._flush(cutoff, request_id) if speakers is None else self._flush(cutoff, request_id, speakers)
                if not ok:
                    raise RuntimeError("Failed to request transcription flush.")
                self._cut = None
            elif now - cutoff > _STALL:
                raise RuntimeError("Timed out waiting for audio up to the cutoff from both inputs.")


class PulseCapture(QObject):
    ready = Signal()
    failed = Signal(str)
    progress = Signal(int, int)  # (current_ms, total_ms) during file replay

    def __init__(self, send, flush, parent=None):
        super().__init__(parent)
        self._send = send
        self._flush = flush
        self._barrier = None
        self._replay = None
        self._replay_speed = 1.0
        self._replay_last_progress_ms = -1
        self._epoch = 0
        self._announced = False
        self._running = False
        self._monitor_proc = QProcess(self)
        self._timer = QTimer(self, interval=25)
        self._timer.timeout.connect(self._tick)
        self._processes = {speaker: QProcess(self) for speaker in SPEAKERS}
        for speaker, process in self._processes.items():
            process.readyReadStandardOutput.connect(lambda s=speaker, p=process: self._receive(s, p))
            process.readyReadStandardError.connect(process.readAllStandardError)
            process.errorOccurred.connect(lambda *_: self._fail("Failed to start or maintain audio capture. Check input devices and parecord."))
            process.finished.connect(lambda *_: self._fail("Audio capture stopped."))

    @property
    def running(self) -> bool:
        return self._running

    def current_frame(self) -> int:
        elapsed = monotonic_ns() - self._epoch
        if self._replay is not None:
            return int((elapsed * self._replay_speed) // FRAME_NS)
        return elapsed // FRAME_NS

    def start(self, monitor: str | PlaybackStream, microphone: str):
        stream = monitor if isinstance(monitor, PlaybackStream) else None
        if stream is not None:
            monitor = stream.monitor
        if (self.running or (monitor != "@DEFAULT_MONITOR@" and not monitor.endswith(".monitor"))
                or not microphone or microphone.endswith(".monitor") or microphone == "@DEFAULT_MONITOR@"):
            raise ValueError("Select distinct call output monitor and microphone devices.")
        self._epoch = monotonic_ns()
        self._barrier = CaptureBarrier(self._send, self._flush)
        self._running = True
        self._announced = False
        for speaker, source in zip(SPEAKERS, (monitor, microphone), strict=True):
            args = [f"--device={source}", "--raw", "--format=s16le",
                    "--rate=16000", "--channels=1", "--latency-msec=50"]
            if speaker == "i" and stream is not None:
                args.append(f"--monitor-stream={stream.index}")
            self._processes[speaker].start("parecord", args)
        self._timer.start()

    @staticmethod
    def _read_resampled_chunk(wav: wave.Wave_read, src_rate: int, src_total: int, dst_start: int, dst_count: int) -> bytes:
        if src_rate == SAMPLE_RATE:
            return wav.readframes(dst_count)
        ratio = src_rate / SAMPLE_RATE
        src_start = min(src_total - 1, int(dst_start * ratio))
        src_end = min(src_total - 1, int((dst_start + dst_count - 1) * ratio) + 1)
        wav.setpos(src_start)
        raw = wav.readframes(src_end - src_start + 1)
        src = array("h")
        src.frombytes(raw)
        if sys.byteorder != "little":
            src.byteswap()
        if not src:
            return b"\x00\x00" * dst_count
        last_idx = len(src) - 1
        dst = array("h", [0] * dst_count)
        for i in range(dst_count):
            pos = (dst_start + i) * ratio - src_start
            lo = int(pos)
            if lo <= 0:
                dst[i] = src[0]
            elif lo >= last_idx:
                dst[i] = src[last_idx]
            else:
                frac = pos - lo
                dst[i] = int(round(src[lo] * (1.0 - frac) + src[lo + 1] * frac))
        if sys.byteorder != "little":
            dst.byteswap()
        return dst.tobytes()

    def start_replay(self, paths: tuple[Path, Path], *, speed: float = 1.0, monitor_audio: Path | None = None):
        if self.running:
            raise RuntimeError("Audio input is already running.")
        with ExitStack() as stack:
            try:
                tracks = [stack.enter_context(wave.open(str(path), "rb")) for path in paths]
            except (wave.Error, EOFError) as exc:
                raise ValueError("Unable to read test audio WAV format.") from exc
            if any((wav.getnchannels(), wav.getsampwidth()) != (1, 2) or wav.getframerate() <= 0 for wav in tracks):
                raise ValueError("Test audio must be mono 16-bit WAV.")
            rates = {wav.getframerate() for wav in tracks}
            lengths = {wav.getnframes() for wav in tracks}
            if len(rates) != 1 or len(lengths) != 1 or not next(iter(lengths)):
                raise ValueError("Test audio requires two tracks with identical sample rate and length.")
            src_rate = next(iter(rates))
            src_total = next(iter(lengths))
            total_16k = max(1, int(round(src_total * SAMPLE_RATE / src_rate)))
            self._replay = stack.pop_all(), tracks, src_rate, src_total, total_16k
        self._replay_speed = max(0.5, min(8.0, float(speed)))
        self._replay_frame = 0
        self._replay_last_progress_ms = -1
        self._epoch = monotonic_ns()
        self._running = True
        if monitor_audio is not None and abs(self._replay_speed - 1.0) < 1e-6 and monitor_audio.is_file():
            self._monitor_proc.start("paplay", [str(monitor_audio)])
        self._timer.start()
        self.ready.emit()

    def _replay_tick(self):
        _, tracks, src_rate, src_total, total = self._replay
        target = min(self.current_frame(), total)
        while self._running and self._replay_frame < target:
            count = min(MAX_CHUNK, target - self._replay_frame)
            for speaker, wav in zip(SPEAKERS, tracks, strict=True):
                pcm = self._read_resampled_chunk(wav, src_rate, src_total, self._replay_frame, count)
                if len(pcm) != count * 2 or not self._send(speaker, self._replay_frame, pcm):
                    raise RuntimeError("Failed to send test audio to transcription.")
            self._replay_frame += count
        cur_ms = int(self._replay_frame * 1000 // SAMPLE_RATE)
        total_ms = int(total * 1000 // SAMPLE_RATE)
        if cur_ms - self._replay_last_progress_ms >= 250 or self._replay_frame == total:
            self._replay_last_progress_ms = cur_ms
            self.progress.emit(cur_ms, total_ms)
        if self._running and self._replay_frame == total:
            self._timer.stop()
            if not self._flush(total, REPLAY_EOF_ID):
                raise RuntimeError("Failed to flush end of test audio.")

    def request_cut(self, request_id: int, *, speakers: tuple[str, ...] | None = None) -> int:
        if not self._running:
            raise RuntimeError("Cannot cut audio input while not running.")
        if self._replay is not None:
            frame = self._replay_frame
            ok = self._flush(frame, request_id) if speakers is None else self._flush(frame, request_id, speakers)
            if not ok:
                raise RuntimeError("Failed to send audio cutoff.")
            return frame
        frame = self.current_frame()
        self._barrier.cut(frame, request_id, speakers)
        # Do not run the barrier synchronously: return the ID and cutoff first.
        return frame

    def _receive(self, speaker: str, process: QProcess):
        data = bytes(process.readAllStandardOutput())
        if not self._running:
            return
        try:
            self._barrier.feed(speaker, data, self.current_frame())
            if self._barrier.ready and not self._announced:
                self._announced = True
                self.ready.emit()
        except RuntimeError as exc:
            self._fail(str(exc))

    def _tick(self):
        if self._running:
            try:
                if self._replay is not None:
                    self._replay_tick()
                else:
                    self._barrier.advance(self.current_frame())
            except (RuntimeError, OSError) as exc:
                self._fail(str(exc))

    def _fail(self, message: str):
        if self._running:
            self.stop()
            self.failed.emit(message)

    def stop(self):
        self._running = False
        self._timer.stop()
        self._barrier = None
        if self._replay is not None:
            self._replay[0].close()
            self._replay = None
        if self._monitor_proc.state() != QProcess.ProcessState.NotRunning:
            self._monitor_proc.kill()
            self._monitor_proc.waitForFinished(250)
        for process in self._processes.values():
            if process.state() != QProcess.ProcessState.NotRunning:
                process.kill()
                process.waitForFinished(250)
