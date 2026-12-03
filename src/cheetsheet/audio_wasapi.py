"""Windows WASAPI loopback + microphone capture backend via PyAudioWPatch.

Designed so device enumeration, PCM normalization, silence padding, and barrier
integration can be unit-tested cleanly on non-Windows platforms via dependency
injection of a mock PyAudioWPatch module.
"""

from __future__ import annotations

from array import array
from collections import deque
from contextlib import ExitStack
import math
from pathlib import Path
import sys
import threading
from time import monotonic_ns
import wave

from PySide6.QtCore import QObject, QTimer, Signal

from .audio_playback import MonitorAudioPlayer
from .stt_engine import FRAME_NS, MAX_CHUNK, SAMPLE_RATE, SPEAKERS

DEFAULT_MONITOR_ID = '@DEFAULT_MONITOR@'
DEFAULT_SOURCE_ID = '@DEFAULT_SOURCE@'
WASAPI_LOOPBACK_PREFIX = 'wasapi:loopback:'
WASAPI_INPUT_PREFIX = 'wasapi:input:'

# When Windows outputs no sound, WASAPI loopback delivers zero packets.
# Inject silent 16kHz PCM once a gap exceeds this threshold so CaptureBarrier stays synchronized.
_SILENCE_PAD_THRESHOLD_FRAMES = int(0.08 * SAMPLE_RATE)  # 80 ms
_SILENCE_PAD_CHUNK_FRAMES = 640  # 40 ms


def pcm_rms_level(pcm: bytes) -> float:
    """Compute a normalized visual audio level in [0.0, 1.0] from s16le mono PCM."""
    usable = len(pcm) & ~1
    if usable < 2:
        return 0.0
    samples = array('h')
    samples.frombytes(pcm[:usable])
    if sys.byteorder != 'little':
        samples.byteswap()
    if not samples:
        return 0.0
    mean_sq = sum(s * s for s in samples) / len(samples)
    rms = math.sqrt(mean_sq) / 32768.0
    if rms <= 1e-6:
        return 0.0
    # Mild square-root curve makes normal speech (-24..-6 dBFS) clearly visible on UI meters.
    return max(0.0, min(1.0, math.sqrt(rms * 2.5)))


def normalize_pcm_to_16k_mono(
    data: bytes,
    *,
    channels: int,
    sample_rate: int,
    target_rate: int = SAMPLE_RATE,
) -> bytes:
    """Convert interleaved s16le PCM (any channel count & rate) to 16kHz mono s16le."""
    if channels < 1 or sample_rate <= 0:
        raise ValueError('channels must be >= 1 and sample_rate must be > 0.')
    frame_bytes = 2 * channels
    usable = (len(data) // frame_bytes) * frame_bytes
    if usable == 0:
        return b''
    if channels == 1 and sample_rate == target_rate:
        return data[:usable]

    src = array('h')
    src.frombytes(data[:usable])
    if sys.byteorder != 'little':
        src.byteswap()

    frame_count = len(src) // channels
    if channels == 1:
        mono = src
    elif channels == 2:
        mono = array('h', ((src[i] + src[i + 1]) // 2 for i in range(0, len(src), 2)))
    else:
        mono = array('h', (
            sum(src[i:i + channels]) // channels
            for i in range(0, len(src), channels)
        ))

    if sample_rate == target_rate or frame_count == 0:
        out = mono
    else:
        dst_count = max(1, int(round(frame_count * target_rate / sample_rate)))
        ratio = sample_rate / target_rate
        last_idx = frame_count - 1
        out = array('h', [0] * dst_count)
        for i in range(dst_count):
            pos = i * ratio
            lo = int(pos)
            if lo <= 0:
                out[i] = mono[0]
            elif lo >= last_idx:
                out[i] = mono[last_idx]
            else:
                frac = pos - lo
                out[i] = int(round(mono[lo] * (1.0 - frac) + mono[lo + 1] * frac))

    if sys.byteorder != 'little':
        out.byteswap()
    return out.tobytes()


def _import_pyaudiowpatch(pyaudio_mod=None):
    if pyaudio_mod is not None:
        return pyaudio_mod
    try:
        import pyaudiowpatch as pa_mod
    except ImportError as exc:
        raise RuntimeError(
            'Windows audio capture requires PyAudioWPatch. Install it with: pip install PyAudioWPatch'
        ) from exc
    return pa_mod


def list_wasapi_sources(pyaudio_mod=None):
    """Enumerate Windows WASAPI loopback monitors and microphone inputs as AudioSource items."""
    from .audio import AudioSource

    pa_mod = _import_pyaudiowpatch(pyaudio_mod)
    sources: list[AudioSource] = []
    pa = pa_mod.PyAudio()
    try:
        try:
            wasapi = pa.get_host_api_info_by_type(pa_mod.paWASAPI)
        except OSError as exc:
            raise RuntimeError('WASAPI host API is not available on this system.') from exc
        wasapi_idx = wasapi['index']

        seen_loopback: set[int] = set()
        if hasattr(pa, 'get_loopback_device_info_generator'):
            for dev in pa.get_loopback_device_info_generator():
                idx = int(dev['index'])
                seen_loopback.add(idx)
                name = str(dev.get('name') or f'Loopback {idx}')
                sources.append(AudioSource(f'{WASAPI_LOOPBACK_PREFIX}{idx}', name, True))

        count = int(pa.get_device_count())
        for idx in range(count):
            if idx in seen_loopback:
                continue
            dev = pa.get_device_info_by_index(idx)
            if int(dev.get('hostApi', -1)) != wasapi_idx:
                continue
            max_in = int(dev.get('maxInputChannels', 0))
            if max_in <= 0:
                continue
            is_loopback = bool(dev.get('isLoopbackDevice', False))
            name = str(dev.get('name') or f'Device {idx}')
            if is_loopback:
                sources.append(AudioSource(f'{WASAPI_LOOPBACK_PREFIX}{idx}', name, True))
            else:
                sources.append(AudioSource(f'{WASAPI_INPUT_PREFIX}{idx}', name, False))
    finally:
        pa.terminate()
    return sources


def resolve_wasapi_device(pa, pa_mod, device_id: str, *, loopback: bool) -> dict:
    """Resolve a logical device ID (`@DEFAULT_MONITOR@`, `wasapi:loopback:3`, etc.) to a PyAudio device dict."""
    if loopback:
        if device_id == DEFAULT_MONITOR_ID:
            if hasattr(pa, 'get_default_wasapi_loopback'):
                return pa.get_default_wasapi_loopback()
            wasapi = pa.get_host_api_info_by_type(pa_mod.paWASAPI)
            default_out = pa.get_device_info_by_index(int(wasapi['defaultOutputDevice']))
            if hasattr(pa, 'get_loopback_device_info_generator'):
                for dev in pa.get_loopback_device_info_generator():
                    if default_out['name'] in str(dev.get('name', '')):
                        return dev
            raise RuntimeError('Default WASAPI loopback device could not be found.')
        if not device_id.startswith(WASAPI_LOOPBACK_PREFIX):
            raise ValueError(f'Invalid WASAPI loopback device ID: {device_id}')
        idx = int(device_id[len(WASAPI_LOOPBACK_PREFIX):])
        return pa.get_device_info_by_index(idx)

    if device_id == DEFAULT_SOURCE_ID:
        wasapi = pa.get_host_api_info_by_type(pa_mod.paWASAPI)
        default_in = int(wasapi.get('defaultInputDevice', -1))
        if default_in < 0:
            raise RuntimeError('Default WASAPI microphone device could not be found.')
        return pa.get_device_info_by_index(default_in)
    if not device_id.startswith(WASAPI_INPUT_PREFIX):
        raise ValueError(f'Invalid WASAPI microphone device ID: {device_id}')
    idx = int(device_id[len(WASAPI_INPUT_PREFIX):])
    return pa.get_device_info_by_index(idx)


class WasapiCapture(QObject):
    """Windows dual-source WASAPI loopback + microphone capture compatible with PulseCapture."""

    ready = Signal()
    failed = Signal(str)
    progress = Signal(int, int)

    def __init__(self, send, flush, parent=None, *, pyaudio_mod=None):
        super().__init__(parent)
        self._send = send
        self._flush = flush
        self._pyaudio_mod = pyaudio_mod
        self._barrier = None
        self._replay = None
        self._replay_speed = 1.0
        self._replay_last_progress_ms = -1
        self._epoch = 0
        self._announced = False
        self._running = False
        self._pa = None
        self._streams: dict[str, object] = {}
        self._lock = threading.Lock()
        self._incoming: dict[str, deque[bytes]] = {s: deque() for s in SPEAKERS}
        self._last_rx_frame: dict[str, int] = {s: 0 for s in SPEAKERS}
        self._stream_error: str = ''
        self._timer = QTimer(self, interval=25)
        self._timer.timeout.connect(self._tick)
        self._monitor_player = MonitorAudioPlayer(self)

    def set_monitor_muted(self, muted: bool) -> None:
        self._monitor_player.set_muted(muted)

    @property
    def running(self) -> bool:
        return self._running

    def current_frame(self) -> int:
        elapsed = monotonic_ns() - self._epoch
        if self._replay is not None:
            return int((elapsed * self._replay_speed) // FRAME_NS)
        return elapsed // FRAME_NS

    def start(self, monitor: str, microphone: str):
        from .audio import CaptureBarrier, PlaybackStream

        if isinstance(monitor, PlaybackStream):
            monitor = monitor.monitor
        if (
            self._running
            or not monitor
            or not microphone
            or monitor == microphone
            or (monitor != DEFAULT_MONITOR_ID and not monitor.startswith(WASAPI_LOOPBACK_PREFIX))
            or (microphone != DEFAULT_SOURCE_ID and not microphone.startswith(WASAPI_INPUT_PREFIX))
        ):
            raise ValueError('Select distinct call output monitor and microphone devices.')

        pa_mod = _import_pyaudiowpatch(self._pyaudio_mod)
        pa = pa_mod.PyAudio()
        opened: dict[str, object] = {}
        try:
            mon_dev = resolve_wasapi_device(pa, pa_mod, monitor, loopback=True)
            mic_dev = resolve_wasapi_device(pa, pa_mod, microphone, loopback=False)
            self._epoch = monotonic_ns()
            self._barrier = CaptureBarrier(self._send, self._flush)
            self._announced = False
            self._stream_error = ''
            with self._lock:
                for s in SPEAKERS:
                    self._incoming[s].clear()
                    self._last_rx_frame[s] = 0

            for speaker, dev in (('i', mon_dev), ('u', mic_dev)):
                channels = max(1, int(dev.get('maxInputChannels', 1)))
                rate = max(8000, int(round(float(dev.get('defaultSampleRate', SAMPLE_RATE)))))
                frames_per_buffer = max(256, int(rate * 0.04))

                def _make_callback(spk: str, ch: int, sr: int):
                    def _cb(in_data, _frame_count, _time_info, _status):
                        try:
                            pcm = normalize_pcm_to_16k_mono(in_data, channels=ch, sample_rate=sr)
                            if pcm:
                                with self._lock:
                                    self._incoming[spk].append(pcm)
                        except Exception as exc:
                            with self._lock:
                                self._stream_error = f'WASAPI audio callback error: {exc}'
                        return (None, pa_mod.paContinue)
                    return _cb

                stream = pa.open(
                    format=pa_mod.paInt16,
                    channels=channels,
                    rate=rate,
                    input=True,
                    input_device_index=int(dev['index']),
                    frames_per_buffer=frames_per_buffer,
                    stream_callback=_make_callback(speaker, channels, rate),
                )
                opened[speaker] = stream
            for stream in opened.values():
                if hasattr(stream, 'start_stream'):
                    stream.start_stream()
        except Exception:
            for stream in opened.values():
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            try:
                pa.terminate()
            except Exception:
                pass
            raise

        self._pa = pa
        self._streams = opened
        self._running = True
        self._timer.start()

    def start_replay(self, paths: tuple[Path, Path], *, speed: float = 1.0, monitor_audio: Path | None = None):
        if self._running:
            raise RuntimeError('Audio input is already running.')
        with ExitStack() as stack:
            try:
                tracks = [stack.enter_context(wave.open(str(path), 'rb')) for path in paths]
            except (wave.Error, EOFError) as exc:
                raise ValueError('Unable to read test audio WAV format.') from exc
            if any((wav.getnchannels(), wav.getsampwidth()) != (1, 2) or wav.getframerate() <= 0 for wav in tracks):
                raise ValueError('Test audio must be mono 16-bit WAV.')
            rates = {wav.getframerate() for wav in tracks}
            lengths = {wav.getnframes() for wav in tracks}
            if len(rates) != 1 or len(lengths) != 1 or not next(iter(lengths)):
                raise ValueError('Test audio requires two tracks with identical sample rate and length.')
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
            self._monitor_player.start(monitor_audio)
        self._timer.start()
        self.ready.emit()

    def _replay_tick(self):
        from .audio import PulseCapture, REPLAY_EOF_ID

        _, tracks, src_rate, src_total, total = self._replay
        target = min(self.current_frame(), total)
        while self._running and self._replay_frame < target:
            count = min(MAX_CHUNK, target - self._replay_frame)
            for speaker, wav in zip(SPEAKERS, tracks, strict=True):
                pcm = PulseCapture._read_resampled_chunk(wav, src_rate, src_total, self._replay_frame, count)
                if len(pcm) != count * 2 or not self._send(speaker, self._replay_frame, pcm):
                    raise RuntimeError('Failed to send test audio to transcription.')
            self._replay_frame += count
        cur_ms = int(self._replay_frame * 1000 // SAMPLE_RATE)
        total_ms = int(total * 1000 // SAMPLE_RATE)
        if cur_ms - self._replay_last_progress_ms >= 250 or self._replay_frame == total:
            self._replay_last_progress_ms = cur_ms
            self.progress.emit(cur_ms, total_ms)
        if self._running and self._replay_frame == total:
            self._timer.stop()
            if not self._flush(total, REPLAY_EOF_ID):
                raise RuntimeError('Failed to flush end of test audio.')

    def request_cut(self, request_id: int, *, speakers: tuple[str, ...] | None = None) -> int:
        if not self._running:
            raise RuntimeError('Cannot cut audio input while not running.')
        if self._replay is not None:
            frame = self._replay_frame
            ok = self._flush(frame, request_id) if speakers is None else self._flush(frame, request_id, speakers)
            if not ok:
                raise RuntimeError('Failed to send audio cutoff.')
            return frame
        frame = self.current_frame()
        self._barrier.cut(frame, request_id, speakers)
        return frame

    def _tick(self):
        if not self._running:
            return
        try:
            if self._replay is not None:
                self._replay_tick()
                return
            now = self.current_frame()
            with self._lock:
                err = self._stream_error
                drained = {s: list(self._incoming[s]) for s in SPEAKERS}
                for s in SPEAKERS:
                    self._incoming[s].clear()
            if err:
                raise RuntimeError(err)

            for speaker in SPEAKERS:
                chunks = drained[speaker]
                if chunks:
                    for pcm in chunks:
                        self._barrier.feed(speaker, pcm, now)
                    self._last_rx_frame[speaker] = now
                elif speaker == 'i' and now - self._last_rx_frame['i'] >= _SILENCE_PAD_THRESHOLD_FRAMES:
                    # WASAPI loopback emits no packets while system output is silent: pad zeros.
                    gap = min(now - self._last_rx_frame['i'], _SILENCE_PAD_CHUNK_FRAMES * 4)
                    pad_frames = max(_SILENCE_PAD_CHUNK_FRAMES, gap)
                    self._barrier.feed('i', b'\x00\x00' * pad_frames, now)
                    self._last_rx_frame['i'] = now

            if self._barrier.ready and not self._announced:
                self._announced = True
                self.ready.emit()
            self._barrier.advance(now)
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
        self._monitor_player.stop()
        for stream in self._streams.values():
            try:
                if hasattr(stream, 'stop_stream'):
                    stream.stop_stream()
                if hasattr(stream, 'close'):
                    stream.close()
            except Exception:
                pass
        self._streams.clear()
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None
