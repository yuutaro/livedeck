"""Local STT worker protocol and model-independent streaming segmenter.

All timestamps on the wire are integer sample frames on a shared 16 kHz clock.
The sender must submit/flush through a cutoff before forwarding later audio.
"""

import base64
import binascii
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from struct import iter_unpack
from time import monotonic_ns
from typing import Any

SAMPLE_RATE = 16_000
BYTES_PER_FRAME = 2
FRAME_NS = 1_000_000_000 // SAMPLE_RATE
MAX_CHUNK = SAMPLE_RATE // 5  # 200 ms
DEFAULT_INTERVIEWER_SILENCE_MS = 500
AUTO_PAUSE_FRAMES = int(DEFAULT_INTERVIEWER_SILENCE_MS * SAMPLE_RATE / 1000)  # 500 ms
SPEAKERS = ("i", "u")
VAD_WINDOW = 512  # Silero's 32 ms input at 16 kHz
VAD_PREROLL = 5 * VAD_WINDOW
VAD_MIN_VOICED = 2 * VAD_WINDOW
Event = dict[str, Any]


def _frame(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("invalid audio frame")
    return value


@dataclass(slots=True)
class _Track:
    start: int = 0
    audio: bytearray = field(default_factory=bytearray)
    expected: int = 0
    silence: int = 0
    last_final: int = 0
    decoded_at: int = 0
    decoded_text: str = ""
    last_decode_ms: int = 0
    pending: bytearray = field(default_factory=bytearray)
    pending_start: int = 0
    preroll: bytearray = field(default_factory=bytearray)
    voiced_ranges: list[tuple[int, int]] = field(default_factory=list)

    @property
    def frames(self) -> int:
        return len(self.audio) // BYTES_PER_FRAME

    def reset_segment(self) -> None:
        self.audio.clear()
        self.silence = 0
        self.decoded_at = 0
        self.decoded_text = ""
        self.last_decode_ms = 0
        self.voiced_ranges.clear()


class Segmenter:
    def __init__(self, decode: Callable[[bytes], str], emit: Callable[[Event], None], *,
                 min_frames: int = 1920, silence_frames: int = 8800,
                 interim_frames: int = 19200, cap_frames: int = 12 * SAMPLE_RATE,
                 rms_threshold: int = 140, interviewer_silence_frames: int | None = None,
                 vad: Callable[[str, bytes], bool] | None = None) -> None:
        self.decode = decode
        self.emit = emit
        self.min_frames = min_frames
        self.silence_frames = silence_frames
        self.interviewer_silence_frames = interviewer_silence_frames or silence_frames
        self.interim_frames = interim_frames
        self.cap_frames = cap_frames
        self.rms_threshold = rms_threshold
        self.vad = vad
        self.tracks = {speaker: _Track() for speaker in SPEAKERS}
        self.flushed_through = 0
        self.should_skip_interim: Callable[[], bool] | None = None

    def _recognize(self, track: _Track, count: int) -> str:
        if count < self.min_frames:
            return ""
        if self.vad is not None:
            voiced = sum(max(0, min(count, end) - start) for start, end in track.voiced_ranges)
            if voiced < VAD_MIN_VOICED:
                return ""
        if count != track.decoded_at:
            t0 = monotonic_ns()
            track.decoded_text = self.decode(bytes(track.audio[:count * BYTES_PER_FRAME])).strip()
            track.last_decode_ms = (monotonic_ns() - t0) // 1_000_000
            track.decoded_at = count
        return track.decoded_text

    def _result(self, speaker: str, track: _Track, count: int, *, final: bool, pause: bool = False,
                reason: str = "") -> None:
        if not final and self.should_skip_interim is not None and self.should_skip_interim():
            return
        text = self._recognize(track, count)
        end = track.start + count
        if final:
            track.last_final = end
        event: Event = {"type": "final" if final else "interim", "speaker": speaker,
                        "start_frame": track.start, "end_frame": end, "text": text, "pause": pause,
                        "decode_ms": track.last_decode_ms}
        if reason:
            event["reason"] = reason
        self.emit(event)

    def audio(self, speaker: str, start: int, pcm: bytes) -> None:
        if speaker not in self.tracks or len(pcm) % BYTES_PER_FRAME:
            raise ValueError("invalid speaker or PCM16 audio")
        count = len(pcm) // BYTES_PER_FRAME
        if not 0 < count <= MAX_CHUNK:
            raise ValueError("invalid PCM chunk length")
        track = self.tracks[speaker]
        if start < max(track.expected, self.flushed_through):
            raise ValueError("overlapping audio or audio older than the flushed cutoff")
        if start != track.expected:
            self._drain_vad(speaker, track, track.expected, partial=True)
            if track.audio:
                self._result(speaker, track, track.frames, final=True, reason="gap")
                track.reset_segment()
            track.preroll.clear()
            if self.vad is not None and (reset := getattr(self.vad, 'reset', None)) is not None:
                reset(speaker)
        track.expected = start + count
        if self.vad is not None:
            if not track.pending:
                track.pending_start = start
            track.pending.extend(pcm)
            self._drain_vad(speaker, track, track.expected)
        else:
            power = sum(sample * sample for (sample,) in iter_unpack("<h", pcm)) / count
            self._consume(speaker, track, start, pcm, math.sqrt(power) >= self.rms_threshold)

    def _drain_vad(self, speaker: str, track: _Track, limit: int, *, partial: bool = False):
        while track.pending:
            count = min(VAD_WINDOW, len(track.pending) // BYTES_PER_FRAME, limit - track.pending_start)
            if count <= 0 or (count < VAD_WINDOW and not partial):
                break
            size = count * BYTES_PER_FRAME
            pcm = bytes(track.pending[:size])
            del track.pending[:size]
            start = track.pending_start
            track.pending_start += count
            voiced = self.vad(speaker, pcm.ljust(VAD_WINDOW * BYTES_PER_FRAME, b'\0'))
            self._consume(speaker, track, start, pcm, voiced)

    def _consume(self, speaker: str, track: _Track, start: int, pcm: bytes, voiced: bool):
        count = len(pcm) // BYTES_PER_FRAME
        if not track.audio:
            if not voiced:
                if self.vad is not None:
                    track.preroll.extend(pcm)
                    del track.preroll[:-VAD_PREROLL * BYTES_PER_FRAME]
                return
            track.start = start - len(track.preroll) // BYTES_PER_FRAME
            track.audio.extend(track.preroll)
            track.preroll.clear()
        if self.vad is not None and voiced:
            track.voiced_ranges.append((track.frames, track.frames + count))
        track.audio.extend(pcm)
        track.silence = 0 if voiced else track.silence + count
        silence_limit = self.interviewer_silence_frames if speaker == "i" else self.silence_frames
        paused = track.silence >= silence_limit
        if paused or track.frames >= self.cap_frames:
            self._result(speaker, track, track.frames, final=True, pause=paused,
                         reason="pause" if paused else "cap")
            track.reset_segment()
        elif self.interim_frames > 0 and track.frames - track.decoded_at >= self.interim_frames:
            self._result(speaker, track, track.frames, final=False, reason="interim")

    def flush(self, cutoff: int, request_id: int, speakers: tuple[str, ...] | None = None) -> None:
        if cutoff < self.flushed_through or any(t.last_final > cutoff for t in self.tracks.values()):
            raise ValueError("cutoff precedes committed audio")
        target_speakers = set(speakers) if speakers is not None else set(self.tracks)
        for speaker, track in self.tracks.items():
            if speaker not in target_speakers:
                continue
            self._drain_vad(speaker, track, cutoff, partial=True)
            track.preroll.clear()
            if track.audio and track.start < cutoff:
                count = min(track.frames, cutoff - track.start)
                self._result(speaker, track, count, final=True, reason="flush")
                remainder = track.audio[count * BYTES_PER_FRAME:]
                remainder_voiced = [(max(0, start - count), end - count)
                                    for start, end in track.voiced_ranges if end > count]
                track.reset_segment()
                track.voiced_ranges.extend(remainder_voiced)
                track.start += count
                if remainder:
                    track.audio = remainder
        self.flushed_through = cutoff
        self.emit({"type": "flushed", "request_id": request_id, "end_frame": cutoff})

    def handle(self, command: Event) -> None:
        kind = command.get("type")
        if kind == "audio":
            encoded = command.get("pcm")
            speaker = command.get("speaker")
            if not isinstance(speaker, str) or not isinstance(encoded, str) or len(encoded) > 4 * ((MAX_CHUNK * 2 + 2) // 3):
                raise ValueError("invalid audio command")
            try:
                pcm = base64.b64decode(encoded, validate=True)
            except binascii.Error as exc:
                raise ValueError("invalid base64 PCM") from exc
            self.audio(speaker, _frame(command.get("start_frame")), pcm)
        elif kind == "flush":
            raw_speakers = command.get("speakers")
            if raw_speakers is None:
                speakers = None
            elif isinstance(raw_speakers, list) and all(isinstance(s, str) for s in raw_speakers):
                speakers = tuple(raw_speakers)
            else:
                raise ValueError("invalid flush speakers")
            self.flush(_frame(command.get("end_frame")), _frame(command.get("request_id")), speakers=speakers)
        else:
            raise ValueError("unknown STT command")
