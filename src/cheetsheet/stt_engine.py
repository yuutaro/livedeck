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
from typing import Any

SAMPLE_RATE = 16_000
BYTES_PER_FRAME = 2
FRAME_NS = 1_000_000_000 // SAMPLE_RATE
MAX_CHUNK = SAMPLE_RATE // 5  # 200 ms
AUTO_PAUSE_FRAMES = 14_400  # 900 ms
SPEAKERS = ("i", "u")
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

    @property
    def frames(self) -> int:
        return len(self.audio) // BYTES_PER_FRAME

    def reset_segment(self) -> None:
        self.audio.clear()
        self.silence = 0
        self.decoded_at = 0
        self.decoded_text = ""


class Segmenter:
    def __init__(self, decode: Callable[[bytes], str], emit: Callable[[Event], None], *,
                 min_frames: int = 1920, silence_frames: int = 8800,
                 interim_frames: int = 19200, cap_frames: int = 12 * SAMPLE_RATE,
                 rms_threshold: int = 140, interviewer_silence_frames: int | None = None) -> None:
        self.decode = decode
        self.emit = emit
        self.min_frames = min_frames
        self.silence_frames = silence_frames
        self.interviewer_silence_frames = interviewer_silence_frames or silence_frames
        self.interim_frames = interim_frames
        self.cap_frames = cap_frames
        self.rms_threshold = rms_threshold
        self.tracks = {speaker: _Track() for speaker in SPEAKERS}
        self.flushed_through = 0

    def _recognize(self, track: _Track, count: int) -> str:
        if count < self.min_frames:
            return ""
        if count != track.decoded_at:
            track.decoded_text = self.decode(bytes(track.audio[:count * BYTES_PER_FRAME])).strip()
            track.decoded_at = count
        return track.decoded_text

    def _result(self, speaker: str, track: _Track, count: int, *, final: bool, pause: bool = False) -> None:
        text = self._recognize(track, count)
        end = track.start + count
        if final:
            track.last_final = end
        self.emit({"type": "final" if final else "interim", "speaker": speaker,
                   "start_frame": track.start, "end_frame": end, "text": text, "pause": pause})

    def audio(self, speaker: str, start: int, pcm: bytes) -> None:
        if speaker not in self.tracks or len(pcm) % BYTES_PER_FRAME:
            raise ValueError("invalid speaker or PCM16 audio")
        count = len(pcm) // BYTES_PER_FRAME
        if not 0 < count <= MAX_CHUNK:
            raise ValueError("invalid PCM chunk length")
        track = self.tracks[speaker]
        if start < max(track.expected, self.flushed_through):
            raise ValueError("overlapping audio or audio older than the flushed cutoff")
        if track.audio and start != track.expected:
            self._result(speaker, track, track.frames, final=True)
            track.reset_segment()
        track.expected = start + count
        power = sum(sample * sample for (sample,) in iter_unpack("<h", pcm)) / count
        voiced = math.sqrt(power) >= self.rms_threshold
        if not track.audio:
            if not voiced:
                return
            track.start = start
        track.audio.extend(pcm)
        track.silence = 0 if voiced else track.silence + count
        silence_limit = self.interviewer_silence_frames if speaker == "i" else self.silence_frames
        paused = track.silence >= silence_limit
        if paused or track.frames >= self.cap_frames:
            self._result(speaker, track, track.frames, final=True, pause=paused)
            track.reset_segment()
        elif track.frames - track.decoded_at >= self.interim_frames:
            self._result(speaker, track, track.frames, final=False)

    def flush(self, cutoff: int, request_id: int) -> None:
        if cutoff < self.flushed_through or any(t.last_final > cutoff for t in self.tracks.values()):
            raise ValueError("cutoff precedes committed audio")
        for speaker, track in self.tracks.items():
            if track.audio and track.start < cutoff:
                count = min(track.frames, cutoff - track.start)
                self._result(speaker, track, count, final=True)
                remainder = track.audio[count * BYTES_PER_FRAME:]
                track.reset_segment()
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
            self.flush(_frame(command.get("end_frame")), _frame(command.get("request_id")))
        else:
            raise ValueError("unknown STT command")
