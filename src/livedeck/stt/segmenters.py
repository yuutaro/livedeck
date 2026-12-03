"""Built-in interchangeable STT segmenter strategies."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from time import monotonic_ns

from ..stt_engine import BYTES_PER_FRAME, Event, SAMPLE_RATE, Segmenter, VAD_MIN_VOICED, _Track
from . import SegmenterConfig, SegmenterSpec, register_segmenter


class SoftPauseSegmenter(Segmenter):
    """Splits at a natural breath pause when speech resumes past `soft_cap_frames`, never eating final `pause=True`."""

    def __init__(
        self,
        decode: Callable[[bytes], str],
        emit: Callable[[Event], None],
        *,
        soft_cap_frames: int = 10 * SAMPLE_RATE,
        soft_pause_frames: int = 4480,
        long_pause_rule: tuple[int, int] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(decode, emit, **kwargs)
        self.soft_cap_frames = soft_cap_frames
        self.soft_pause_frames = soft_pause_frames
        self.long_pause_rule = long_pause_rule

    def _consume(self, speaker: str, track: _Track, start: int, pcm: bytes, voiced: bool):
        count = len(pcm) // BYTES_PER_FRAME
        if not track.audio:
            if not voiced:
                if self.vad is not None:
                    track.preroll.extend(pcm)
                    del track.preroll[:-5 * 512 * BYTES_PER_FRAME]
                return
            track.start = start - len(track.preroll) // BYTES_PER_FRAME
            track.audio.extend(track.preroll)
            track.preroll.clear()

        # If speech resumes after a natural breath pause and the buffer already passed soft_cap_frames,
        # finalize the completed clause cleanly before starting the next sentence.
        pause_frames = self.soft_pause_frames
        if self.long_pause_rule is not None:
            long_frames, short_pause = self.long_pause_rule
            if track.frames >= long_frames:
                pause_frames = min(pause_frames, short_pause)
        if voiced and track.frames >= self.soft_cap_frames and track.silence >= pause_frames:
            self._result(speaker, track, track.frames, final=True, pause=False, reason='soft_pause')
            track.reset_segment()
            track.start = start

        if self.vad is not None and voiced:
            track.voiced_ranges.append((track.frames, track.frames + count))
        track.audio.extend(pcm)
        track.silence = 0 if voiced else track.silence + count
        silence_limit = self.interviewer_silence_frames if speaker == 'i' else self.silence_frames
        paused = track.silence >= silence_limit
        if paused or track.frames >= self.cap_frames:
            self._result(speaker, track, track.frames, final=True, pause=paused,
                         reason='pause' if paused else 'cap')
            track.reset_segment()
        elif self.interim_frames > 0 and track.frames - track.decoded_at >= self.interim_frames:
            self._result(speaker, track, track.frames, final=False, reason='interim')


class OverlapCapSegmenter(Segmenter):
    """Retains trailing `overlap_frames` when forced-cutting at cap to reduce mid-word clipping."""

    def __init__(
        self,
        decode: Callable[[bytes], str],
        emit: Callable[[Event], None],
        *,
        overlap_frames: int = 9600,
        **kwargs,
    ) -> None:
        super().__init__(decode, emit, **kwargs)
        self.overlap_frames = max(0, overlap_frames)

    def _consume(self, speaker: str, track: _Track, start: int, pcm: bytes, voiced: bool):
        count = len(pcm) // BYTES_PER_FRAME
        if not track.audio:
            if not voiced:
                if self.vad is not None:
                    track.preroll.extend(pcm)
                    del track.preroll[:-5 * 512 * BYTES_PER_FRAME]
                return
            track.start = start - len(track.preroll) // BYTES_PER_FRAME
            track.audio.extend(track.preroll)
            track.preroll.clear()
        if self.vad is not None and voiced:
            track.voiced_ranges.append((track.frames, track.frames + count))
        track.audio.extend(pcm)
        track.silence = 0 if voiced else track.silence + count
        silence_limit = self.interviewer_silence_frames if speaker == 'i' else self.silence_frames
        paused = track.silence >= silence_limit
        if paused:
            self._result(speaker, track, track.frames, final=True, pause=True, reason='pause')
            track.reset_segment()
        elif track.frames >= self.cap_frames:
            total = track.frames
            self._result(speaker, track, total, final=True, pause=False, reason='cap')
            keep = min(self.overlap_frames, total // 2)
            if keep > 0:
                tail = bytearray(track.audio[(total - keep) * BYTES_PER_FRAME:])
                tail_voiced = [
                    (max(0, s - (total - keep)), e - (total - keep))
                    for s, e in track.voiced_ranges if e > (total - keep)
                ]
                new_start = track.start + (total - keep)
                track.reset_segment()
                track.start = new_start
                track.audio = tail
                track.voiced_ranges.extend(tail_voiced)
            else:
                track.reset_segment()
        elif self.interim_frames > 0 and track.frames - track.decoded_at >= self.interim_frames:
            self._result(speaker, track, track.frames, final=False, reason='interim')


class VadRegionSegmenter(Segmenter):
    """Pure VAD-region segmenter for long-context ASR (e.g. Qwen3-ASR): splits only on silence pause or safety cap."""

    def __init__(
        self,
        decode: Callable[[bytes], str],
        emit: Callable[[Event], None],
        *,
        long_interim_after_frames: int = 12 * SAMPLE_RATE,
        long_interim_frames: int = 0,
        interim_window_frames: int = 0,
        **kwargs,
    ) -> None:
        super().__init__(decode, emit, **kwargs)
        self.long_interim_after_frames = max(0, long_interim_after_frames)
        self.long_interim_frames = max(0, long_interim_frames)
        self.interim_window_frames = max(0, interim_window_frames)
        self._windowed_speakers: set[str] = set()

    def _result(self, speaker: str, track: _Track, count: int, *, final: bool, pause: bool = False,
                reason: str = "") -> None:
        if not final and self.interim_window_frames > 0 and count > self.interim_window_frames:
            if self.should_skip_interim is not None and self.should_skip_interim():
                return
            if count < self.min_frames:
                text = ""
            else:
                if self.vad is not None:
                    voiced = sum(max(0, min(count, end) - start) for start, end in track.voiced_ranges)
                    if voiced < VAD_MIN_VOICED:
                        text = ""
                    else:
                        start_offset = count - self.interim_window_frames
                        t0 = monotonic_ns()
                        text = self.decode(bytes(track.audio[start_offset * BYTES_PER_FRAME:count * BYTES_PER_FRAME])).strip()
                        track.last_decode_ms = (monotonic_ns() - t0) // 1_000_000
                        track.decoded_at = count
                        self._windowed_speakers.add(speaker)
                else:
                    start_offset = count - self.interim_window_frames
                    t0 = monotonic_ns()
                    text = self.decode(bytes(track.audio[start_offset * BYTES_PER_FRAME:count * BYTES_PER_FRAME])).strip()
                    track.last_decode_ms = (monotonic_ns() - t0) // 1_000_000
                    track.decoded_at = count
                    self._windowed_speakers.add(speaker)
            event: Event = {
                "type": "interim",
                "speaker": speaker,
                "start_frame": track.start,
                "end_frame": track.start + count,
                "text": text,
                "pause": False,
                "decode_ms": track.last_decode_ms,
            }
            if reason:
                event["reason"] = reason
            self.emit(event)
            return

        if final and speaker in self._windowed_speakers:
            # Force full-region decode on finalization if an earlier interim used a trailing window.
            track.decoded_at = -1
            self._windowed_speakers.discard(speaker)
        super()._result(speaker, track, count, final=final, pause=pause, reason=reason)

    def _consume(self, speaker: str, track: _Track, start: int, pcm: bytes, voiced: bool):
        count = len(pcm) // BYTES_PER_FRAME
        if not track.audio:
            if not voiced:
                if self.vad is not None:
                    track.preroll.extend(pcm)
                    del track.preroll[:-5 * 512 * BYTES_PER_FRAME]
                return
            track.start = start - len(track.preroll) // BYTES_PER_FRAME
            track.audio.extend(track.preroll)
            track.preroll.clear()
        if self.vad is not None and voiced:
            track.voiced_ranges.append((track.frames, track.frames + count))
        track.audio.extend(pcm)
        track.silence = 0 if voiced else track.silence + count
        silence_limit = self.interviewer_silence_frames if speaker == 'i' else self.silence_frames
        paused = track.silence >= silence_limit
        if paused or track.frames >= self.cap_frames:
            self._result(speaker, track, track.frames, final=True, pause=paused,
                         reason='pause' if paused else 'cap')
            track.reset_segment()
            self._windowed_speakers.discard(speaker)
        elif self.interim_frames > 0:
            interval = (
                self.long_interim_frames
                if (self.long_interim_frames > 0 and track.frames >= self.long_interim_after_frames)
                else self.interim_frames
            )
            if track.frames - track.decoded_at >= interval:
                self._result(speaker, track, track.frames, final=False, reason='interim')


register_segmenter(
    SegmenterSpec(
        id='fixed_cap_v1',
        label='Fixed Cap v1 (legacy baseline)',
        description='Legacy segmenter splitting on silence threshold (900ms interviewer / 550ms candidate) and a fixed duration cap.',
        max_segment_sec=24,
    ),
    lambda decode, emit, cfg: Segmenter(
        decode,
        emit,
        silence_frames=cfg.silence_frames,
        interviewer_silence_frames=cfg.interviewer_silence_frames,
        interim_frames=cfg.interim_frames,
        cap_frames=cfg.cap_frames,
        rms_threshold=cfg.rms_threshold,
        vad=cfg.vad,
    ),
)


def _build_soft_pause(
    decode, emit, cfg: SegmenterConfig, *, minimum_cap_sec: int = 24,
    long_pause_rule: tuple[int, int] | None = None,
) -> SoftPauseSegmenter:
    return SoftPauseSegmenter(
        decode,
        emit,
        silence_frames=cfg.silence_frames,
        interviewer_silence_frames=cfg.interviewer_silence_frames,
        interim_frames=cfg.interim_frames,
        cap_frames=max(cfg.cap_frames, minimum_cap_sec * SAMPLE_RATE),
        rms_threshold=cfg.rms_threshold,
        vad=cfg.vad,
        soft_cap_frames=cfg.soft_cap_frames,
        soft_pause_frames=cfg.soft_pause_frames,
        long_pause_rule=long_pause_rule,
    )


register_segmenter(
    SegmenterSpec(
        id='soft_pause_v1',
        label='Soft Pause v1',
        description='Looks for a brief breath/clause pause (~280ms) after the soft cap to split cleanly without cutting mid-sentence.',
        max_segment_sec=24,
    ),
    _build_soft_pause,
)

register_segmenter(
    SegmenterSpec(
        id='soft_pause_6s_v1',
        label='Soft Pause v1 (search from 6s)',
        description='Comparison preset that starts searching for a brief pause after 6s of accumulated speech.',
        max_segment_sec=24,
    ),
    lambda decode, emit, cfg: _build_soft_pause(
        decode, emit, replace(cfg, soft_cap_frames=6 * SAMPLE_RATE),
    ),
)

register_segmenter(
    SegmenterSpec(
        id='soft_pause_6s_cap18_v1',
        label='Soft Pause v1 (6s search / 18s cap)',
        description='Keeps the 6s soft-pause search while lowering the forced split cap to 18s.',
        max_segment_sec=18,
    ),
    lambda decode, emit, cfg: _build_soft_pause(
        decode, emit, replace(cfg, soft_cap_frames=6 * SAMPLE_RATE), minimum_cap_sec=18,
    ),
)

register_segmenter(
    SegmenterSpec(
        id='soft_pause_6s_cap18_relax_v1',
        label='Soft Pause v1 (relaxed pause on long speech)',
        description='Whisper-compatible segmenter based on 6s/18s that accepts a 192ms pause once the buffer exceeds 16s.',
        max_segment_sec=18,
    ),
    lambda decode, emit, cfg: _build_soft_pause(
        decode, emit, replace(cfg, soft_cap_frames=6 * SAMPLE_RATE), minimum_cap_sec=18,
        long_pause_rule=(16 * SAMPLE_RATE, 3072),
    ),
)

register_segmenter(
    SegmenterSpec(
        id='overlap_cap_v1',
        label='Overlap Cap v1',
        description='Carries over the trailing 0.6s into the next chunk on forced cap splits to reduce boundary word loss.',
        max_segment_sec=24,
    ),
    lambda decode, emit, cfg: OverlapCapSegmenter(
        decode,
        emit,
        silence_frames=cfg.silence_frames,
        interviewer_silence_frames=cfg.interviewer_silence_frames,
        interim_frames=cfg.interim_frames,
        cap_frames=cfg.cap_frames,
        rms_threshold=cfg.rms_threshold,
        vad=cfg.vad,
        overlap_frames=cfg.overlap_frames,
    ),
)

register_segmenter(
    SegmenterSpec(
        id='vad_region_v1',
        label='Pure VAD Region v1 (relaxed long interim)',
        description='Commits utterances strictly on VAD silence (45s safety cap); relaxes interim interval to 2.4s past 12s.',
        supported_backends=('qwen3_asr',),
        max_segment_sec=45,
    ),
    lambda decode, emit, cfg: VadRegionSegmenter(
        decode,
        emit,
        silence_frames=cfg.silence_frames,
        interviewer_silence_frames=cfg.interviewer_silence_frames,
        interim_frames=cfg.interim_frames,
        cap_frames=max(cfg.cap_frames, 45 * SAMPLE_RATE),
        rms_threshold=cfg.rms_threshold,
        vad=cfg.vad,
        long_interim_after_frames=12 * SAMPLE_RATE,
        long_interim_frames=max(cfg.interim_frames * 2, int(2.4 * SAMPLE_RATE)),
    ),
)

register_segmenter(
    SegmenterSpec(
        id='vad_region_window_v1',
        label='Pure VAD Region v1 (8s trailing interim window)',
        description='Commits utterances strictly on VAD silence (45s safety cap); decodes only the trailing 8s for interim and full region on final.',
        supported_backends=('qwen3_asr',),
        max_segment_sec=45,
    ),
    lambda decode, emit, cfg: VadRegionSegmenter(
        decode,
        emit,
        silence_frames=cfg.silence_frames,
        interviewer_silence_frames=cfg.interviewer_silence_frames,
        interim_frames=cfg.interim_frames,
        cap_frames=max(cfg.cap_frames, 45 * SAMPLE_RATE),
        rms_threshold=cfg.rms_threshold,
        vad=cfg.vad,
        interim_window_frames=8 * SAMPLE_RATE,
    ),
)
