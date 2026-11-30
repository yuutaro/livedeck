"""Built-in interchangeable STT segmenter strategies."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from ..stt_engine import BYTES_PER_FRAME, Event, SAMPLE_RATE, Segmenter, _Track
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


register_segmenter(
    SegmenterSpec(
        id='fixed_cap_v1',
        label='固定上限 v1 (旧ベースライン)',
        description='無音しきい値（面接官 900ms / 応募者 550ms）と固定秒数キャップで切断する旧セグメンタ。',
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
        label='息継ぎソフト分割 v1 (Soft Pause)',
        description='一定秒数超過後に短い無音（約280msの息継ぎ）を探して自然な切れ目で分割し、文途中ブツ切りを抑える。',
    ),
    _build_soft_pause,
)

register_segmenter(
    SegmenterSpec(
        id='soft_pause_6s_v1',
        label='息継ぎソフト分割 v1 (6秒から探索)',
        description='soft_pause_v1 と同じ短い無音分割を、発話の蓄積6秒から試す比較用設定。',
    ),
    lambda decode, emit, cfg: _build_soft_pause(
        decode, emit, replace(cfg, soft_cap_frames=6 * SAMPLE_RATE),
    ),
)

register_segmenter(
    SegmenterSpec(
        id='soft_pause_6s_cap18_v1',
        label='息継ぎソフト分割 v1 (6秒から探索 / 18秒上限)',
        description='6秒版の短い無音分割は維持し、強制分割の既定上限を18秒にした比較用設定。',
    ),
    lambda decode, emit, cfg: _build_soft_pause(
        decode, emit, replace(cfg, soft_cap_frames=6 * SAMPLE_RATE), minimum_cap_sec=18,
    ),
)

register_segmenter(
    SegmenterSpec(
        id='soft_pause_6s_cap18_relax_v1',
        label='息継ぎソフト分割 v1 (長尺時のみ短い間を許容・既定)',
        description='6秒・18秒上限版を基に、バッファ16秒以降だけ192msの短い無音を区切り候補にする既定セグメンタ。',
    ),
    lambda decode, emit, cfg: _build_soft_pause(
        decode, emit, replace(cfg, soft_cap_frames=6 * SAMPLE_RATE), minimum_cap_sec=18,
        long_pause_rule=(16 * SAMPLE_RATE, 3072),
    ),
)

register_segmenter(
    SegmenterSpec(
        id='overlap_cap_v1',
        label='境界オーバーラップ v1 (Overlap Cap)',
        description='強制上限切断時に末尾 0.6 秒を次チャンクへ重ねて引き継ぎ、境界での単語欠損を軽減する。',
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
