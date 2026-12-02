import base64
import io
import json
import struct

import pytest

from cheetsheet.stt_engine import MAX_CHUNK, VAD_WINDOW, Segmenter
from cheetsheet.stt_worker import run_worker


def pcm(sample, frames):
    return struct.pack("<h", sample) * frames


def decode(samples):
    return ",".join(str(item[0]) for item in struct.iter_unpack("<h", samples))


def test_flush_splits_audio_and_does_not_replay():
    events = []
    engine = Segmenter(decode, events.append, min_frames=1, interim_frames=3)
    engine.audio("i", 8, pcm(800, 2) + pcm(900, 2))
    engine.audio("u", 9, pcm(700, 1))
    engine.flush(10, 1)
    assert [(e["type"], e.get("speaker"), e.get("text")) for e in events] == [
        ("interim", "i", "800,800,900,900"), ("final", "i", "800,800"),
        ("final", "u", "700"), ("flushed", None, None),
    ]
    assert events[1]["end_frame"] == events[2]["end_frame"] == 10
    assert events[-1]["request_id"] == 1

    events.clear()
    engine.flush(10, 2)
    engine.audio("i", 12, pcm(600, 1))
    engine.flush(13, 3)
    assert [e["text"] for e in events if e["type"] == "final"] == ["900,900,600"]
    assert [e["start_frame"] for e in events if e["type"] == "final"] == [10]


def test_silence_finalizes_once_and_only_voiced_track_decodes():
    events = []
    calls = []

    def recognition(samples):
        calls.append(samples)
        return "終わり"

    engine = Segmenter(recognition, events.append, min_frames=1, silence_frames=2, interim_frames=3)
    engine.audio("u", 0, pcm(0, 6))
    engine.audio("i", 0, pcm(600, 3))
    engine.audio("i", 3, pcm(0, 2))
    engine.audio("i", 5, pcm(0, 2))
    engine.flush(7, 1)
    assert len(calls) == 2
    assert [e["type"] for e in events] == ["interim", "final", "flushed"]
    assert events[1]["speaker"] == "i" and events[1]["end_frame"] == 5


def test_protocol_outputs_machine_events_and_does_not_flush_invalid_input(capsys):
    def make_decoder():
        print("setup diagnostic")
        return lambda audio: "質問の末尾"

    def command(frame):
        return {"type": "audio", "speaker": "i", "start_frame": frame,
                "pcm": base64.b64encode(pcm(600, MAX_CHUNK)).decode()}

    cmds = [command(0), {"type": "flush", "end_frame": MAX_CHUNK, "request_id": 5},
            command(1), {"type": "flush", "end_frame": 2 * MAX_CHUNK, "request_id": 6}]
    out = io.StringIO()
    assert run_worker(make_decoder, io.StringIO("\n".join(map(json.dumps, cmds))), out) == 1
    events = list(map(json.loads, out.getvalue().splitlines()))
    assert [event["type"] for event in events] == ["ready", "final", "flushed", "error"]
    assert events[1]["text"] == "質問の末尾"
    assert events[2]["request_id"] == 5
    assert "setup diagnostic" in capsys.readouterr().err


def test_setup_error_is_reported_without_ready(tmp_path):
    from cheetsheet.stt_worker import load_kotoba

    out = io.StringIO()
    assert run_worker(lambda: load_kotoba(tmp_path), io.StringIO(), out) == 1
    assert json.loads(out.getvalue())["code"] == "setup"


def test_vad_uses_fixed_windows_and_flushes_partial_audio_without_future_samples():
    events = []
    calls = []

    def vad(speaker, samples):
        assert len(samples) == VAD_WINDOW * 2
        calls.append(speaker)
        return samples.startswith(pcm(7, 1))

    decoded = []
    engine = Segmenter(lambda data: decoded.append(data) or 'ごめん', events.append, min_frames=1, vad=vad)
    engine.audio('i', 0, pcm(99, 100))
    engine.audio('u', 0, pcm(99, VAD_WINDOW * 3))
    engine.audio('i', 100, pcm(99, VAD_WINDOW - 100))
    engine.audio('i', VAD_WINDOW, pcm(7, VAD_WINDOW * 2 + 100) + pcm(42, 20))
    cutoff = VAD_WINDOW * 3 + 100
    engine.flush(cutoff, 3)
    assert calls.count('u') == 3
    assert decoded == [pcm(99, VAD_WINDOW) + pcm(7, VAD_WINDOW * 2 + 100)]
    assert [e['type'] for e in events] == ['final', 'flushed']
    assert events[0]['end_frame'] == cutoff and events[0]['text'] == 'ごめん'
    engine.flush(cutoff + 20, 4)
    assert len(decoded) == 1


def test_cannot_flush_behind_already_finalized_speech():
    engine = Segmenter(decode, lambda event: None, min_frames=1, cap_frames=2)
    engine.audio("u", 0, pcm(800, 2))
    with pytest.raises(ValueError, match="committed"):
        engine.flush(1, 1)


def test_skip_interim_under_backlog_preserves_final_output():
    events = []
    calls = []
    engine = Segmenter(
        lambda data: calls.append(len(data)) or f"n={len(data) // 2}",
        events.append,
        min_frames=2,
        silence_frames=2,
        interim_frames=3,
    )
    engine.should_skip_interim = lambda: True
    engine.audio("u", 0, pcm(600, 3))  # would emit interim, skipped
    engine.audio("u", 3, pcm(600, 3))  # would emit interim, skipped
    engine.audio("u", 6, pcm(0, 2))    # pause -> final must still run
    assert [e["type"] for e in events] == ["final"]
    assert events[0]["text"] == "n=8"
    assert len(calls) == 1


def test_model_dependent_segmenter_registry_and_compatibility():
    from cheetsheet.stt import (
        default_segmenter_for,
        is_segmenter_compatible,
        list_segmenters_for,
        resolve_segmenter_id,
    )

    assert is_segmenter_compatible('qwen3_asr', 'vad_region_v1') is True
    assert is_segmenter_compatible('qwen3_asr', 'vad_region_window_v1') is True
    assert is_segmenter_compatible('kotoba', 'vad_region_v1') is False
    assert is_segmenter_compatible('faster_whisper', 'vad_region_window_v1') is False
    assert is_segmenter_compatible('kotoba', 'soft_pause_6s_cap18_relax_v1') is True

    qwen_ids = [s.id for s in list_segmenters_for('qwen3_asr')]
    assert 'vad_region_v1' in qwen_ids and 'vad_region_window_v1' in qwen_ids
    assert default_segmenter_for('qwen3_asr') == 'vad_region_v1'
    assert qwen_ids[0] == 'vad_region_v1'

    kotoba_ids = [s.id for s in list_segmenters_for('kotoba')]
    assert 'vad_region_v1' not in kotoba_ids
    assert default_segmenter_for('kotoba') == 'soft_pause_6s_cap18_relax_v1'
    assert kotoba_ids[0] == 'soft_pause_6s_cap18_relax_v1'
    assert resolve_segmenter_id('qwen3_asr', 'auto') == 'vad_region_v1'
    assert resolve_segmenter_id('kotoba', 'auto') == 'soft_pause_6s_cap18_relax_v1'


def test_vad_region_v1_does_not_split_on_short_breath_pause():
    from cheetsheet.stt import SegmenterConfig, build_segmenter
    from cheetsheet.stt_engine import SAMPLE_RATE

    events = []
    decode_lens = []
    seg = build_segmenter(
        'vad_region_v1',
        lambda data: decode_lens.append(len(data) // 2) or f'frames={len(data) // 2}',
        events.append,
        SegmenterConfig(silence_frames=8800, interim_frames=19200, cap_frames=12 * SAMPLE_RATE),
    )
    # 7s of speech + 300ms breath pause (4800 frames < 8800) + 2s speech + 600ms final silence
    step = 1600  # 100ms (< MAX_CHUNK)
    cursor = 0
    for _ in range(70):
        seg.audio('u', cursor, pcm(800, step))
        cursor += step
    for _ in range(3):
        seg.audio('u', cursor, pcm(0, step))
        cursor += step
    for _ in range(20):
        seg.audio('u', cursor, pcm(800, step))
        cursor += step
    for _ in range(6):
        seg.audio('u', cursor, pcm(0, step))
        cursor += step

    finals = [e for e in events if e['type'] == 'final']
    assert len(finals) == 1
    assert finals[0]['reason'] == 'pause'
    assert finals[0]['pause'] is True
    assert finals[0]['end_frame'] == cursor


def test_vad_region_window_v1_uses_trailing_window_for_interim_and_full_audio_for_final():
    from cheetsheet.stt import SegmenterConfig, build_segmenter
    from cheetsheet.stt_engine import SAMPLE_RATE

    events = []
    decode_calls: list[int] = []
    seg = build_segmenter(
        'vad_region_window_v1',
        lambda data: decode_calls.append(len(data) // 2) or f'len={len(data) // 2}',
        events.append,
        SegmenterConfig(silence_frames=8800, interim_frames=SAMPLE_RATE, cap_frames=12 * SAMPLE_RATE),
    )
    # Feed 11s of continuous speech -> interims past 8s must decode only 8s window
    step = 1600  # 100ms
    cursor = 0
    for _ in range(110):
        seg.audio('u', cursor, pcm(800, step))
        cursor += step
    # Final silence triggers full-region decode (> 11s)
    for _ in range(6):
        seg.audio('u', cursor, pcm(0, step))
        cursor += step

    interims = [e for e in events if e['type'] == 'interim']
    finals = [e for e in events if e['type'] == 'final']
    assert len(finals) == 1
    assert any(e['text'] == f'len={8 * SAMPLE_RATE}' for e in interims)
    assert finals[0]['text'] == f'len={cursor}'


def test_flush_scoped_to_interviewer_preserves_in_progress_user_utterance():
    from cheetsheet.stt_engine import SAMPLE_RATE

    events = []
    seg = Segmenter(
        lambda pcm_bytes: f'len={len(pcm_bytes) // 2}',
        events.append,
        silence_frames=8800,
        interim_frames=0,
        cap_frames=16 * SAMPLE_RATE,
        rms_threshold=200,
    )
    step = 1600  # 100ms
    # Interviewer speaks 200ms, then user starts speaking 300ms while interviewer flush arrives
    seg.audio('i', 0, pcm(800, step))
    seg.audio('i', step, pcm(800, step))
    seg.audio('u', 0, pcm(0, step))
    seg.audio('u', step, pcm(800, step))
    seg.audio('u', 2 * step, pcm(800, step))
    seg.audio('u', 3 * step, pcm(800, step))

    # Scoped flush for ('i',) must finalize 'i' and emit 'flushed' WITHOUT cutting 'u'
    seg.handle({'type': 'flush', 'end_frame': 4 * step, 'request_id': 1, 'speakers': ['i']})
    finals_after_flush = [e for e in events if e['type'] == 'final']
    assert [e['speaker'] for e in finals_after_flush] == ['i']
    assert any(e['type'] == 'flushed' and e['request_id'] == 1 for e in events)

    # User continues speaking and then pauses -> emitted as ONE intact utterance
    seg.audio('u', 4 * step, pcm(800, step))
    for k in range(5, 11):
        seg.audio('u', k * step, pcm(0, step))
    user_finals = [e for e in events if e['type'] == 'final' and e['speaker'] == 'u']
    assert len(user_finals) == 1
    assert user_finals[0]['start_frame'] == step
