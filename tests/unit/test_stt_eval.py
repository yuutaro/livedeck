import json
from pathlib import Path
import struct
import wave

from cheetsheet.conversations import ConversationStore
from cheetsheet.stt_engine import SAMPLE_RATE
from cheetsheet.stt_eval import (
    STTChunk,
    compare_stt_reports,
    export_stt_conversation,
    format_stt_markdown,
    load_stt_report,
    read_wav_as_16k_pcm,
    run_stt_session_eval,
    save_stt_report,
    score_stt_events,
)
from cheetsheet.stt_worker import build_parser


def _write_wav(path: Path, samples: bytes, rate: int) -> None:
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples)


def test_read_wav_as_16k_pcm_resamples_24k_to_16k(tmp_path):
    rate = 24_000
    wav_path = tmp_path / 'sample.wav'
    pcm_24k = struct.pack('<h', 1200) * rate  # 1.0 sec at 24 kHz
    _write_wav(wav_path, pcm_24k, rate)

    pcm_16k = read_wav_as_16k_pcm(wav_path)
    assert len(pcm_16k) == SAMPLE_RATE * 2
    values = [v for (v,) in struct.iter_unpack('<h', pcm_16k)]
    assert all(abs(v - 1200) <= 1 for v in values)


def test_score_stt_events_computes_fragmentation_terms_and_hallucinations():
    timeline = {
        'workspace': 'niihama-beverage',
        'session_id': 'demo-session',
        'turns': [
            {
                'id': 't0001', 'speaker': 'i',
                'text': '新浜飲料を志望された理由と、待ち時間12分から7分の工夫を教えてください。',
                'backchannel': False, 'start_ns': 1_000_000_000, 'end_ns': 5_000_000_000, 'duration_ms': 4000,
            },
            {
                'id': 't0002', 'speaker': 'u',
                'text': 'はい、無糖飲料の案内POPを設置しました。',
                'backchannel': False, 'start_ns': 6_000_000_000, 'end_ns': 9_000_000_000, 'duration_ms': 3000,
            },
        ],
    }
    chunks = [
        # t0001 split into 2 chunks (1 forced cap cut + 1 pause trigger), with one proper noun error ("新浜" -> "新山")
        STTChunk(
            chunk_index=1, speaker='i', start_ns=1_000_000_000, end_ns=3_000_000_000, duration_ms=2000,
            text='新山飲料を志望された理由と、', pause=False, reason='cap', decode_ms=120,
        ),
        STTChunk(
            chunk_index=2, speaker='i', start_ns=3_100_000_000, end_ns=5_400_000_000, duration_ms=2300,
            text='待ち時間12分から7分の工夫を教えてください。', pause=True, reason='pause', decode_ms=140,
        ),
        # t0002 clean 1 chunk
        STTChunk(
            chunk_index=3, speaker='u', start_ns=6_000_000_000, end_ns=9_200_000_000, duration_ms=3200,
            text='はい、無糖飲料の案内POPを設置しました。', pause=True, reason='pause', decode_ms=100,
        ),
        # Silence hallucination far outside any turn
        STTChunk(
            chunk_index=4, speaker='i', start_ns=15_000_000_000, end_ns=16_000_000_000, duration_ms=1000,
            text='ご視聴ありがとうございました。', pause=True, reason='pause', decode_ms=80,
        ),
    ]
    report = score_stt_events(
        timeline,
        chunks,
        glossary=('新浜飲料', '無糖飲料', '案内POP'),
        backend='faster_whisper',
        device='cpu',
    )
    s = report.summary
    assert s.total_turns == 2
    assert s.total_final_chunks == 4
    assert s.fragmentation_ratio == 1.5
    assert s.mid_utterance_cut_count == 1
    assert s.mid_utterance_cut_rate == 0.5
    assert s.cap_cut_count == 1
    assert s.pause_trigger_count == 2  # chunk 2 + hallucination chunk 4 (both speaker 'i' pause=True)
    assert s.hallucination_count == 1
    assert report.turns[0].missed_terms == ['新浜飲料']
    assert report.turns[1].missed_terms == []
    assert s.term_recall is not None and 0.7 < s.term_recall < 0.9
    assert s.end_to_final_p50_ms is not None

    md = format_stt_markdown(report)
    assert 'Fragmentation Ratio' in md
    assert '新浜飲料' in md


def test_run_stt_session_eval_inprocess_and_export_session(tmp_path):
    audio_dir = tmp_path / 'audio'
    audio_dir.mkdir()
    rate = 24_000
    # 0.5s silence + 1.0s interviewer voiced (amp 2500) + 1.2s silence + 1.0s user voiced (amp 4500) + 1.0s silence
    sil = lambda sec: struct.pack('<h', 0) * int(rate * sec)
    tone = lambda sec, amp: struct.pack('<h', amp) * int(rate * sec)

    i_pcm = sil(0.5) + tone(1.0, 2500) + sil(3.2)
    u_pcm = sil(2.7) + tone(1.0, 4500) + sil(1.0)
    _write_wav(audio_dir / 'interviewer.wav', i_pcm, rate)
    _write_wav(audio_dir / 'applicant.wav', u_pcm, rate)
    timeline = {
        'version': 1,
        'workspace': 'test-ws',
        'session_id': '2027-04-15_demo',
        'sample_rate': rate,
        'turns': [
            {
                'id': 't0001', 'speaker': 'i', 'text': '自己紹介をお願いします。',
                'backchannel': False, 'start_ns': 500_000_000, 'end_ns': 1_500_000_000, 'duration_ms': 1000,
            },
            {
                'id': 't0002', 'speaker': 'u', 'text': '水野遥と申します。',
                'backchannel': False, 'start_ns': 2_700_000_000, 'end_ns': 3_700_000_000, 'duration_ms': 1000,
            },
        ],
    }
    (audio_dir / 'timeline.json').write_text(json.dumps(timeline, ensure_ascii=False), encoding='utf-8')

    def fake_decode(pcm_bytes: bytes) -> str:
        peak = max((abs(v) for (v,) in struct.iter_unpack('<h', pcm_bytes)), default=0)
        return '自己紹介をお願いします。' if peak < 3500 else '水野遥と申します。'

    report = run_stt_session_eval(
        audio_dir,
        backend='kotoba',
        device='cpu',
        vad='rms',
        silence_ms=400,
        interviewer_silence_ms=600,
        decoder=fake_decode,
    )
    assert report.summary.cer == 0.0
    assert report.summary.total_turns == 2
    assert report.summary.fragmentation_ratio == 1.0
    assert report.summary.hallucination_count == 0

    out_json = save_stt_report(report, tmp_path / 'report.json')
    reloaded = load_stt_report(out_json)
    assert reloaded.summary == report.summary
    diff = compare_stt_reports(reloaded, report)
    assert diff['cer'][2] == 0.0

    ws_dir = tmp_path / 'ws'
    ws_dir.mkdir()
    exported_id = export_stt_conversation(report, ws_dir)
    conv = ConversationStore(ws_dir).load(exported_id)
    assert [t.text for t in conv.turns] == ['自己紹介をお願いします。', '水野遥と申します。']


def test_stt_worker_parser_supports_cpu_and_pluggable_backends():
    args = build_parser().parse_args([
        '--backend', 'faster_whisper',
        '--segmenter', 'soft_pause_v1',
        '--device', 'cpu',
        '--model', 'small',
        '--vad', 'rms',
        '--interviewer-silence-ms', '1200',
        '--cap-sec', '18',
    ])
    assert args.backend == 'faster_whisper'
    assert args.segmenter == 'soft_pause_v1'
    assert args.device == 'cpu'
    assert args.model == 'small'
    assert args.vad == 'rms'
    assert args.interviewer_silence_ms == 1200
    assert args.cap_sec == 18.0


def test_pluggable_stt_segmenters_and_asr_registries():
    from cheetsheet.stt import (
        SegmenterConfig,
        build_segmenter,
        list_asr_backends,
        list_segmenters,
    )

    seg_ids = {spec.id for spec in list_segmenters()}
    assert {'fixed_cap_v1', 'soft_pause_v1', 'overlap_cap_v1'} <= seg_ids
    asr_ids = {spec.id for spec in list_asr_backends()}
    assert {'kotoba', 'faster_whisper', 'openai_api'} <= asr_ids

    # Verify soft_pause_v1 splits on resumed speech after a breath pause past soft_cap_frames
    # AND still preserves final pause=True at the end of the utterance.
    events = []
    cfg = SegmenterConfig(
        silence_frames=14_400,
        interviewer_silence_frames=14_400,  # 900 ms
        interim_frames=0,
        cap_frames=24 * SAMPLE_RATE,
        soft_cap_frames=2 * SAMPLE_RATE,    # 2.0 s
        soft_pause_frames=4_800,            # 300 ms
    )
    seg = build_segmenter('soft_pause_v1', lambda _b: 'テスト発話', events.append, cfg)
    voiced = struct.pack('<h', 2000) * 3200  # 200 ms chunks
    silent = struct.pack('<h', 0) * 3200
    frame = 0
    for _ in range(11):  # 2.2s voiced (> soft_cap 2.0s)
        seg.audio('i', frame, voiced)
        frame += 3200
    for _ in range(2):   # 0.4s breath pause (>= 0.3s soft_pause, < 0.9s final pause)
        seg.audio('i', frame, silent)
        frame += 3200
    for _ in range(3):   # 0.6s resumed speech -> triggers soft_pause split on previous clause
        seg.audio('i', frame, voiced)
        frame += 3200
    for _ in range(5):   # 1.0s final silence -> triggers pause=True
        seg.audio('i', frame, silent)
        frame += 3200
    finals = [e for e in events if e['type'] == 'final']
    assert len(finals) == 2
    assert finals[0]['reason'] == 'soft_pause' and finals[0]['pause'] is False
    assert finals[1]['reason'] == 'pause' and finals[1]['pause'] is True
