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
    assert {'kotoba', 'faster_whisper', 'qwen3_asr', 'openai_api'} <= asr_ids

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


def test_soft_pause_6s_changes_only_when_short_pause_splitting_starts():
    from cheetsheet.stt import SegmenterConfig, build_segmenter

    cfg = SegmenterConfig(interim_frames=0, cap_frames=12 * SAMPLE_RATE)
    voiced = struct.pack('<h', 2000) * 3200
    silent = b'\x00\x00' * 3200
    # A 6.4 s utterance, a 400 ms gap, another 600 ms of voice, and end silence.
    packets = [voiced] * 32 + [silent] * 2 + [voiced] * 3 + [silent] * 5
    for sid, expected in (
        ('soft_pause_v1', [('pause', True)]),
        ('soft_pause_6s_v1', [('soft_pause', False), ('pause', True)]),
    ):
        events = []
        seg = build_segmenter(sid, lambda _pcm: '発話', events.append, cfg)
        assert seg.cap_frames == 24 * SAMPLE_RATE
        assert seg.soft_pause_frames == cfg.soft_pause_frames
        for index, pcm in enumerate(packets):
            seg.audio('i', index * 3200, pcm)
        finals = [evt for evt in events if evt['type'] == 'final']
        assert [(evt['reason'], evt['pause']) for evt in finals] == expected
        assert finals[0]['start_frame'] == 0
        if sid == 'soft_pause_6s_v1':
            assert finals[0]['end_frame'] == finals[1]['start_frame'] == 34 * 3200


def test_soft_pause_6s_cap18_preserves_soft_boundary_and_limits_continuous_audio():
    from cheetsheet.stt import SegmenterConfig, build_segmenter

    cfg = SegmenterConfig(interim_frames=0)
    voiced = struct.pack('<h', 2000) * 3200
    silent = b'\x00\x00' * 3200
    cases = (
        ([voiced] * 32 + [silent] * 2 + [voiced], 'soft_pause', 34 * 3200),
        ([voiced] * 121, 'cap', None),
    )
    for sid, cap_sec in [('soft_pause_6s_v1', 24), ('soft_pause_6s_cap18_v1', 18)]:
        for packets, reason, end in cases:
            events = []
            seg = build_segmenter(sid, lambda _pcm: '発話', events.append, cfg)
            assert seg.cap_frames == cap_sec * SAMPLE_RATE
            for index, pcm in enumerate(packets):
                seg.audio('i', index * 3200, pcm)
            finals = [evt for evt in events if evt['type'] == 'final']
            assert [(evt['reason'], evt['end_frame']) for evt in finals] == [
                (reason, end if end is not None else cap_sec * SAMPLE_RATE),
            ]


def test_soft_pause_relaxes_short_gap_only_with_long_buffer():
    from cheetsheet.stt import SegmenterConfig, build_segmenter

    cfg = SegmenterConfig(interim_frames=0, cap_frames=19 * SAMPLE_RATE + SAMPLE_RATE // 2)
    voiced = struct.pack('<h', 2000) * 3200
    silent = b'\x00\x00' * 3200
    for sid, lead_packets, soft_split in (
        ('soft_pause_6s_cap18_relax_v1', 85, True),
        ('soft_pause_6s_cap18_relax_v1', 50, False),
        ('soft_pause_6s_cap18_v1', 85, False),
    ):
        events = []
        seg = build_segmenter(sid, lambda _pcm: '発話', events.append, cfg)
        assert seg.cap_frames == cfg.cap_frames
        packets = [voiced] * lead_packets + [silent, voiced] + [silent] * 5
        for index, pcm in enumerate(packets):
            seg.audio('i', index * 3200, pcm)
        finals = [evt for evt in events if evt['type'] == 'final']
        assert [evt['reason'] for evt in finals] == (['soft_pause', 'pause'] if soft_split else ['pause'])
        if soft_split:
            assert finals[0]['end_frame'] == finals[1]['start_frame'] == (lead_packets + 1) * 3200


def _make_sample_report(
    *,
    workspace: str = 'niihama-beverage',
    session_id: str = '2027-04-15_05-30-00-main1-live',
    backend: str = 'faster_whisper',
    model: str = 'models/kotoba-whisper-v2.0-faster',
    segmenter: str = 'fixed_cap_v1',
    vad: str = 'rms',
    device: str = 'cpu',
    cer_error: bool = True,
    initial_prompt: str = '',
):
    timeline = {
        'workspace': workspace,
        'session_id': session_id,
        'turns': [
            {
                'id': 't0001', 'speaker': 'i', 'text': '新浜飲料を志望した理由を教えてください。',
                'backchannel': False, 'start_ns': 1_000_000_000, 'end_ns': 4_000_000_000, 'duration_ms': 3000,
            },
        ],
    }
    chunks = [
        STTChunk(
            chunk_index=1, speaker='i', start_ns=1_000_000_000, end_ns=4_100_000_000, duration_ms=3100,
            text='新山飲料を志望した理由を教えてください。' if cer_error else '新浜飲料を志望した理由を教えてください。',
            pause=True, reason='pause', decode_ms=200,
        ),
    ]
    return score_stt_events(
        timeline,
        chunks,
        glossary=('新浜飲料',),
        backend=backend,
        segmenter=segmenter,
        device=device,
        model=model,
        vad=vad,
        initial_prompt=initial_prompt,
    )


def test_stt_results_hash_determinism_and_model_normalization():
    from cheetsheet.stt_results import (
        normalize_model_name,
        record_from_report,
    )

    assert normalize_model_name('models/kotoba-whisper-v2.0-faster') == 'kotoba-whisper-v2.0-faster'
    assert normalize_model_name('kotoba-tech/kotoba-whisper-v2.0-faster') == 'kotoba-whisper-v2.0-faster'
    assert normalize_model_name('', backend='faster_whisper') == 'kotoba-whisper-v2.0-faster'

    r1 = record_from_report(
        _make_sample_report(model='models/kotoba-whisper-v2.0-faster', cer_error=True),
        situation='new_grad_sales',
        runner='alice',
        host='laptop-a',
        git_sha='1111111',
    )
    r2 = record_from_report(
        _make_sample_report(model='kotoba-tech/kotoba-whisper-v2.0-faster', cer_error=False),
        situation='renamed_situation',
        runner='bob',
        host='desktop-b',
        git_sha='2222222',
    )
    assert len(r1.record_id) == 8
    assert r1.record_id == r2.record_id
    assert r1.system.model == 'kotoba-whisper-v2.0-faster'

    r_diff_seg = record_from_report(
        _make_sample_report(segmenter='soft_pause_v1'),
        runner='alice',
        host='laptop-a',
    )
    r_diff_dev = record_from_report(
        _make_sample_report(device='cuda'),
        runner='alice',
        host='laptop-a',
    )
    r_diff_prompt = record_from_report(
        _make_sample_report(initial_prompt='新浜飲料, 生協購買'),
        prompt_strategy='workspace_glossary',
        runner='alice',
        host='laptop-a',
    )
    assert len({r1.record_id, r_diff_seg.record_id, r_diff_dev.record_id, r_diff_prompt.record_id}) == 4
    assert r_diff_prompt.system.initial_prompt_sha256 != ''


def test_stt_results_default_runner_uses_git_config_user_name(tmp_path, monkeypatch):
    import subprocess
    from cheetsheet.stt_results import default_runner

    subprocess.run(['git', 'init'], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(['git', 'config', 'user.name', 'Git Eval User'], cwd=tmp_path, check=True, capture_output=True)
    assert default_runner(tmp_path) == 'Git Eval User'

    # Fallback to OS user when git config fails
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: (_ for _ in ()).throw(OSError('no git')))
    assert default_runner(tmp_path) != ''


def test_stt_results_upsert_and_cross_session_leaderboard(tmp_path):
    from datetime import datetime, timedelta, timezone
    from cheetsheet.stt_results import (
        aggregate_stt_leaderboard,
        format_stt_leaderboard_markdown,
        load_all_stt_scores,
        upsert_stt_score,
    )

    results_dir = tmp_path / 'results'
    t0 = datetime(2026, 11, 26, 6, 0, tzinfo=timezone.utc)

    # Same condition re-run overwrites single <hash>.json
    rec1, path1 = upsert_stt_score(
        _make_sample_report(session_id='s1', segmenter='fixed_cap_v1', cer_error=True),
        results_dir,
        situation='new_grad_sales',
        runner='alice',
        host='laptop',
        updated_at=t0,
    )
    rec1_upd, path1_upd = upsert_stt_score(
        _make_sample_report(session_id='s1', segmenter='fixed_cap_v1', cer_error=False),
        results_dir,
        situation='new_grad_sales',
        runner='bob',
        host='desktop',
        updated_at=t0 + timedelta(minutes=5),
    )
    assert path1 == path1_upd
    assert rec1.record_id == rec1_upd.record_id
    assert len(list(results_dir.glob('*.json'))) == 1
    assert load_all_stt_scores(results_dir)[0].runner == 'bob'
    assert load_all_stt_scores(results_dir)[0].summary.cer == 0.0

    # Add second session for fixed_cap_v1 and first session only for soft_pause_v1
    upsert_stt_score(
        _make_sample_report(workspace='other-co', session_id='s2', segmenter='fixed_cap_v1', cer_error=True),
        results_dir,
        situation='mid_career_eng',
        runner='bob',
        host='desktop',
        updated_at=t0 + timedelta(minutes=10),
    )
    upsert_stt_score(
        _make_sample_report(session_id='s1', segmenter='soft_pause_v1', cer_error=True),
        results_dir,
        situation='new_grad_sales',
        runner='alice',
        host='laptop',
        updated_at=t0 + timedelta(minutes=15),
    )

    records = load_all_stt_scores(results_dir)
    assert len(records) == 3

    rows = aggregate_stt_leaderboard(records, common_sessions_only=False)
    assert len(rows) == 2
    by_seg = {row.system.segmenter: row for row in rows}
    assert by_seg['fixed_cap_v1'].session_count == 2
    assert by_seg['fixed_cap_v1'].total_sessions == 2
    assert set(by_seg['fixed_cap_v1'].by_situation) == {'new_grad_sales', 'mid_career_eng'}
    assert by_seg['soft_pause_v1'].session_count == 1
    assert by_seg['soft_pause_v1'].total_sessions == 2

    common_rows = aggregate_stt_leaderboard(records, common_sessions_only=True)
    assert len(common_rows) == 2
    assert all(row.session_count == 1 and row.total_sessions == 1 for row in common_rows)

    md = format_stt_leaderboard_markdown(records)
    assert 'STT リーダーボード' in md
    assert 'fixed_cap_v1' in md
    assert 'soft_pause_v1' in md
    assert 'シチュエーション別内訳' in md
    assert 'mid_career_eng' in md


def test_eval_stt_session_cli_import_report_and_leaderboard(tmp_path, capsys):
    import importlib.util

    runner_path = Path(__file__).resolve().parents[2] / 'eval' / 'runners' / 'eval_stt_session.py'
    spec = importlib.util.spec_from_file_location('eval_stt_session_mod', runner_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    detail_path = save_stt_report(_make_sample_report(), tmp_path / 'detail.json')
    results_dir = tmp_path / 'results'

    rc = mod.main([
        '--import-report', str(detail_path),
        '--results-dir', str(results_dir),
        '--situation', 'new_grad_sales',
        '--runner', 'cli-tester',
        '--host', 'test-host',
        '--leaderboard',
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert 'STT リーダーボード' in out
    assert 'cli-tester / test-host' in out
    assert len(list(results_dir.glob('*.json'))) == 1

    rc2 = mod.main(['--leaderboard', '--results-dir', str(results_dir)])
    assert rc2 == 0
    assert 'new_grad_sales' in capsys.readouterr().out


def test_score_stt_events_computes_trigger_recall_and_spurious_pauses(tmp_path):
    from cheetsheet.stt_eval import load_expected_trigger_turns

    ws_dir = tmp_path / 'ws'
    ws_dir.mkdir()
    (ws_dir / 'dialogue_checkpoints.json').write_text(
        json.dumps({
            'version': 1,
            'session_id': 'trig-demo',
            'checkpoints': [
                {'turn_id': 't0001', 'expected_action': 'wait'},
                {'turn_id': 't0002', 'expected_action': 'shift', 'expected_intents': ['motivation']},
                {'turn_id': 't0003', 'expected_action': 'continue', 'expected_intents': ['logistics']},
                {'turn_id': 't0004', 'expected_action': 'wait'},
                {'turn_id': 't0005', 'expected_action': 'continue', 'expected_intents': ['no_action']},
            ],
        }, ensure_ascii=False),
        encoding='utf-8',
    )
    expected = load_expected_trigger_turns(ws_dir, 'trig-demo')
    assert expected == {'t0002', 't0003'}
    assert load_expected_trigger_turns(ws_dir, 'other-session') is None

    timeline = {
        'workspace': 'ws',
        'session_id': 'trig-demo',
        'turns': [
            # t0001: wait (non-backchannel) -> pause=True counts as spurious
            {'id': 't0001', 'speaker': 'i', 'text': '前置きです。', 'backchannel': False, 'start_ns': 0, 'end_ns': 1_000_000_000, 'duration_ms': 1000},
            # t0002: expected trigger -> pause=True (HIT)
            {'id': 't0002', 'speaker': 'i', 'text': '志望理由を教えてください。', 'backchannel': False, 'start_ns': 2_000_000_000, 'end_ns': 4_000_000_000, 'duration_ms': 2000},
            # t0003: expected trigger -> cap cut only, no pause=True (MISS)
            {'id': 't0003', 'speaker': 'i', 'text': '転勤についてどう思いますか。', 'backchannel': False, 'start_ns': 5_000_000_000, 'end_ns': 7_000_000_000, 'duration_ms': 2000},
            # t0004: wait (backchannel) -> pause=True is ignored by Layer 0, not counted as spurious
            {'id': 't0004', 'speaker': 'i', 'text': 'はい。', 'backchannel': True, 'start_ns': 8_000_000_000, 'end_ns': 8_500_000_000, 'duration_ms': 500},
        ],
    }
    chunks = [
        STTChunk(chunk_index=1, speaker='i', start_ns=0, end_ns=1_100_000_000, duration_ms=1100, text='前置きです。', pause=True, reason='pause'),
        STTChunk(chunk_index=2, speaker='i', start_ns=2_000_000_000, end_ns=4_100_000_000, duration_ms=2100, text='志望理由を教えてください。', pause=True, reason='pause'),
        STTChunk(chunk_index=3, speaker='i', start_ns=5_000_000_000, end_ns=7_000_000_000, duration_ms=2000, text='転勤についてどう思いますか。', pause=False, reason='cap'),
        STTChunk(chunk_index=4, speaker='i', start_ns=8_000_000_000, end_ns=8_500_000_000, duration_ms=500, text='はい。', pause=True, reason='pause'),
    ]
    report = score_stt_events(timeline, chunks, expected_trigger_turns=expected)
    s = report.summary
    assert s.expected_trigger_count == 2
    assert s.trigger_hit_count == 1
    assert s.trigger_miss_count == 1
    assert s.trigger_recall == 0.5
    assert s.spurious_pause_count == 1
    assert report.turns[1].trigger_hit is True
    assert report.turns[2].trigger_hit is False
    assert report.turns[2].has_issue is True
    assert 'TRIGGER_MISS' in format_stt_markdown(report)


def test_save_stt_leaderboard_chart_renders_png(tmp_path):
    from cheetsheet.stt_charts import save_stt_leaderboard_chart
    from cheetsheet.stt_results import load_all_stt_scores, upsert_stt_score

    results_dir = tmp_path / 'results'
    upsert_stt_score(_make_sample_report(segmenter='fixed_cap_v1', cer_error=True), results_dir, situation='new_grad_sales')
    upsert_stt_score(_make_sample_report(segmenter='soft_pause_v1', cer_error=False), results_dir, situation='new_grad_sales')
    records = load_all_stt_scores(results_dir)

    out_png = save_stt_leaderboard_chart(records, tmp_path / 'chart.png')
    assert out_png.is_file()
    assert out_png.stat().st_size > 5_000


def test_qwen3_asr_helpers_and_model_resolution(tmp_path):
    from cheetsheet.stt import ASRConfig
    from cheetsheet.stt.backends import _resolve_qwen3_model_id
    from cheetsheet.stt_worker import _resolve_qwen3_language

    assert _resolve_qwen3_language('ja') == 'Japanese'
    assert _resolve_qwen3_language('en') == 'English'
    assert _resolve_qwen3_language('Japanese') == 'Japanese'
    assert _resolve_qwen3_language('auto') is None
    assert _resolve_qwen3_language('') is None

    local_dir = tmp_path / 'Qwen3-ASR-0.6B'
    local_dir.mkdir()
    assert _resolve_qwen3_model_id(ASRConfig(model=str(local_dir))) == str(local_dir.resolve())
    assert _resolve_qwen3_model_id(ASRConfig(model_dir=local_dir)) == str(local_dir.resolve())

    kotoba_dir = tmp_path / 'kotoba-whisper-v2.0'
    kotoba_dir.mkdir()
    resolved = _resolve_qwen3_model_id(ASRConfig(model_dir=kotoba_dir))
    assert 'kotoba' not in resolved.lower()
    assert 'qwen3-asr' in resolved.lower()


def test_normalize_kanji_numerals_and_term_aliases(tmp_path):
    from cheetsheet.stt_eval import load_workspace_term_aliases, normalize_stt_text

    assert normalize_stt_text('十二分から七分') == normalize_stt_text('12分から7分')
    assert normalize_stt_text('百十八件・二ヶ月・四年') == normalize_stt_text('118件・2か月・4年')
    # Ordinary idioms without counters remain untouched
    assert '一通り' in normalize_stt_text('一通りお伺いできました')
    assert '一貫' in normalize_stt_text('一貫して見ている')

    ws = tmp_path / 'ws'
    ws.mkdir()
    (ws / 'glossary.json').write_text(
        json.dumps({'version': 1, 'entries': [{'term': '澄み茶', 'aliases': ['すみちゃ']}]}),
        encoding='utf-8',
    )
    (ws / 'tts_pronunciation.json').write_text(
        json.dumps({'version': 1, 'replacements': {'PB': 'プライベートブランド', '新浜飲料': 'にいはま飲料'}}),
        encoding='utf-8',
    )
    aliases = load_workspace_term_aliases(ws)
    assert aliases['澄み茶'] == ('すみちゃ',)
    assert aliases['PB'] == ('プライベートブランド',)
    assert '新浜飲料' not in aliases

    timeline = {
        'workspace': 'ws',
        'session_id': 's1',
        'turns': [{
            'id': 't1',
            'speaker': 'u',
            'text': '新浜飲料のPB商品と12分の件で2ヶ月取り組みました。',
            'start_ns': 0,
            'end_ns': 2_000_000_000,
        }],
    }
    chunks = [
        STTChunk(
            chunk_index=1,
            speaker='u',
            start_ns=0,
            end_ns=2_000_000_000,
            duration_ms=2000,
            text='新浜飲料のプライベートブランド商品と十二分の件で二か月取り組みました。',
            pause=True,
            reason='pause',
        )
    ]
    report = score_stt_events(timeline, chunks, glossary=('新浜飲料', 'PB'), term_aliases=aliases)
    s = report.summary
    assert s.proper_noun_total == 2 and s.proper_noun_hits == 2 and s.proper_noun_recall == 1.0
    assert s.numeric_total == 2 and s.numeric_hits == 2 and s.numeric_recall == 1.0
    assert s.term_recall == 1.0
    assert report.turns[0].missed_terms == []


def test_filter_prompt_echo_drops_glossary_leaks_but_preserves_real_speech():
    from cheetsheet.stt_worker import _filter_prompt_echo

    prompt = (
        '新浜飲料、新浜飲料株式会社、峰川ビバレッジ、水野遥、新浜国立大学、'
        '澄み茶、浜むぎ茶、健茶プラス、PB、NB、POP、POS'
    )
    # 1. Exact prompt echo
    assert _filter_prompt_echo(prompt, prompt) == ''
    # 2. Partial contiguous copy of prompt (>= 12 chars)
    assert _filter_prompt_echo('新浜飲料、新浜飲料株式会社、峰川ビバレッジ、水野遥', prompt) == ''
    # 3. Shuffled/reordered glossary enumeration (>= 4 terms, mostly glossary + separators)
    assert _filter_prompt_echo('澄み茶、健茶プラス、PB、POP、新浜飲料。', prompt) == ''
    # 4. Real interview speech mentioning multiple glossary terms MUST be preserved
    real = '新浜国立大学の水野遥と申します。新浜飲料の澄み茶とPB商品のPOP提案に関心があります。'
    assert _filter_prompt_echo(real, prompt) == real
    # 5. Short normal utterance mentioning a single glossary term MUST be preserved
    assert _filter_prompt_echo('新浜飲料です。', prompt) == '新浜飲料です。'
