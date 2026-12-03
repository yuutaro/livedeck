"""Tests for #70 (STT smoke test) and #71 (sample workspace catalog, demo audio download & playback)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import threading
import wave
import zipfile

from cheetsheet.audio_playback import MonitorAudioPlayer
from cheetsheet.sample_catalog import (
    default_sample_for_language,
    download_demo_audio_sync,
    get_sample_workspace,
    import_sample_workspace,
    resolve_demo_audio,
)
from cheetsheet.stt_runtime import stt_test_audio_path
from cheetsheet.stt_worker import run_smoke_test
from cheetsheet.workspace import Workspace


def _make_dummy_wav_bytes(frames: int = 1600) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b'\x00\x00' * frames)
    return buf.getvalue()


def test_stt_test_audio_assets_and_smoke_test():
    ja_wav = stt_test_audio_path('ja')
    en_wav = stt_test_audio_path('en')
    auto_ja = stt_test_audio_path('auto', fallback_lang='ja')
    auto_en = stt_test_audio_path('auto', fallback_lang='en')

    assert ja_wav.is_file() and ja_wav.name == 'stt_test_ja.wav'
    assert en_wav.is_file() and en_wav.name == 'stt_test_en.wav'
    assert auto_ja == ja_wav
    assert auto_en == en_wav

    out = io.StringIO()
    rc = run_smoke_test(
        lambda: (lambda pcm: f'decoded:{len(pcm)}'),
        ja_wav,
        out,
        backend='qwen3_asr',
        model='Qwen3-ASR-0.6B',
    )
    assert rc == 0
    payload = json.loads(out.getvalue().strip())
    assert payload['ok'] is True
    assert payload['text'].startswith('decoded:')
    assert payload['model_load_ms'] >= 0
    assert payload['decode_ms'] >= 0


def test_import_sample_workspaces_ja_and_en(tmp_path: Path):
    assert default_sample_for_language('ja').sample_id == 'niihama-beverage-ja'
    assert default_sample_for_language('en').sample_id == 'niihama-beverage-en'

    for sid in ('niihama-beverage-ja', 'niihama-beverage-en'):
        dest = import_sample_workspace(sid, tmp_path)
        assert dest.is_dir()
        ws = Workspace(dest)
        cfg = ws.config()
        assert cfg.sample_id == sid
        assert get_sample_workspace(cfg.sample_id) is not None
        # Sample sessions JSON should be included, WAVs excluded
        assert (dest / 'sessions' / '2027-04-15_05-30-00-quick' / 'session.json').is_file()
        assert not list(dest.rglob('*.wav'))


def test_download_and_resolve_demo_audio(tmp_path: Path):
    zip_buf = io.BytesIO()
    wav_bytes = _make_dummy_wav_bytes()
    with zipfile.ZipFile(zip_buf, 'w') as zf:
        zf.writestr('quick/interviewer.wav', wav_bytes)
        zf.writestr('quick/applicant.wav', wav_bytes)
        zf.writestr('quick/mixed.wav', wav_bytes)
    archive = zip_buf.getvalue()

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header('Content-Type', 'application/zip')
            self.send_header('Content-Length', str(len(archive)))
            self.end_headers()
            self.wfile.write(archive)

        def log_message(self, format, *args):
            return

    server = HTTPServer(('127.0.0.1', 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        progress_events: list[tuple[int, int]] = []
        cache_root = tmp_path / 'cache'
        triplet = download_demo_audio_sync(
            'niihama-beverage-ja',
            'quick',
            url_override=f'http://127.0.0.1:{port}/niihama-beverage-ja-quick.zip',
            cache_root=cache_root,
            progress_cb=lambda d, t: progress_events.append((d, t)),
        )
        assert triplet[0].is_file() and triplet[1].is_file() and triplet[2] is not None and triplet[2].is_file()
        assert progress_events and progress_events[-1][0] == len(archive)

        resolved = resolve_demo_audio('niihama-beverage-ja', 'quick', cache_root=cache_root, root=tmp_path)
        assert resolved == triplet
    finally:
        server.shutdown()
        server.server_close()


def test_monitor_audio_player_mute_and_stop(qt_app, tmp_path: Path):
    player = MonitorAudioPlayer()
    assert not player.is_muted
    player.set_muted(True)
    assert player.is_muted
    player.stop()


def test_stt_smoke_test_worker_builds_command_and_emits_ok(qt_app, monkeypatch):
    from cheetsheet.stt_runtime import SttSmokeTestWorker

    seen_cmd: list[str] = []

    class _FakeProc:
        returncode = 0

        def communicate(self, timeout=None):
            return (
                json.dumps({'ok': True, 'text': 'こんにちは', 'model_load_ms': 100, 'decode_ms': 50}) + '\n',
                '',
            )

        def poll(self):
            return 0

    def _fake_popen(cmd, **kwargs):
        seen_cmd.extend(cmd)
        return _FakeProc()

    monkeypatch.setattr('cheetsheet.stt_runtime.subprocess.Popen', _fake_popen)
    worker = SttSmokeTestWorker(
        backend='qwen3_asr',
        local_model='qwen3-asr-0.6b',
        language='ja',
        fallback_lang='ja',
    )
    results: list[dict] = []
    errors: list[tuple[str, str]] = []
    worker.finished_ok.connect(lambda p: results.append(p))
    worker.failed.connect(lambda e, log: errors.append((e, log)))
    worker.run()
    assert not errors
    assert len(results) == 1
    assert results[0]['text'] == 'こんにちは'
    assert '--smoke-test' in seen_cmd


def test_strip_qwen3_header_groups_removes_auto_language_tag():
    from cheetsheet.stt_worker import _strip_qwen3_header_groups

    groups = [
        ('language', 0.99),
        (' Japanese', 0.98),
        ('<asr_text>', 0.99),
        ('本日は', 0.91),
        ('よろしく', 0.85),
    ]
    trimmed = _strip_qwen3_header_groups(groups)
    assert ''.join(t for t, _ in trimmed) == '本日はよろしく'
    assert trimmed[0] == ('本日は', 0.91)

    # Also handles header split across token boundary with trailing text
    groups2 = [('language English<asr_text>Thank you', 0.95)]
    trimmed2 = _strip_qwen3_header_groups(groups2)
    assert trimmed2 == [('Thank you', 0.95)]


def test_save_dialogue_overwrites_fixed_sample_session_id(tmp_path: Path):
    from datetime import datetime, timezone
    from cheetsheet.conversations import ConversationStore, SessionInfo
    from cheetsheet.core import Speaker, Utterance
    from cheetsheet.dialogue import DialogueState

    ws_dir = tmp_path / 'ws'
    ws_dir.mkdir()
    store = ConversationStore(ws_dir)

    def _state_with(text: str) -> DialogueState:
        st = DialogueState()
        st.record('t0001', Utterance(Speaker.INTERVIEWER, 0, 1_000_000_000, text))
        return st

    info1 = SessionInfo(
        name='Run 1', kind='practice',
        started_at=datetime(2026, 12, 3, 10, 0, 0, tzinfo=timezone.utc), variant='live_stt',
    )
    saved1 = store.save_dialogue(info1, _state_with('最初の質問です'), replace_suffix='quick-run')
    assert saved1.id.endswith('-quick-run')
    assert list(store.list_ids()) == [saved1.id]

    info2 = SessionInfo(
        name='Run 2', kind='practice',
        started_at=datetime(2026, 12, 3, 10, 5, 0, tzinfo=timezone.utc), variant='live_stt',
    )
    saved2 = store.save_dialogue(info2, _state_with('2回目の質問です'), replace_suffix='quick-run')
    assert saved2.id.endswith('-quick-run')
    assert list(store.list_ids()) == [saved2.id]
    loaded = store.load(saved2.id)
    assert loaded.info.name == 'Run 2'
    assert loaded.turns[0].text == '2回目の質問です'
