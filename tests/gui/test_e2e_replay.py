"""End-to-end audio replay test (2ch WAV -> LocalSTT -> Session -> Answer UI -> e2e-latest.json)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import wave

from PySide6.QtCore import QEventLoop, QSettings, QTimer

from livedeck.audio import PulseCapture
from livedeck.core import AnswerDelta, Speaker
from livedeck.gui import MainWindow
from livedeck.session import Session
from livedeck.stt_client import LocalSTT
from livedeck.workspace import Record, Records, Workspace, WorkspaceConfig


def _run_until(predicate, timeout_ms: int = 5000, *, desc: str = '', diag=None):
    if predicate():
        return
    loop = QEventLoop()
    poll = QTimer(interval=15)
    timeout = QTimer(singleShot=True)
    poll.timeout.connect(lambda: loop.quit() if predicate() else None)
    timeout.timeout.connect(loop.quit)
    poll.start()
    timeout.start(timeout_ms)
    loop.exec()
    if not predicate():
        detail = diag() if callable(diag) else ''
        msg = f'Timed out after {timeout_ms}ms'
        if desc:
            msg += f' waiting for {desc}'
        if detail:
            msg += f' ({detail})'
        raise AssertionError(msg)


def test_audio_replay_e2e_runs_full_pipeline_and_writes_snapshot(tmp_path, qt_app):
    ws = Workspace.create(
        tmp_path / 'ws-e2e',
        WorkspaceConfig(name='E2E テスト', target_id='acme', situation='模擬面接'),
    )
    ws.save_records(Records(records=[
        Record(
            id='exp-1',
            kind='experience',
            title='受付改善',
            mode='fixed',
            text='学園祭の受付待機時間を短縮しました。',
        ),
    ]))

    audio_dir = tmp_path / 'audio' / 'ws-e2e' / 'session-1'
    audio_dir.mkdir(parents=True)
    # 24 kHz mono 16-bit WAV (same format as Gemini TTS artifacts/audio files) to verify streaming resample to 16 kHz
    silence = b'\x00\x00' * 24000
    i_pcm = (b'\x00\x10' * 12000) + silence
    u_pcm = (b'\x00\x00' * 12000) + (b'\x00\x20' * 6000) + (b'\x00\x00' * 18000)
    for name, pcm in (('interviewer.wav', i_pcm), ('applicant.wav', u_pcm)):
        with wave.open(str(audio_dir / name), 'wb') as wav:
            wav.setparams((1, 2, 24000, 0, 'NONE', ''))
            wav.writeframes(pcm)

    root = Path(__file__).resolve().parents[2]
    code = (
        'from livedeck.stt_worker import run_worker; import sys; '
        'raise SystemExit(run_worker(lambda: lambda pcm: "受付改善について教えてください" if pcm[1] == 16 else "はい承知しました", sys.stdin, sys.stdout))'
    )
    stt = LocalSTT(root, command=(sys.executable, '-c', code))
    capture = PulseCapture(stt.audio, stt.flush)
    session = Session(stt, capture)

    class _FakeModel:
        async def stream(self, request):
            yield AnswerDelta(
                '一言: 受付配置を見直して待機時間を短縮しました\n'
                '順1: 最後尾の案内係を前に配置した\n'
                '注意: 厳密な計測ではなく目安である',
                (request.evidence[0].id,) if request.evidence else (),
            )

    snap_path = tmp_path / 'e2e-latest.json'
    window = MainWindow(
        session,
        storage=QSettings(str(tmp_path / 'e2e.ini'), QSettings.Format.IniFormat),
        sources=lambda: [],
        playback_streams=lambda: [],
        model_factory=lambda _cfg: _FakeModel(),
        workspace_path=ws.root,
    )
    view = window.interview
    window.show()
    try:
        _run_until(view.replay_e2e.isEnabled)
        window.start_replay_e2e_from_dir(
            audio_dir,
            speed=4.0,
            auto_answer=True,
            snapshot_path=snap_path,
        )
        assert session.replay_running and view.end.text() == '停止'
        _run_until(
            lambda: not session.capture.running and view.replay_e2e.isEnabled(),
            timeout_ms=20000,
            desc='replay completion and button re-enable',
            diag=lambda: (
                f'capture.running={session.capture.running}, '
                f'replay_running={session.replay_running}, '
                f'replay_e2e.enabled={view.replay_e2e.isEnabled()}, '
                f'status={session.status!r}'
            ),
        )
        assert '音声リプレイ（E2E）完了' in session.status
        assert any(u.speaker is Speaker.INTERVIEWER for u in session.interview.history)

        assert snap_path.is_file()
        doc = json.loads(snap_path.read_text(encoding='utf-8'))
        assert doc['completed'] is True
        assert doc['workspace'] == 'ws-e2e'
        assert doc['generated_by'] == 'src/livedeck/session.py'
        assert doc['summary']['utterance_count'] >= 1
        assert len(doc['transcript']) >= 1
    finally:
        window.close()
        qt_app.processEvents()
