"""Unit & GUI tests for managed uv STT runtime setup, launcher resolution, and external STT server manager."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

from PySide6.QtWidgets import QApplication
import pytest

from cheetsheet.paths import TomlSettings, bundled_uv_path, stt_venv_dir, stt_venv_python
from cheetsheet.setup_wizard import SetupWizard
from cheetsheet.stt_client import LocalSTT
from cheetsheet.stt_runtime import (
    PYTORCH_CPU_INDEX,
    PYTORCH_CUDA_INDEX,
    ExternalSttServerManager,
    RuntimeSetupCancelled,
    is_stt_runtime_installed,
    read_stt_runtime_info,
    remove_stt_runtime,
    setup_stt_runtime_sync,
)


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_stt_venv_paths_and_bundled_uv(tmp_path: Path):
    env = {'LDC_DATA_DIR': str(tmp_path / 'data')}
    vdir = stt_venv_dir(env)
    assert vdir == tmp_path / 'data' / 'stt-venv'
    assert stt_venv_python(vdir, platform='linux') == vdir / 'bin' / 'python'
    assert stt_venv_python(vdir, platform='win32') == vdir / 'Scripts' / 'python.exe'

    bundle = tmp_path / 'bundle'
    uv_file = bundle / 'bin' / 'uv'
    uv_file.parent.mkdir(parents=True)
    uv_file.write_text('#!/bin/sh\n', encoding='utf-8')
    assert bundled_uv_path(root=bundle, platform='linux') == uv_file


def test_setup_stt_runtime_sync_cuda_and_cpu(tmp_path: Path):
    venv_dir = tmp_path / 'stt-venv'
    fake_uv = tmp_path / 'uv'
    fake_uv.write_text('', encoding='utf-8')
    calls: list[list[str]] = []

    def fake_runner(cmd: list[str]) -> tuple[int, str]:
        calls.append(cmd)
        if 'venv' in cmd:
            py = stt_venv_python(venv_dir)
            py.parent.mkdir(parents=True, exist_ok=True)
            py.write_text('', encoding='utf-8')
        return 0, 'ok'

    progress_events: list[tuple[int, str]] = []
    py_path = setup_stt_runtime_sync(
        'qwen3_asr',
        venv_dir=venv_dir,
        uv_bin=fake_uv,
        use_cuda=True,
        progress_cb=lambda pct, stage: progress_events.append((pct, stage)),
        runner=fake_runner,
    )
    assert py_path == stt_venv_python(venv_dir)
    assert is_stt_runtime_installed(venv_dir) is True
    info = read_stt_runtime_info(venv_dir)
    assert info is not None and info['profile'] == 'qwen3_asr' and info['device'] == 'cuda'
    assert any('--torch-backend=auto' in c for c in calls)
    assert any('qwen-asr' in c for c in calls)
    assert progress_events[-1] == (100, 'done')

    remove_stt_runtime(venv_dir)
    assert is_stt_runtime_installed(venv_dir) is False

    # CPU mode uses --torch-backend=cpu
    calls.clear()
    setup_stt_runtime_sync(
        'qwen3_asr',
        venv_dir=venv_dir,
        uv_bin=fake_uv,
        use_cuda=False,
        runner=fake_runner,
    )
    assert any('--torch-backend=cpu' in c for c in calls)


def test_setup_stt_runtime_sync_cancellation(tmp_path: Path):
    fake_uv = tmp_path / 'uv'
    fake_uv.write_text('', encoding='utf-8')
    with pytest.raises(RuntimeSetupCancelled):
        setup_stt_runtime_sync(
            'qwen3_asr',
            venv_dir=tmp_path / 'stt-venv',
            uv_bin=fake_uv,
            use_cuda=False,
            is_cancelled=lambda: True,
            runner=lambda _cmd: (0, ''),
        )


def test_local_stt_launcher_resolution_and_openai_api_args(tmp_path: Path, monkeypatch):
    _app()
    monkeypatch.delenv('LDC_STT_PYTHON', raising=False)
    monkeypatch.setenv('LDC_DATA_DIR', str(tmp_path / 'data'))
    monkeypatch.setattr('cheetsheet.stt_client.is_frozen', lambda: False)

    stt = LocalSTT(tmp_path)
    # 1. Without .venv-stt or managed stt-venv, non-frozen (pip) uses sys.executable
    assert stt._resolve_worker_launcher(backend='qwen3_asr') == [sys.executable, '-m', 'cheetsheet.stt_worker']

    # 2. Managed <data_dir>/stt-venv is preferred over sys.executable
    managed_py = stt_venv_python(tmp_path / 'data' / 'stt-venv')
    managed_py.parent.mkdir(parents=True, exist_ok=True)
    managed_py.write_text('', encoding='utf-8')
    assert stt._resolve_worker_launcher(backend='qwen3_asr') == [str(managed_py), '-m', 'cheetsheet.stt_worker']

    # 3. External openai_api backend skips heavy venv and uses lightweight launcher
    assert stt._resolve_worker_launcher(backend='openai_api') == [sys.executable, '-m', 'cheetsheet.stt_worker']

    # 4. Frozen openai_api uses self --stt-worker
    monkeypatch.setattr('cheetsheet.stt_client.is_frozen', lambda: True)
    assert stt._resolve_worker_launcher(backend='openai_api') == [sys.executable, '--stt-worker']

    # 5. set_stt_options passes --base-url, --model, and LDC_STT_API_KEY env var (never in argv)
    changed = stt.set_stt_options(
        backend='openai_api',
        api_base_url='http://127.0.0.1:8001/v1',
        api_model='Qwen/Qwen3-ASR-1.7B',
        api_key='secret-token',
    )
    assert changed is True
    assert '--base-url' in stt.command and 'http://127.0.0.1:8001/v1' in stt.command
    assert '--model' in stt.command and 'Qwen/Qwen3-ASR-1.7B' in stt.command
    assert 'secret-token' not in stt.command
    assert stt.process.processEnvironment().value('LDC_STT_API_KEY') == 'secret-token'


def test_external_stt_server_manager_start_and_stop():
    app = _app()
    mgr = ExternalSttServerManager(health_check_fn=lambda _url: True)
    states: list[str] = []
    logs: list[str] = []
    mgr.state_changed.connect(states.append)
    mgr.log_line.connect(logs.append)

    cmd = f'"{sys.executable}" -c "import time; print(\'stt-server-ready\', flush=True); time.sleep(10)"'
    mgr.start(cmd, base_url='http://127.0.0.1:18001/v1')
    deadline = time.monotonic() + 5.0
    while mgr.state != 'running' and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)
    assert mgr.state == 'running'
    assert mgr.is_running is True

    mgr.stop()
    assert mgr.state == 'stopped'
    assert mgr.is_running is False


def test_wizard_step3_two_modes_and_external_persistence(tmp_path: Path):
    _app()
    from cheetsheet.i18n import get_language, set_language

    prev_lang = get_language()
    storage = TomlSettings(tmp_path / 'config.toml')
    wiz = SetupWizard(
        storage,
        sources=lambda: [],
        playback_streams=lambda: [],
        models_root=tmp_path / 'models',
        workspaces_root=tmp_path / 'workspaces',
    )
    try:
        assert wiz.stt_mode_local.isChecked() is True
        wiz.stt_mode_external.setChecked(True)
        assert wiz.external_stt_widget.isHidden() is False
        assert wiz.local_stt_container.isHidden() is True

        wiz.external_stt_widget.url_input.setText('http://127.0.0.1:8001/v1')
        wiz.external_stt_widget.model_input.setText('Qwen/Qwen3-ASR-1.7B')
        wiz.external_stt_widget.key_input.setText('local-key')
        wiz.external_stt_widget.cmd_input.setText('vllm serve Qwen/Qwen3-ASR-1.7B --port 8001')
        wiz.external_stt_widget.autostart_check.setChecked(True)

        wiz._persist_settings(mark_completed=True)
        assert storage.value('dev/stt_backend') == 'openai_api'
        assert storage.value('stt/api_base_url') == 'http://127.0.0.1:8001/v1'
        assert storage.value('stt/api_model') == 'Qwen/Qwen3-ASR-1.7B'
        assert storage.value('stt/api_key') == 'local-key'
        assert storage.value('stt/server_command') == 'vllm serve Qwen/Qwen3-ASR-1.7B --port 8001'
        assert storage.value('stt/server_autostart', False, type=bool) is True
    finally:
        wiz.close()
        set_language(prev_lang)
