"""Unit & GUI tests for managed uv STT runtime setup, launcher resolution, and external STT server manager."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

from PySide6.QtWidgets import QApplication
import pytest

from livedeck.paths import TomlSettings, bundled_uv_path, stt_venv_dir, stt_venv_python
from livedeck.setup_wizard import SetupWizard
from livedeck.stt_client import LocalSTT
from livedeck.stt_runtime import (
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
    env = {'LIVEDECK_DATA_DIR': str(tmp_path / 'data')}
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
    assert any('--python' in c and '3.14' in c for c in calls)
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
    monkeypatch.delenv('LIVEDECK_STT_PYTHON', raising=False)
    monkeypatch.setenv('LIVEDECK_DATA_DIR', str(tmp_path / 'data'))
    monkeypatch.setattr('livedeck.stt_client.is_frozen', lambda: False)

    stt = LocalSTT(tmp_path)
    # 1. Without .venv-stt or managed stt-venv, non-frozen (pip) uses sys.executable
    assert stt._resolve_worker_launcher(backend='qwen3_asr') == [sys.executable, '-m', 'livedeck.stt_worker']

    # 2. Managed <data_dir>/stt-venv is preferred over sys.executable
    managed_py = stt_venv_python(tmp_path / 'data' / 'stt-venv')
    managed_py.parent.mkdir(parents=True, exist_ok=True)
    managed_py.write_text('', encoding='utf-8')
    assert stt._resolve_worker_launcher(backend='qwen3_asr') == [str(managed_py), '-m', 'livedeck.stt_worker']

    # 3. External openai_api backend skips heavy venv and uses lightweight launcher
    assert stt._resolve_worker_launcher(backend='openai_api') == [sys.executable, '-m', 'livedeck.stt_worker']

    # 4. Frozen openai_api uses self --stt-worker
    monkeypatch.setattr('livedeck.stt_client.is_frozen', lambda: True)
    assert stt._resolve_worker_launcher(backend='openai_api') == [sys.executable, '--stt-worker']

    # 5. set_stt_options passes --base-url, --model, and LIVEDECK_STT_API_KEY env var (never in argv)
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
    assert stt.process.processEnvironment().value('LIVEDECK_STT_API_KEY') == 'secret-token'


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
    from livedeck.i18n import get_language, set_language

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
        # API keys are stored in OS Keyring, never written in plaintext to config.toml (#94)
        assert storage.value('stt/api_key') is None
        assert 'local-key' not in (tmp_path / 'config.toml').read_text(encoding='utf-8')
        assert storage.value('stt/server_command') == 'vllm serve Qwen/Qwen3-ASR-1.7B --port 8001'
        assert storage.value('stt/server_autostart', False, type=bool) is True
    finally:
        wiz.close()
        set_language(prev_lang)


def test_stt_runtime_widget_cuda_disabled_without_nvidia_gpu(tmp_path: Path):
    _app()
    from PySide6.QtGui import QStandardItemModel
    from livedeck.stt_runtime_view import SttRuntimeWidget

    w_no_gpu = SttRuntimeWidget(venv_dir=tmp_path / 'v1', has_nvidia_gpu=False)
    model = w_no_gpu.device_combo.model()
    assert isinstance(model, QStandardItemModel)
    assert model.item(1).isEnabled() is False  # CUDA item disabled
    assert w_no_gpu.selected_use_cuda() is False

    w_gpu = SttRuntimeWidget(venv_dir=tmp_path / 'v2', has_nvidia_gpu=True)
    model2 = w_gpu.device_combo.model()
    assert isinstance(model2, QStandardItemModel)
    assert model2.item(1).isEnabled() is True
    assert w_gpu.selected_use_cuda() is True
    w_gpu.device_combo.setCurrentIndex(2)  # CPU only
    assert w_gpu.selected_use_cuda() is False


def test_local_stt_qwen_06b_selection_and_fallback(tmp_path: Path, monkeypatch):
    _app()
    monkeypatch.setenv('LIVEDECK_MODELS_DIR', str(tmp_path / 'models'))
    monkeypatch.setenv('LIVEDECK_DATA_DIR', str(tmp_path / 'data'))
    qwen_06 = tmp_path / 'models' / 'Qwen3-ASR-0.6B'
    qwen_06.mkdir(parents=True)

    stt = LocalSTT(tmp_path)
    # Without 1.7B installed, fallback picks installed 0.6B rather than remote 1.7B
    assert str(qwen_06) in stt.command

    # Explicit 1.7B vs 0.6B selection
    stt.set_stt_options(backend='qwen3_asr', local_model='qwen3-asr-1.7b')
    assert 'Qwen/Qwen3-ASR-1.7B' in stt.command
    stt.set_stt_options(backend='qwen3_asr', local_model='qwen3-asr-0.6b')
    assert str(qwen_06) in stt.command


def test_llm_thinking_modes_and_400_fallback(tmp_path: Path):
    import asyncio
    import httpx
    from openai import BadRequestError
    from livedeck.llm import (
        LLMConfig,
        chat_create_with_thinking_fallback,
        read_thinking_mode_from_storage,
        thinking_request_kwargs,
    )

    storage = TomlSettings(tmp_path / 'cfg.toml')
    assert read_thinking_mode_from_storage(storage) == 'off'
    storage.setValue('llm/disable_thinking', False)
    assert read_thinking_mode_from_storage(storage) == 'default'
    storage.setValue('llm/thinking_mode', 'low')
    assert read_thinking_mode_from_storage(storage) == 'low'

    # OpenAI cloud endpoint uses reasoning_effort='none', Qwen/local uses chat_template_kwargs
    cloud_cfg = LLMConfig('https://api.openai.com/v1', 'gpt-4o', thinking_mode='off')
    assert thinking_request_kwargs(cloud_cfg) == {'reasoning_effort': 'none'}
    local_cfg = LLMConfig('http://127.0.0.1:8000/v1', 'nvidia/Qwen3.6-35B', thinking_mode='off')
    assert thinking_request_kwargs(local_cfg) == {'extra_body': {'chat_template_kwargs': {'enable_thinking': False}}}
    low_cfg = LLMConfig('https://api.openai.com/v1', 'o4-mini', thinking_mode='low')
    assert thinking_request_kwargs(low_cfg) == {'reasoning_effort': 'low'}
    default_cfg = LLMConfig('https://api.openai.com/v1', 'gpt-4o', thinking_mode='default')
    assert thinking_request_kwargs(default_cfg) == {}

    # 400 unsupported parameter triggers automatic retry without thinking kwargs
    calls: list[dict] = []

    class _FakeCompletions:
        async def create(self, **kwargs):
            calls.append(kwargs)
            if 'reasoning_effort' in kwargs:
                req = httpx.Request('POST', 'https://api.openai.com/v1/chat/completions')
                resp = httpx.Response(400, request=req)
                raise BadRequestError(
                    "Unsupported parameter: 'reasoning_effort' is not supported with this model.",
                    response=resp,
                    body=None,
                )
            return {'ok': True}

    class _FakeClient:
        chat = type('_Chat', (), {'completions': _FakeCompletions()})()

    out = asyncio.run(chat_create_with_thinking_fallback(_FakeClient(), cloud_cfg, model='gpt-4o', messages=[]))
    assert out == {'ok': True}
    assert len(calls) == 2
    assert 'reasoning_effort' in calls[0]
    assert 'reasoning_effort' not in calls[1]


def test_wizard_thinking_warning_and_local_model_persistence(tmp_path: Path):
    _app()
    from livedeck.i18n import get_language, set_language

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
        # Default thinking mode is 'off' and warning is hidden
        assert wiz.llm_thinking_mode.currentData() == 'off'
        assert wiz.llm_thinking_warn.isHidden() is True

        # Selecting 'low' shows live-interview warning
        wiz.llm_thinking_mode.setCurrentIndex(wiz.llm_thinking_mode.findData('low'))
        assert wiz.llm_thinking_warn.isHidden() is False
        assert 'fcb700' in wiz.llm_thinking_mode.styleSheet()

        # Selecting qwen3-asr-0.6b persists both dev/stt_backend and stt/local_model
        wiz.stt_mode_local.setChecked(True)
        wiz.stt_local_model.setCurrentIndex(wiz.stt_local_model.findData('qwen3-asr-0.6b'))
        wiz._persist_settings(mark_completed=True)
        assert storage.value('llm/thinking_mode') == 'low'
        assert storage.value('dev/stt_backend') == 'qwen3_asr'
        assert storage.value('stt/local_model') == 'qwen3-asr-0.6b'
    finally:
        wiz.close()
        set_language(prev_lang)


def test_issues_67_69_72_74_75(tmp_path: Path, monkeypatch):
    _app()
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from livedeck.gui import SettingsPage
    from livedeck.i18n import tr
    from livedeck.model_manager_view import ModelManagerWidget
    from livedeck.stt_engine import DEFAULT_INTERVIEWER_SILENCE_MS
    from livedeck.stt_runtime_view import SttRuntimeWidget

    # #75: default interviewer silence is 900ms
    assert DEFAULT_INTERVIEWER_SILENCE_MS == 900

    # #74: No LLM / LLM非依存 labels
    assert tr('pipeline.no_llm_badge', lang='en') == 'No LLM'
    assert tr('pipeline.no_llm_badge', lang='ja') == 'LLM非依存'
    assert tr('wizard.window_title', lang='ja') == 'Setup Wizard'
    assert tr('wizard.window_title', lang='en') == 'Setup Wizard'

    # #67: LIVEDECK_LLM_API_KEY is used instead of OPENAI_API_KEY
    monkeypatch.setenv('OPENAI_API_KEY', 'should-not-be-loaded')
    monkeypatch.setenv('LIVEDECK_LLM_API_KEY', 'ldc-specific-key')
    storage = TomlSettings(tmp_path / 'settings.toml')
    page = SettingsPage(storage, sources=lambda: [], playback_streams=lambda: [])
    assert page.key.text() == 'ldc-specific-key'

    # #72: Mouse wheel over QComboBox in SettingsPage does not change selection
    before_idx = page.thinking_mode.currentIndex()
    ev = QWheelEvent(
        QPointF(5, 5),
        QPointF(5, 5),
        QPointF(0, 0).toPoint(),
        QPointF(0, -120).toPoint(),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(page.thinking_mode, ev)
    assert page.thinking_mode.currentIndex() == before_idx

    # #69 + error log .txt export on SttRuntimeWidget & ModelManagerWidget
    rt = SttRuntimeWidget(venv_dir=tmp_path / 'venv', has_nvidia_gpu=False)
    rt._on_log_line('Downloading torch...')
    rt._on_failed('simulated uv failure')
    assert rt.save_log_btn.isHidden() is False
    rt_log = rt.save_error_log(tmp_path / 'rt_err.txt')
    assert rt_log.is_file() and 'Downloading torch...' in rt_log.read_text(encoding='utf-8')

    mm = ModelManagerWidget(models_root=tmp_path / 'models')
    mm._on_failed('qwen3-asr-1.7b', 'network error')
    assert mm.save_log_btn.isHidden() is False
    mm_log = mm.save_error_log(tmp_path / 'mm_err.txt')
    assert mm_log.is_file() and 'network error' in mm_log.read_text(encoding='utf-8')


def test_issues_91_92_93_94_stt_modes_temperatures_keyring_and_progress(tmp_path: Path, monkeypatch):
    _app()
    from livedeck.gui import SettingsPage
    from livedeck.model_manager import _dir_size_bytes, _estimate_total_bytes, get_model_spec

    # #91: disk byte polling helper ignores downloading marker and sums real bytes
    dl_dir = tmp_path / 'dl'
    dl_dir.mkdir()
    (dl_dir / '.livedeck_downloading').write_text('downloading\n', encoding='utf-8')
    (dl_dir / 'model.safetensors.incomplete').write_bytes(b'x' * 4096)
    assert _dir_size_bytes(dl_dir) == 4096
    assert _estimate_total_bytes(get_model_spec('qwen3-asr-1.7b'), query_hub=False) > 1024 * 1024

    # #92, #93, #94: SettingsPage 2-mode STT, 3-stage temperatures (0.1/0.1/0.5), and no plaintext API keys
    monkeypatch.setattr('livedeck.gui.is_model_installed', lambda mid: mid == 'qwen3-asr-1.7b')
    storage = TomlSettings(tmp_path / 'settings.toml')
    page = SettingsPage(storage, lambda: [], lambda: [])
    try:
        # #92: 2-mode STT dropdown (API / Local)
        modes = [page.stt_backend.itemData(i) for i in range(page.stt_backend.count())]
        assert modes == ['openai_api', 'local']

        # API mode shows external_stt and hides local model dropdown; blank base_url does not emit worker restart
        emitted: list[str] = []
        page.stt_options_changed.connect(lambda b, *_rest: emitted.append(b))
        page.stt_backend.setCurrentIndex(page.stt_backend.findData('openai_api'))
        assert page.external_stt.isHidden() is False
        assert page.stt_local_model.isHidden() is True
        assert page.selected_stt_backend() == 'openai_api'
        assert emitted == []

        # Local mode shows only downloaded models
        page.stt_backend.setCurrentIndex(page.stt_backend.findData('local'))
        assert page.external_stt.isHidden() is True
        assert page.stt_local_model.isHidden() is False
        assert page.stt_local_model.count() == 1
        assert page.stt_local_model.itemData(0) == 'qwen3-asr-1.7b'
        assert page.selected_stt_backend() == 'qwen3_asr'

        # #93: 3-stage LLM temperatures with defaults 0.1, 0.1, 0.5
        assert page.refiner_temperature.value() == 0.1
        assert page.analyzer_temperature.value() == 0.1
        assert page.responder_temperature.value() == 0.5
        page.refiner_temperature.setValue(0.2)
        page.analyzer_temperature.setValue(0.0)
        page.responder_temperature.setValue(0.7)
        cfg = page.llm_config()
        assert (cfg.refiner_temperature, cfg.analyzer_temperature, cfg.responder_temperature) == (0.2, 0.0, 0.7)

        # #94: API key placeholders mention env vars and save() never writes plaintext keys to config.toml
        assert 'LIVEDECK_LLM_API_KEY' in page.key.placeholderText()
        assert 'LIVEDECK_STT_API_KEY' in page.external_stt.key_input.placeholderText()
        page.key.setText('secret-llm-key')
        page.external_stt.key_input.setText('secret-stt-key')
        page.save()
        raw_toml = (tmp_path / 'settings.toml').read_text(encoding='utf-8')
        assert 'secret-llm-key' not in raw_toml
        assert 'secret-stt-key' not in raw_toml
        assert storage.value('llm/responder_temperature') == 0.7
    finally:
        page.close()
        page.deleteLater()
