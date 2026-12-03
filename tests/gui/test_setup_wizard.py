"""GUI tests for the 5-step First-Run Setup Wizard."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEventLoop, QObject, QTimer, Signal

from cheetsheet.audio import AudioSource
from cheetsheet.i18n import get_language, set_language
from cheetsheet.paths import TomlSettings
from cheetsheet.setup_wizard import SetupWizard, needs_initial_setup


class _FakeLevelMonitor(QObject):
    levels = Signal(float, float)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self._running = False
        self.starts: list[tuple[object, str]] = []
        self.stops = 0

    @property
    def running(self) -> bool:
        return self._running

    def start(self, monitor, microphone: str) -> None:
        self._running = True
        self.starts.append((monitor, microphone))

    def stop(self) -> None:
        if self._running:
            self.stops += 1
        self._running = False


def test_needs_initial_setup_logic(tmp_path: Path):
    storage = TomlSettings(tmp_path / 'config.toml')
    assert needs_initial_setup(storage) is True

    storage.setValue('llm/model', 'gpt-4o-mini')
    assert needs_initial_setup(storage) is False

    storage2 = TomlSettings(tmp_path / 'config2.toml')
    storage2.setValue('setup/completed', True)
    assert needs_initial_setup(storage2) is False


def test_wizard_language_switch_llm_test_audio_meter_and_new_workspace(qt_app, tmp_path: Path):
    prev_lang = get_language()
    try:
        storage = TomlSettings(tmp_path / 'config.toml')
        fake_monitor = _FakeLevelMonitor()
        sources = [
            AudioSource('mon.monitor', 'Headphones Monitor', True),
            AudioSource('usb_mic', 'USB Mic', False),
        ]

        def fake_tester(url: str, model: str, api_key: str):
            del api_key
            if model == 'good-model':
                return True, 123, ''
            return False, 50, f'bad model {model} at {url}'

        wiz = SetupWizard(
            storage,
            sources=lambda: sources,
            playback_streams=lambda: [],
            level_monitor=fake_monitor,
            connection_tester=fake_tester,
            models_root=tmp_path / 'models',
            workspaces_root=tmp_path / 'workspaces',
        )

        # Default language on fresh wizard is English
        assert get_language() == 'en'
        assert wiz.lang_en_radio.isChecked() is True
        assert wiz.windowTitle() == 'Setup Wizard'

        # Step 1: instant language toggle updates Step 3 model manager & Step 4 system default
        wiz.lang_ja_radio.setChecked(True)
        assert get_language() == 'ja'
        assert wiz.windowTitle() == 'Setup Wizard'
        assert 'ステップ' in wiz.step_label.text()
        assert '保存先フォルダ' in wiz.model_manager.path_label.text()
        assert wiz.model_manager._rows['qwen3-asr-1.7b']['dl_btn'].text() == 'ダウンロード'
        assert wiz.model_manager._rows['qwen3-asr-1.7b']['rec_badge'].text() == '推奨'
        assert wiz.audio_monitor.itemText(0) == 'システムデフォルト'

        wiz.lang_en_radio.setChecked(True)
        assert get_language() == 'en'
        assert 'Storage folder:' in wiz.model_manager.path_label.text()
        assert wiz.model_manager._rows['qwen3-asr-1.7b']['dl_btn'].text() == 'Download'
        assert wiz.model_manager._rows['qwen3-asr-1.7b']['rec_badge'].text() == 'Recommended'
        assert wiz.model_manager._rows['qwen3-asr-1.7b']['status_badge'].text() == 'Not installed'
        assert wiz.audio_monitor.itemText(0) == 'System Default'
        assert wiz.audio_mic.itemText(0) == 'System Default'

        # Step 2: LLM connection test (success & failure)
        wiz._go_next()
        assert wiz.stack.currentIndex() == 1
        wiz.llm_url.setText('http://localhost:11434/v1')
        wiz.llm_model.setText('good-model')
        loop = QEventLoop()
        wiz._run_llm_test()
        wiz._conn_thread.done.connect(loop.quit)
        QTimer.singleShot(3000, loop.quit)
        loop.exec()
        assert '123 ms' in wiz.llm_test_status.text()

        # Step 3: STT & ModelManagerWidget embedded
        wiz._go_next()
        assert wiz.stack.currentIndex() == 2
        assert wiz.model_manager is not None

        # Step 4: Audio devices & live level meters
        wiz._go_next()
        assert wiz.stack.currentIndex() == 3
        wiz._toggle_audio_test()
        assert fake_monitor.running is True
        fake_monitor.levels.emit(0.65, 0.42)
        assert wiz.meter_monitor.value() == 65
        assert wiz.meter_mic.value() == 42

        # Moving to Step 5 automatically stops the audio monitor
        wiz._go_next()
        assert wiz.stack.currentIndex() == 4
        assert fake_monitor.running is False and fake_monitor.stops == 1

        # Step 5: Create new workspace and finish
        wiz.ws_mode_new.setChecked(True)
        wiz.ws_name_input.setText('Acme Corp Interview')
        wiz.ws_target_input.setText('acme-corp')
        wiz._go_next()

        assert wiz.created_workspace_path is not None
        assert (wiz.created_workspace_path / 'workspace.json').is_file()
        assert storage.value('setup/completed', False, type=bool) is True
        assert storage.value('ui/language') == 'en'
        assert storage.value('llm/model') == 'good-model'
        assert needs_initial_setup(storage) is False
    finally:
        set_language(prev_lang)


def test_wizard_sample_import_and_skip(qt_app, tmp_path: Path):
    prev_lang = get_language()
    try:
        storage = TomlSettings(tmp_path / 'config.toml')
        wiz = SetupWizard(
            storage,
            sources=lambda: [],
            playback_streams=lambda: [],
            level_monitor=_FakeLevelMonitor(),
            models_root=tmp_path / 'models',
            workspaces_root=tmp_path / 'workspaces',
        )
        wiz._set_step(4)
        assert wiz.ws_mode_sample.isChecked()
        wiz._finish()
        assert wiz.created_workspace_path == tmp_path / 'workspaces' / 'niihama-beverage-en'
        assert (wiz.created_workspace_path / 'workspace.json').is_file()

        # Skip marks completed without creating a workspace
        storage2 = TomlSettings(tmp_path / 'config2.toml')
        wiz2 = SetupWizard(
            storage2,
            sources=lambda: [],
            playback_streams=lambda: [],
            level_monitor=_FakeLevelMonitor(),
            models_root=tmp_path / 'models',
            workspaces_root=tmp_path / 'workspaces2',
        )
        wiz2._on_skip()
        assert wiz2.created_workspace_path is None
        assert storage2.value('setup/completed', False, type=bool) is True
    finally:
        set_language(prev_lang)
