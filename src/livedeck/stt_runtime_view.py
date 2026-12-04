"""Reusable Qt widgets for local STT runtime auto-setup and external STT server configuration/launching."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .i18n import tr
from .secrets import STT_API_KEY_NAME, resolve_secret, save_secret
from .paths import stt_venv_dir
from .stt_runtime import (
    ExternalSttServerManager,
    SttRuntimeSetupWorker,
    SttSmokeTestWorker,
    detect_nvidia_gpu,
    find_uv_binary,
    is_current_python_stt_ready,
    read_stt_runtime_info,
    remove_stt_runtime,
    test_external_stt_connection,
    write_error_log_txt,
)


class _ExternalSttTestThread(QThread):
    done = Signal(bool, int, str)

    def __init__(self, tester, base_url: str, api_key: str, parent=None):
        super().__init__(parent)
        self._tester = tester
        self._base_url = base_url
        self._api_key = api_key

    def run(self) -> None:
        ok, ms, err = self._tester(self._base_url, self._api_key)
        self.done.emit(ok, ms, err)


class SttRuntimeWidget(QFrame):
    """Card widget for inspecting and auto-installing the managed `uv` local STT runtime."""

    runtime_changed = Signal()

    def __init__(
        self,
        parent=None,
        *,
        profile_id: str = 'qwen3_asr',
        venv_dir: Path | None = None,
        uv_bin: Path | None = None,
        runner: Callable[[list[str]], tuple[int, str]] | None = None,
        has_nvidia_gpu: bool | None = None,
    ):
        super().__init__(parent)
        self._profile_id = profile_id
        self._venv_dir = venv_dir
        self._uv_bin = uv_bin
        self._runner = runner
        self._has_nvidia_gpu = detect_nvidia_gpu() if has_nvidia_gpu is None else bool(has_nvidia_gpu)
        self._worker: SttRuntimeSetupWorker | None = None
        self._last_error_logs: list[str] = []

        self.setStyleSheet(
            'QFrame { background: #1a212b; border: 1px solid #2b3544; border-radius: 7px; }'
            'QLabel { border: none; background: transparent; }'
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(8)
        self.title_lbl = QLabel()
        self.title_lbl.setStyleSheet('font-weight: 600;')
        header.addWidget(self.title_lbl)
        self.badge_lbl = QLabel()
        self.badge_lbl.setStyleSheet(
            'padding: 2px 7px; border-radius: 9px; font-size: 11px; font-weight: 600;'
        )
        header.addWidget(self.badge_lbl)
        header.addStretch(1)
        self.setup_btn = QPushButton()
        self.setup_btn.clicked.connect(self._on_setup_clicked)
        header.addWidget(self.setup_btn)
        self.cancel_btn = QPushButton()
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)
        self.cancel_btn.hide()
        header.addWidget(self.cancel_btn)
        self.remove_btn = QPushButton()
        self.remove_btn.clicked.connect(self._on_remove_clicked)
        self.remove_btn.hide()
        header.addWidget(self.remove_btn)
        lay.addLayout(header)

        self.info_lbl = QLabel()
        self.info_lbl.setWordWrap(True)
        self.info_lbl.setStyleSheet('color: #8f9baa; font-size: 12px;')
        lay.addWidget(self.info_lbl)

        device_row = QHBoxLayout()
        device_row.setSpacing(8)
        self.device_lbl = QLabel()
        self.device_lbl.setStyleSheet('color: #b7c4d6; font-size: 12px;')
        self.device_combo = QComboBox()
        self.device_combo.addItem('', 'auto')
        self.device_combo.addItem('', 'cuda')
        self.device_combo.addItem('', 'cpu')
        self._sync_cuda_availability()
        device_row.addWidget(self.device_lbl)
        device_row.addWidget(self.device_combo)
        device_row.addStretch(1)
        lay.addLayout(device_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedHeight(10)
        self.progress.setTextVisible(False)
        self.progress.hide()
        lay.addWidget(self.progress)

        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setStyleSheet('color: #b7c4d6; font-size: 12px;')
        self.status_lbl.hide()
        status_row.addWidget(self.status_lbl, 1)
        self.save_log_btn = QPushButton()
        self.save_log_btn.clicked.connect(self._on_save_log_clicked)
        self.save_log_btn.hide()
        status_row.addWidget(self.save_log_btn)
        lay.addLayout(status_row)

        self.log_preview_lbl = QLabel('')
        self.log_preview_lbl.setWordWrap(True)
        self.log_preview_lbl.setStyleSheet('color: #8f9baa; font-size: 11px; font-family: monospace;')
        self.log_preview_lbl.hide()
        lay.addWidget(self.log_preview_lbl)

        self.retranslate()

    def _sync_cuda_availability(self) -> None:
        model = self.device_combo.model()
        if isinstance(model, QStandardItemModel):
            cuda_item = model.item(1)
            if cuda_item is not None:
                cuda_item.setEnabled(self._has_nvidia_gpu)
        if not self._has_nvidia_gpu and self.device_combo.currentData() == 'cuda':
            self.device_combo.setCurrentIndex(0)

    def selected_use_cuda(self) -> bool | None:
        choice = str(self.device_combo.currentData() or 'auto')
        if choice == 'cuda':
            return self._has_nvidia_gpu
        if choice == 'cpu':
            return False
        return self._has_nvidia_gpu

    def set_profile(self, profile_id: str) -> None:
        self._profile_id = profile_id or 'qwen3_asr'
        self.refresh()

    def retranslate(self) -> None:
        self.title_lbl.setText(tr('stt_runtime.section_title'))
        self.cancel_btn.setText(tr('stt_runtime.btn_cancel'))
        self.remove_btn.setText(tr('stt_runtime.btn_remove'))
        self.save_log_btn.setText(tr('stt_runtime.btn_save_error_log'))
        self.device_lbl.setText(tr('stt_runtime.device_label'))
        auto_label = (
            tr('stt_runtime.device_auto_cuda')
            if self._has_nvidia_gpu
            else tr('stt_runtime.device_auto_cpu')
        )
        cuda_label = (
            tr('stt_runtime.device_cuda')
            if self._has_nvidia_gpu
            else tr('stt_runtime.device_cuda_unavailable')
        )
        self.device_combo.setItemText(0, auto_label)
        self.device_combo.setItemText(1, cuda_label)
        self.device_combo.setItemText(2, tr('stt_runtime.device_cpu'))
        self._sync_cuda_availability()
        self.refresh()

    def refresh(self) -> None:
        busy = self._worker is not None and self._worker.isRunning()
        managed = read_stt_runtime_info(self._venv_dir)
        current_ready = is_current_python_stt_ready(self._profile_id)
        uv_available = (self._uv_bin is not None) or (find_uv_binary() is not None)
        target_dir = stt_venv_dir() if self._venv_dir is None else self._venv_dir

        self.progress.setVisible(busy)
        self.cancel_btn.setVisible(busy)

        if busy:
            self.badge_lbl.setText(tr('stt_runtime.badge_installing'))
            self.badge_lbl.setStyleSheet(
                'background: #233856; color: #7db4ff; padding: 2px 7px; border-radius: 9px; font-size: 11px; font-weight: 600;'
            )
            self.setup_btn.setVisible(False)
            self.remove_btn.setVisible(False)
            return

        if managed is not None:
            dev = str(managed.get('device', 'cpu')).upper()
            self.badge_lbl.setText(tr('stt_runtime.badge_ready_managed', device=dev))
            self.badge_lbl.setStyleSheet(
                'background: #173a2b; color: #5ce1a3; padding: 2px 7px; border-radius: 9px; font-size: 11px; font-weight: 600;'
            )
            self.info_lbl.setText(tr('stt_runtime.info_managed', path=str(target_dir)))
            self.setup_btn.setText(tr('stt_runtime.btn_reinstall'))
            self.setup_btn.setEnabled(uv_available)
            self.setup_btn.setVisible(True)
            self.remove_btn.setVisible(True)
        elif current_ready:
            self.badge_lbl.setText(tr('stt_runtime.badge_ready_python'))
            self.badge_lbl.setStyleSheet(
                'background: #173a2b; color: #5ce1a3; padding: 2px 7px; border-radius: 9px; font-size: 11px; font-weight: 600;'
            )
            self.info_lbl.setText(tr('stt_runtime.info_python'))
            self.setup_btn.setVisible(False)
            self.remove_btn.setVisible(False)
        else:
            self.badge_lbl.setText(tr('stt_runtime.badge_not_installed'))
            self.badge_lbl.setStyleSheet(
                'background: #2b3340; color: #aeb9c8; padding: 2px 7px; border-radius: 9px; font-size: 11px; font-weight: 600;'
            )
            self.info_lbl.setText(
                tr('stt_runtime.info_missing') if uv_available else tr('stt_runtime.info_no_uv')
            )
            self.setup_btn.setText(tr('stt_runtime.btn_setup'))
            self.setup_btn.setEnabled(uv_available)
            self.setup_btn.setVisible(True)
            self.remove_btn.setVisible(False)

    def _on_setup_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._last_error_logs = []
        self.save_log_btn.hide()
        self.progress.setRange(0, 0)
        self.status_lbl.setText(tr('stt_runtime.stage_venv'))
        self.status_lbl.setStyleSheet('color: #b7c4d6; font-size: 12px;')
        self.status_lbl.show()
        self.log_preview_lbl.setText('')
        self.log_preview_lbl.hide()
        worker = SttRuntimeSetupWorker(
            self._profile_id,
            venv_dir=self._venv_dir,
            uv_bin=self._uv_bin,
            use_cuda=self.selected_use_cuda(),
            runner=self._runner,
            parent=self,
        )
        worker.progress.connect(self._on_progress)
        worker.log_line.connect(self._on_log_line)
        worker.finished_ok.connect(self._on_finished)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        self._worker = worker
        self.refresh()
        worker.start()

    def _on_log_line(self, line: str) -> None:
        self._last_error_logs.append(line)
        self.log_preview_lbl.setText(line[-140:])
        self.log_preview_lbl.show()

    def save_error_log(self, path: Path) -> Path:
        return write_error_log_txt(path, 'LiveDeck STT Runtime Setup Error Log', self._last_error_logs)

    def _on_save_log_clicked(self) -> None:
        selected, _ = QFileDialog.getSaveFileName(
            self,
            tr('stt_runtime.save_error_log_title'),
            'livedeck-stt-runtime-error.txt',
            'Text Files (*.txt);;All Files (*)',
        )
        if selected:
            saved = self.save_error_log(Path(selected))
            self.log_preview_lbl.setText(tr('stt_runtime.error_log_saved', path=str(saved)))
            self.log_preview_lbl.show()

    def _on_cancel_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()

    def _on_remove_clicked(self) -> None:
        remove_stt_runtime(self._venv_dir)
        self.save_log_btn.hide()
        self.log_preview_lbl.hide()
        self.status_lbl.setText(tr('stt_runtime.status_removed'))
        self.status_lbl.setStyleSheet('color: #b7c4d6; font-size: 12px;')
        self.status_lbl.show()
        self.refresh()
        self.runtime_changed.emit()

    def _on_progress(self, _pct: int, stage: str) -> None:
        key = f'stt_runtime.stage_{stage}'
        self.status_lbl.setText(tr(key))
        self.status_lbl.show()

    def _on_finished(self, _py_path: str) -> None:
        self._worker = None
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        self.save_log_btn.hide()
        self.log_preview_lbl.hide()
        self.status_lbl.setText(tr('stt_runtime.stage_done'))
        self.status_lbl.setStyleSheet('color: #5ce1a3; font-size: 12px;')
        self.status_lbl.show()
        self.refresh()
        self.runtime_changed.emit()

    def _on_failed(self, error: str) -> None:
        if self._worker is not None and self._worker.log_lines:
            self._last_error_logs = list(self._worker.log_lines)
        elif not self._last_error_logs:
            self._last_error_logs = [f'ERROR: {error}']
        self._worker = None
        self.progress.setRange(0, 100)
        self.status_lbl.setText(tr('stt_runtime.status_failed', error=error))
        self.status_lbl.setStyleSheet('color: #ff627d; font-size: 12px;')
        self.status_lbl.show()
        self.save_log_btn.show()
        self.refresh()

    def _on_cancelled(self) -> None:
        self._worker = None
        self.progress.setRange(0, 100)
        self.save_log_btn.hide()
        self.log_preview_lbl.hide()
        self.status_lbl.setText(tr('stt_runtime.status_cancelled'))
        self.status_lbl.setStyleSheet('color: #f0b84c; font-size: 12px;')
        self.status_lbl.show()
        self.refresh()


class ExternalSttServerWidget(QFrame):
    """Form widget for OpenAI-compatible external STT server settings & optional local launcher."""

    settings_changed = Signal()

    def __init__(
        self,
        storage,
        parent=None,
        *,
        server_manager: ExternalSttServerManager | None = None,
        connection_tester: Callable[[str, str], tuple[bool, int, str]] | None = None,
    ):
        super().__init__(parent)
        self.storage = storage
        self._owns_manager = server_manager is None
        self.server_manager = server_manager if server_manager is not None else ExternalSttServerManager(self)
        self._connection_tester = connection_tester or test_external_stt_connection
        self._test_thread: _ExternalSttTestThread | None = None

        self.setStyleSheet(
            'QFrame { background: #1a212b; border: 1px solid #2b3544; border-radius: 7px; }'
            'QLabel { border: none; background: transparent; }'
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        self.title_lbl = QLabel()
        self.title_lbl.setStyleSheet('font-weight: 600;')
        lay.addWidget(self.title_lbl)

        self.desc_lbl = QLabel()
        self.desc_lbl.setWordWrap(True)
        self.desc_lbl.setStyleSheet('color: #8f9baa; font-size: 12px;')
        lay.addWidget(self.desc_lbl)

        form = QFormLayout()
        form.setSpacing(6)
        self.url_input = QLineEdit(str(storage.value('stt/api_base_url', '') or ''))
        self.model_input = QLineEdit(str(storage.value('stt/api_model', 'whisper-1') or 'whisper-1'))
        self.key_input = QLineEdit(
            resolve_secret('LIVEDECK_STT_API_KEY', STT_API_KEY_NAME, legacy_storage=storage, legacy_key='stt/api_key')
        )
        self.key_input.setEchoMode(QLineEdit.EchoMode.Password)

        self.url_lbl = QLabel()
        self.model_lbl = QLabel()
        self.key_lbl = QLabel()
        form.addRow(self.url_lbl, self.url_input)
        form.addRow(self.model_lbl, self.model_input)
        form.addRow(self.key_lbl, self.key_input)
        lay.addLayout(form)

        test_row = QHBoxLayout()
        self.test_btn = QPushButton()
        self.test_btn.clicked.connect(self._run_connection_test)
        test_row.addWidget(self.test_btn)
        self.test_status = QLabel('')
        self.test_status.setWordWrap(True)
        test_row.addWidget(self.test_status, 1)
        lay.addLayout(test_row)

        # Optional local server launcher section
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet('background: #2b3544; border: none; max-height: 1px;')
        lay.addWidget(sep)

        self.launcher_title = QLabel()
        self.launcher_title.setStyleSheet('font-weight: 600; font-size: 12px;')
        lay.addWidget(self.launcher_title)

        lform = QFormLayout()
        lform.setSpacing(6)
        self.cmd_input = QLineEdit(str(storage.value('stt/server_command', '') or ''))
        self.cmd_lbl = QLabel()
        lform.addRow(self.cmd_lbl, self.cmd_input)
        lay.addLayout(lform)

        self.autostart_check = QCheckBox()
        self.autostart_check.setChecked(bool(storage.value('stt/server_autostart', False, type=bool)))
        lay.addWidget(self.autostart_check)

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)
        self.start_btn = QPushButton()
        self.start_btn.clicked.connect(self._on_start_server)
        ctrl_row.addWidget(self.start_btn)
        self.stop_btn = QPushButton()
        self.stop_btn.clicked.connect(self._on_stop_server)
        ctrl_row.addWidget(self.stop_btn)
        self.state_badge = QLabel()
        self.state_badge.setStyleSheet(
            'padding: 2px 7px; border-radius: 9px; font-size: 11px; font-weight: 600;'
        )
        ctrl_row.addWidget(self.state_badge)
        ctrl_row.addStretch(1)
        lay.addLayout(ctrl_row)

        self.log_lbl = QLabel('')
        self.log_lbl.setWordWrap(True)
        self.log_lbl.setStyleSheet('color: #8f9baa; font-size: 11px; font-family: monospace;')
        self.log_lbl.hide()
        lay.addWidget(self.log_lbl)

        self.server_manager.state_changed.connect(self._on_server_state)
        self.server_manager.log_line.connect(self._on_server_log)
        self.server_manager.error_occurred.connect(self._on_server_error)

        for widget in (self.url_input, self.model_input, self.key_input, self.cmd_input):
            widget.editingFinished.connect(self.settings_changed.emit)
        self.autostart_check.toggled.connect(lambda _v: self.settings_changed.emit())

        self.retranslate()
        self._on_server_state(self.server_manager.state)

    def load_from_storage(self) -> None:
        self.url_input.setText(str(self.storage.value('stt/api_base_url', '') or ''))
        self.model_input.setText(str(self.storage.value('stt/api_model', 'whisper-1') or 'whisper-1'))
        self.key_input.setText(
            resolve_secret('LIVEDECK_STT_API_KEY', STT_API_KEY_NAME, legacy_storage=self.storage, legacy_key='stt/api_key')
        )
        self.cmd_input.setText(str(self.storage.value('stt/server_command', '') or ''))
        self.autostart_check.setChecked(bool(self.storage.value('stt/server_autostart', False, type=bool)))

    def save_to_storage(self) -> None:
        self.storage.setValue('stt/api_base_url', self.url_input.text().strip())
        self.storage.setValue('stt/api_model', self.model_input.text().strip() or 'whisper-1')
        save_secret(STT_API_KEY_NAME, self.key_input.text().strip())
        if self.storage.value('stt/api_key', ''):
            self.storage.remove('stt/api_key')
        self.storage.setValue('stt/server_command', self.cmd_input.text().strip())
        self.storage.setValue('stt/server_autostart', self.autostart_check.isChecked())

    def api_base_url(self) -> str:
        return self.url_input.text().strip()

    def api_model(self) -> str:
        return self.model_input.text().strip() or 'whisper-1'

    def api_key(self) -> str:
        return self.key_input.text().strip()

    def server_command(self) -> str:
        return self.cmd_input.text().strip()

    def server_autostart(self) -> bool:
        return self.autostart_check.isChecked()

    def retranslate(self) -> None:
        self.title_lbl.setText(tr('stt_runtime.ext_section_title'))
        self.desc_lbl.setText(tr('stt_runtime.ext_desc'))
        self.url_lbl.setText(tr('stt_runtime.ext_url_label'))
        self.url_input.setPlaceholderText(tr('stt_runtime.ext_url_placeholder'))
        self.model_lbl.setText(tr('stt_runtime.ext_model_label'))
        self.model_input.setPlaceholderText(tr('stt_runtime.ext_model_placeholder'))
        self.key_lbl.setText(tr('stt_runtime.ext_key_label'))
        self.key_input.setPlaceholderText(tr('stt_runtime.ext_key_placeholder'))
        self.test_btn.setText(tr('stt_runtime.ext_test_btn'))
        self.launcher_title.setText(tr('stt_runtime.ext_launcher_title'))
        self.cmd_lbl.setText(tr('stt_runtime.ext_cmd_label'))
        self.cmd_input.setPlaceholderText(tr('stt_runtime.ext_cmd_placeholder'))
        self.autostart_check.setText(tr('stt_runtime.ext_autostart_check'))
        self.start_btn.setText(tr('stt_runtime.ext_btn_start'))
        self.stop_btn.setText(tr('stt_runtime.ext_btn_stop'))
        self._on_server_state(self.server_manager.state)

    def _run_connection_test(self) -> None:
        url = self.api_base_url()
        if not url:
            self.test_status.setStyleSheet('color: #ff627d;')
            self.test_status.setText(tr('stt_runtime.ext_test_fail', error='Base URL is empty.'))
            return
        if self._test_thread is not None and self._test_thread.isRunning():
            return
        self.test_btn.setEnabled(False)
        self.test_status.setStyleSheet('color: #b7c4d6;')
        self.test_status.setText(tr('stt_runtime.ext_testing'))
        thread = _ExternalSttTestThread(self._connection_tester, url, self.api_key(), self)
        thread.done.connect(self._on_test_done)
        self._test_thread = thread
        thread.start()

    def _on_test_done(self, ok: bool, ms: int, error: str) -> None:
        self.test_btn.setEnabled(True)
        if ok:
            self.test_status.setStyleSheet('color: #5ce1a3;')
            self.test_status.setText(tr('stt_runtime.ext_test_ok', ms=ms))
        else:
            self.test_status.setStyleSheet('color: #ff627d;')
            self.test_status.setText(tr('stt_runtime.ext_test_fail', error=error))

    def _on_start_server(self) -> None:
        self.server_manager.start(self.server_command(), base_url=self.api_base_url())

    def _on_stop_server(self) -> None:
        self.server_manager.stop()

    def _on_server_state(self, state: str) -> None:
        running = state in ('starting', 'running')
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        styles = {
            'stopped': 'background: #2b3340; color: #aeb9c8;',
            'starting': 'background: #233856; color: #7db4ff;',
            'running': 'background: #173a2b; color: #5ce1a3;',
            'error': 'background: #442029; color: #ff627d;',
        }
        self.state_badge.setText(tr(f'stt_runtime.ext_state_{state}'))
        self.state_badge.setStyleSheet(
            f'{styles.get(state, styles["stopped"])} padding: 2px 7px; border-radius: 9px; font-size: 11px; font-weight: 600;'
        )

    def _on_server_log(self, line: str) -> None:
        self.log_lbl.setText(line[-140:])
        self.log_lbl.show()

    def _on_server_error(self, message: str) -> None:
        self.log_lbl.setText(message)
        self.log_lbl.setStyleSheet('color: #ff627d; font-size: 11px;')
        self.log_lbl.show()


class SttSmokeTestWidget(QFrame):
    """One-click STT transcription test using a bundled short WAV clip (independent of mic)."""

    def __init__(
        self,
        config_provider: Callable[[], dict],
        parent: QWidget | None = None,
        *,
        worker_factory: Callable[..., SttSmokeTestWorker] | None = None,
    ):
        super().__init__(parent)
        self._config_provider = config_provider
        self._worker_factory = worker_factory or SttSmokeTestWorker
        self._worker: SttSmokeTestWorker | None = None
        self._last_error_log = ''

        self.setStyleSheet(
            'QFrame { background: #1a212b; border: 1px solid #2b3544; border-radius: 7px; }'
            'QLabel { border: none; background: transparent; }'
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        head = QHBoxLayout()
        head.setSpacing(8)
        self.title_lbl = QLabel()
        self.title_lbl.setStyleSheet('font-weight: 600;')
        head.addWidget(self.title_lbl)
        head.addStretch(1)
        self.run_btn = QPushButton()
        self.run_btn.clicked.connect(self._on_run_clicked)
        head.addWidget(self.run_btn)
        self.save_log_btn = QPushButton()
        self.save_log_btn.clicked.connect(self._on_save_error_log)
        self.save_log_btn.hide()
        head.addWidget(self.save_log_btn)
        lay.addLayout(head)

        self.desc_lbl = QLabel()
        self.desc_lbl.setWordWrap(True)
        self.desc_lbl.setStyleSheet('color: #8f9baa; font-size: 12px;')
        lay.addWidget(self.desc_lbl)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.progress.hide()
        lay.addWidget(self.progress)

        self.result_lbl = QLabel('')
        self.result_lbl.setWordWrap(True)
        self.result_lbl.setStyleSheet('font-size: 12px;')
        self.result_lbl.hide()
        lay.addWidget(self.result_lbl)

        self.retranslate()

    def retranslate(self) -> None:
        self.title_lbl.setText(tr('stt_test.title'))
        self.desc_lbl.setText(tr('stt_test.desc'))
        self.save_log_btn.setText(tr('stt_runtime.btn_save_error_log'))
        running = self._worker is not None and self._worker.isRunning()
        self.run_btn.setText(tr('stt_test.btn_cancel') if running else tr('stt_test.btn_run'))

    def stop(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(2000)

    def _on_run_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self.run_btn.setEnabled(False)
            self.result_lbl.setStyleSheet('color: #8f9baa; font-size: 12px;')
            self.result_lbl.setText(tr('stt_test.cancelling'))
            self.result_lbl.show()
            return

        cfg = dict(self._config_provider() or {})
        self._last_error_log = ''
        self.save_log_btn.hide()
        self.progress.show()
        self.result_lbl.setStyleSheet('color: #7db4ff; font-size: 12px;')
        self.result_lbl.setText(tr('stt_test.running'))
        self.result_lbl.show()
        self.run_btn.setText(tr('stt_test.btn_cancel'))

        worker = self._worker_factory(parent=self, **cfg)
        self._worker = worker
        worker.finished_ok.connect(self._on_finished_ok)
        worker.failed.connect(self._on_failed)
        worker.start()

    def _on_finished_ok(self, payload: dict) -> None:
        self.progress.hide()
        self.run_btn.setEnabled(True)
        self.run_btn.setText(tr('stt_test.btn_run'))
        text = str(payload.get('text', '') or '').strip()
        load_s = float(payload.get('model_load_ms', 0)) / 1000.0
        decode_s = float(payload.get('decode_ms', 0)) / 1000.0
        if text:
            self.result_lbl.setStyleSheet('color: #5ce1a3; font-size: 12px;')
            self.result_lbl.setText(
                tr('stt_test.ok', text=text, load_s=f'{load_s:.1f}', decode_s=f'{decode_s:.2f}')
            )
        else:
            self.result_lbl.setStyleSheet('color: #fcb700; font-size: 12px;')
            self.result_lbl.setText(
                tr('stt_test.empty', load_s=f'{load_s:.1f}', decode_s=f'{decode_s:.2f}')
            )
        self.result_lbl.show()

    def _on_failed(self, summary: str, full_log: str) -> None:
        self.progress.hide()
        self.run_btn.setEnabled(True)
        self.run_btn.setText(tr('stt_test.btn_run'))
        self._last_error_log = full_log or summary
        if summary == 'Cancelled':
            self.result_lbl.setStyleSheet('color: #8f9baa; font-size: 12px;')
            self.result_lbl.setText(tr('stt_test.cancelled'))
        else:
            self.result_lbl.setStyleSheet('color: #ff627d; font-size: 12px;')
            self.result_lbl.setText(tr('stt_test.fail', error=summary))
            if self._last_error_log:
                self.save_log_btn.show()
        self.result_lbl.show()

    def _on_save_error_log(self) -> None:
        if not self._last_error_log:
            return
        dest, _ = QFileDialog.getSaveFileName(
            self,
            tr('stt_runtime.save_error_log_title'),
            'livedeck-stt-test-error.txt',
            'Text Files (*.txt);;All Files (*)',
        )
        if not dest:
            return
        try:
            write_error_log_txt(Path(dest), 'STT Smoke Test Error Log', self._last_error_log.splitlines())
            self.result_lbl.setStyleSheet('color: #5ce1a3; font-size: 12px;')
            self.result_lbl.setText(tr('stt_runtime.error_log_saved', path=dest))
        except OSError as exc:
            self.result_lbl.setStyleSheet('color: #ff627d; font-size: 12px;')
            self.result_lbl.setText(tr('stt_test.fail', error=str(exc)))
