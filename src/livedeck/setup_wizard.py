"""First-run guided setup wizard: language, LLM API, STT models, audio level check, and workspace."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import os
from pathlib import Path
import re
import shutil
from subprocess import SubprocessError
from time import monotonic_ns

import httpx
from openai import APIError, AsyncOpenAI, DefaultAsyncHttpxClient
from PySide6.QtCore import QEvent, QObject, Qt, QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .audio import AudioLevelMonitor, PlaybackStream, list_playback_streams, list_sources
from .i18n import STT_LANGUAGE_CHOICES, get_language, set_language, tr
from .secrets import LLM_API_KEY_NAME, resolve_secret, save_secret
from .llm import (
    LLMConfig,
    THINKING_MODES,
    THINKING_WARN_MODES,
    read_thinking_mode_from_storage,
)
from .model_manager import get_model_spec, list_models
from .model_manager_view import ModelManagerWidget
from .paths import repo_root, workspaces_dir
from .sample_catalog import default_sample_for_language, import_sample_workspace, list_sample_workspaces
from .stt import DEFAULT_ASR_BACKEND, list_asr_backends
from .stt_runtime_view import ExternalSttServerWidget, SttRuntimeWidget, SttSmokeTestWidget
from .workspace import Workspace, WorkspaceConfig

_SLUG_RE = re.compile(r'[^a-zA-Z0-9_-]+')


def needs_initial_setup(storage) -> bool:
    """Return True only for a fresh install where setup has not completed and no LLM config exists."""
    if storage.value('setup/completed', False, type=bool):
        return False
    has_llm = bool(str(storage.value('llm/model', '') or '').strip()) or bool(
        str(storage.value('llm/url', '') or '').strip()
    )
    return not has_llm


def _default_connection_test(url: str, model: str, api_key: str) -> tuple[bool, int, str]:
    """Run a minimal chat completion ping to verify LLM endpoint reachability."""
    t0 = monotonic_ns()
    cfg = LLMConfig(base_url=url, model=model, api_key=api_key, timeout_s=12.0)

    async def _ping() -> None:
        async with AsyncOpenAI(
            base_url=cfg.base_url,
            api_key=cfg.api_key or os.getenv('LIVEDECK_LLM_API_KEY', '') or 'EMPTY',
            max_retries=0,
            timeout=cfg.timeout_s,
            http_client=DefaultAsyncHttpxClient(follow_redirects=False),
        ) as client:
            await client.chat.completions.create(
                model=cfg.model,
                max_tokens=4,
                messages=[{'role': 'user', 'content': 'ping'}],
            )

    try:
        asyncio.run(_ping())
        return True, int((monotonic_ns() - t0) // 1_000_000), ''
    except (APIError, httpx.HTTPError, ValueError, OSError) as exc:
        return False, int((monotonic_ns() - t0) // 1_000_000), str(exc)


class _WizardConnectionTestThread(QThread):
    done = Signal(bool, int, str)

    def __init__(self, tester, url: str, model: str, api_key: str, parent=None):
        super().__init__(parent)
        self._tester = tester
        self._url = url
        self._model = model
        self._api_key = api_key

    def run(self) -> None:
        try:
            ok, ms, err = self._tester(self._url, self._model, self._api_key)
        except Exception as exc:
            self.done.emit(False, 0, str(exc))
        else:
            self.done.emit(bool(ok), int(ms), str(err))


class SetupWizard(QDialog):
    """5-step guided onboarding wizard reusable from first run, `--setup`, or Settings."""

    TOTAL_STEPS = 5

    def __init__(
        self,
        storage,
        parent=None,
        *,
        sources=list_sources,
        playback_streams=list_playback_streams,
        level_monitor: AudioLevelMonitor | None = None,
        connection_tester: Callable[[str, str, str], tuple[bool, int, str]] = _default_connection_test,
        models_root: Path | None = None,
        workspaces_root: Path | None = None,
        snapshot_download_fn=None,
    ):
        super().__init__(parent)
        self.storage = storage
        self._sources_fn = sources
        self._playback_fn = playback_streams
        self._level_monitor = level_monitor if level_monitor is not None else AudioLevelMonitor(self)
        self._connection_tester = connection_tester
        self._models_root = models_root
        self._workspaces_root = workspaces_root
        self._snapshot_download_fn = snapshot_download_fn
        self._conn_thread: _WizardConnectionTestThread | None = None
        self.created_workspace_path: Path | None = None

        saved_lang = str(self.storage.value('ui/language', '') or '').strip().lower()
        initial_lang = saved_lang if saved_lang in ('en', 'ja') else 'en'
        set_language(initial_lang)

        self.setModal(True)
        self.resize(680, 560)
        self.setStyleSheet(
            'QDialog { background: #161b22; color: #f1f3f6; }'
            'QScrollArea { background: #161b22; border: none; }'
            'QScrollArea > QWidget > QWidget { background: #161b22; }'
            'QLabel { color: #e2e8f0; background: transparent; }'
            'QRadioButton, QCheckBox { color: #e2e8f0; background: transparent; }'
            'QLineEdit, QComboBox { background: #1d242e; color: #f1f3f6; border: 1px solid #303a49;'
            ' border-radius: 6px; padding: 6px 8px; }'
            'QPushButton { background: #26303d; color: #f1f3f6; border: 1px solid #364355;'
            ' border-radius: 6px; padding: 6px 14px; }'
            'QPushButton:hover { background: #303d4e; }'
            'QPushButton[primary="true"] { background: #5a57d6; border-color: #6d6ae6; font-weight: bold; }'
            'QPushButton[primary="true"]:hover { background: #6b68e6; }'
            'QProgressBar { background: #1d242e; border: 1px solid #303a49; border-radius: 4px; text-align: center; }'
            'QProgressBar::chunk { background: #3dd68c; border-radius: 3px; }'
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 18, 22, 18)
        outer.setSpacing(12)

        # Header
        self.step_label = QLabel()
        self.step_label.setStyleSheet('color: #a9baff; font-size: 13px; font-weight: bold;')
        outer.addWidget(self.step_label)

        self.step_progress = QProgressBar()
        self.step_progress.setRange(1, self.TOTAL_STEPS)
        self.step_progress.setTextVisible(False)
        self.step_progress.setFixedHeight(6)
        outer.addWidget(self.step_progress)

        self.stack = QStackedWidget()
        outer.addWidget(self.stack, 1)

        self._build_step1_language()
        self._build_step2_llm()
        self._build_step3_stt()
        self._build_step4_audio()
        self._build_step5_workspace()

        # Footer buttons
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.skip_btn = QPushButton()
        self.skip_btn.clicked.connect(self._on_skip)
        footer.addWidget(self.skip_btn)
        footer.addStretch(1)
        self.back_btn = QPushButton()
        self.back_btn.clicked.connect(self._go_back)
        footer.addWidget(self.back_btn)
        self.next_btn = QPushButton()
        self.next_btn.setProperty('primary', True)
        self.next_btn.clicked.connect(self._go_next)
        footer.addWidget(self.next_btn)
        outer.addLayout(footer)

        self._level_monitor.levels.connect(self._on_audio_levels)
        self._level_monitor.failed.connect(self._on_audio_monitor_failed)

        self._retranslate()
        self._set_step(0)

        class _NoWheelFilter(QObject):
            def eventFilter(self, watched, event):
                if event.type() == QEvent.Type.Wheel:
                    event.ignore()
                    return True
                return super().eventFilter(watched, event)

        self._no_wheel_filter = _NoWheelFilter(self)
        for widget in (*self.findChildren(QComboBox), *self.findChildren(QSpinBox)):
            widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            widget.installEventFilter(self._no_wheel_filter)

    # ------------------------------------------------------------------
    # Step builders
    # ------------------------------------------------------------------
    def _build_step1_language(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 8, 0, 8)
        lay.setSpacing(12)
        self.s1_desc = QLabel()
        self.s1_desc.setWordWrap(True)
        lay.addWidget(self.s1_desc)

        self.lang_group = QButtonGroup(self)
        self.lang_ja_radio = QRadioButton()
        self.lang_en_radio = QRadioButton()
        self.lang_group.addButton(self.lang_ja_radio)
        self.lang_group.addButton(self.lang_en_radio)
        for rb in (self.lang_ja_radio, self.lang_en_radio):
            rb.setStyleSheet('font-size: 15px; padding: 8px;')
            lay.addWidget(rb)

        cur_lang = get_language()
        if cur_lang == 'ja':
            self.lang_ja_radio.setChecked(True)
        else:
            self.lang_en_radio.setChecked(True)

        self.lang_ja_radio.toggled.connect(lambda checked: checked and self._apply_language('ja'))
        self.lang_en_radio.toggled.connect(lambda checked: checked and self._apply_language('en'))
        lay.addStretch(1)
        self.stack.addWidget(page)

    def _build_step2_llm(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 8, 0, 8)
        lay.setSpacing(10)
        self.s2_desc = QLabel()
        self.s2_desc.setWordWrap(True)
        lay.addWidget(self.s2_desc)

        form = QFormLayout()
        form.setSpacing(10)
        self.llm_url = QLineEdit(str(self.storage.value('llm/url', 'http://localhost:11434/v1') or ''))
        self.llm_key = QLineEdit(
            resolve_secret('LIVEDECK_LLM_API_KEY', LLM_API_KEY_NAME, legacy_storage=self.storage, legacy_key='llm/api_key')
        )
        self.llm_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.llm_model = QLineEdit(str(self.storage.value('llm/model', '') or ''))
        self.llm_thinking_mode = QComboBox()
        for mode in THINKING_MODES:
            self.llm_thinking_mode.addItem('', mode)
        saved_thinking = read_thinking_mode_from_storage(self.storage)
        self.llm_thinking_mode.setCurrentIndex(max(0, self.llm_thinking_mode.findData(saved_thinking)))
        self.llm_thinking_mode.currentIndexChanged.connect(self._sync_thinking_warning)

        self.llm_thinking_warn = QLabel('')
        self.llm_thinking_warn.setWordWrap(True)
        self.llm_thinking_warn.setStyleSheet('color: #fcb700; font-size: 12px;')
        self.llm_thinking_warn.hide()

        self.s2_url_lbl = QLabel()
        self.s2_key_lbl = QLabel()
        self.s2_model_lbl = QLabel()
        self.s2_thinking_lbl = QLabel()
        form.addRow(self.s2_url_lbl, self.llm_url)
        form.addRow(self.s2_key_lbl, self.llm_key)
        form.addRow(self.s2_model_lbl, self.llm_model)
        form.addRow(self.s2_thinking_lbl, self.llm_thinking_mode)
        form.addRow('', self.llm_thinking_warn)
        lay.addLayout(form)

        test_row = QHBoxLayout()
        self.llm_test_btn = QPushButton()
        self.llm_test_btn.clicked.connect(self._run_llm_test)
        test_row.addWidget(self.llm_test_btn)
        self.llm_test_status = QLabel('')
        self.llm_test_status.setWordWrap(True)
        test_row.addWidget(self.llm_test_status, 1)
        lay.addLayout(test_row)
        lay.addStretch(1)
        self.stack.addWidget(page)

    def _build_step3_stt(self) -> None:
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.viewport().setStyleSheet('background: #161b22;')
        page = QWidget()
        page.setStyleSheet('background: #161b22;')
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 8, 8, 8)
        lay.setSpacing(10)

        self.s3_desc = QLabel()
        self.s3_desc.setWordWrap(True)
        lay.addWidget(self.s3_desc)

        lang_form = QFormLayout()
        lang_form.setSpacing(8)
        self.stt_lang = QComboBox()
        saved_stt_lang = str(self.storage.value('stt/language', 'auto') or 'auto')
        for code in STT_LANGUAGE_CHOICES:
            self.stt_lang.addItem(tr(f'stt_lang.{code}'), code)
        self.stt_lang.setCurrentIndex(max(0, self.stt_lang.findData(saved_stt_lang)))
        self.s3_lang_lbl = QLabel()
        lang_form.addRow(self.s3_lang_lbl, self.stt_lang)
        lay.addLayout(lang_form)

        # 2-mode STT selector: Local (auto-setup) vs External Server / API (URL)
        saved_backend = str(self.storage.value('dev/stt_backend', DEFAULT_ASR_BACKEND) or DEFAULT_ASR_BACKEND)
        self.stt_mode_group = QButtonGroup(self)
        self.stt_mode_local = QRadioButton()
        self.stt_mode_external = QRadioButton()
        self.stt_mode_group.addButton(self.stt_mode_local)
        self.stt_mode_group.addButton(self.stt_mode_external)
        mode_row = QHBoxLayout()
        mode_row.setSpacing(16)
        mode_row.addWidget(self.stt_mode_local)
        mode_row.addWidget(self.stt_mode_external)
        mode_row.addStretch(1)
        lay.addLayout(mode_row)

        # Panel A: Local STT (backend selector + uv runtime auto-setup + model manager)
        self.local_stt_container = QWidget()
        local_lay = QVBoxLayout(self.local_stt_container)
        local_lay.setContentsMargins(0, 4, 0, 0)
        local_lay.setSpacing(8)

        backend_form = QFormLayout()
        backend_form.setSpacing(8)
        self.stt_local_model = QComboBox()
        for spec in list_models():
            self.stt_local_model.addItem(f'{spec.repo_id} ({spec.backend_id})', spec.id)
        saved_local_model = str(self.storage.value('stt/local_model', '') or '').strip()
        if not saved_local_model:
            for spec in list_models():
                if spec.backend_id == saved_backend:
                    saved_local_model = spec.id
                    break
        if saved_local_model:
            self.stt_local_model.setCurrentIndex(max(0, self.stt_local_model.findData(saved_local_model)))
        self.s3_backend_lbl = QLabel()
        backend_form.addRow(self.s3_backend_lbl, self.stt_local_model)
        local_lay.addLayout(backend_form)

        def _selected_local_backend() -> str:
            mid = str(self.stt_local_model.currentData() or '')
            try:
                return get_model_spec(mid).backend_id
            except ValueError:
                return DEFAULT_ASR_BACKEND

        self.stt_runtime_widget = SttRuntimeWidget(
            self.local_stt_container,
            profile_id=_selected_local_backend(),
        )
        self.stt_local_model.currentIndexChanged.connect(
            lambda _i: self.stt_runtime_widget.set_profile(_selected_local_backend())
        )
        local_lay.addWidget(self.stt_runtime_widget)

        self.model_manager = ModelManagerWidget(
            self.local_stt_container,
            models_root=self._models_root,
            snapshot_download_fn=self._snapshot_download_fn,
        )
        local_lay.addWidget(self.model_manager)
        lay.addWidget(self.local_stt_container)

        # Panel B: External STT Server / API (URL + optional local server launcher)
        self.external_stt_widget = ExternalSttServerWidget(self.storage, page)
        lay.addWidget(self.external_stt_widget)

        # Panel C: One-click STT smoke test (bundled audio, independent of mic)
        self.stt_smoke_test = SttSmokeTestWidget(self._current_stt_smoke_config, page)
        lay.addWidget(self.stt_smoke_test)

        def _sync_stt_mode() -> None:
            is_ext = self.stt_mode_external.isChecked()
            self.local_stt_container.setVisible(not is_ext)
            self.external_stt_widget.setVisible(is_ext)

        self.stt_mode_local.toggled.connect(lambda _v: _sync_stt_mode())
        self.stt_mode_external.toggled.connect(lambda _v: _sync_stt_mode())
        if saved_backend == 'openai_api':
            self.stt_mode_external.setChecked(True)
        else:
            self.stt_mode_local.setChecked(True)
        _sync_stt_mode()

        lay.addStretch(1)
        scroll.setWidget(page)
        self.stack.addWidget(scroll)

    def _build_step4_audio(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 8, 0, 8)
        lay.setSpacing(10)

        self.s4_desc = QLabel()
        self.s4_desc.setWordWrap(True)
        lay.addWidget(self.s4_desc)

        form = QFormLayout()
        form.setSpacing(8)
        self.audio_monitor = QComboBox()
        self.audio_mic = QComboBox()
        self.s4_mon_lbl = QLabel()
        self.s4_mic_lbl = QLabel()
        form.addRow(self.s4_mon_lbl, self.audio_monitor)
        form.addRow(self.s4_mic_lbl, self.audio_mic)

        btn_row = QHBoxLayout()
        self.audio_refresh_btn = QPushButton()
        self.audio_refresh_btn.clicked.connect(self.refresh_audio_devices)
        btn_row.addWidget(self.audio_refresh_btn)
        self.audio_test_btn = QPushButton()
        self.audio_test_btn.clicked.connect(self._toggle_audio_test)
        btn_row.addWidget(self.audio_test_btn)
        btn_row.addStretch(1)
        form.addRow('', btn_row)
        lay.addLayout(form)

        meter_box = QFrame()
        meter_box.setStyleSheet('QFrame { background: #1a212b; border: 1px solid #2b3544; border-radius: 7px; }')
        mlay = QFormLayout(meter_box)
        mlay.setContentsMargins(12, 10, 12, 10)
        mlay.setSpacing(8)
        self.s4_meter_mon_lbl = QLabel()
        self.s4_meter_mon_lbl.setStyleSheet('border: none; background: transparent;')
        self.s4_meter_mic_lbl = QLabel()
        self.s4_meter_mic_lbl.setStyleSheet('border: none; background: transparent;')
        self.meter_monitor = QProgressBar()
        self.meter_monitor.setRange(0, 100)
        self.meter_monitor.setTextVisible(False)
        self.meter_monitor.setFixedHeight(14)
        self.meter_mic = QProgressBar()
        self.meter_mic.setRange(0, 100)
        self.meter_mic.setTextVisible(False)
        self.meter_mic.setFixedHeight(14)
        mlay.addRow(self.s4_meter_mon_lbl, self.meter_monitor)
        mlay.addRow(self.s4_meter_mic_lbl, self.meter_mic)
        lay.addWidget(meter_box)

        self.s4_hint = QLabel()
        self.s4_hint.setStyleSheet('color: #8f9baa; font-size: 12px;')
        self.s4_hint.setWordWrap(True)
        lay.addWidget(self.s4_hint)

        self.s4_error = QLabel('')
        self.s4_error.setStyleSheet('color: #ff627d; font-size: 12px;')
        self.s4_error.setWordWrap(True)
        lay.addWidget(self.s4_error)
        lay.addStretch(1)
        self.stack.addWidget(page)
        self.refresh_audio_devices()

    def _build_step5_workspace(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 8, 0, 8)
        lay.setSpacing(10)

        self.s5_desc = QLabel()
        self.s5_desc.setWordWrap(True)
        lay.addWidget(self.s5_desc)

        self.ws_mode_group = QButtonGroup(self)
        self.ws_mode_sample = QRadioButton()
        self.ws_mode_new = QRadioButton()
        self.ws_mode_skip = QRadioButton()
        for rb in (self.ws_mode_sample, self.ws_mode_new, self.ws_mode_skip):
            self.ws_mode_group.addButton(rb)

        lay.addWidget(self.ws_mode_sample)
        self.ws_sample_form_widget = QWidget()
        sform = QVBoxLayout(self.ws_sample_form_widget)
        sform.setContentsMargins(20, 2, 0, 6)
        sform.setSpacing(6)
        self.ws_sample_hint = QLabel()
        self.ws_sample_hint.setWordWrap(True)
        self.ws_sample_hint.setStyleSheet('color: #8f9baa; font-size: 12px;')
        sform.addWidget(self.ws_sample_hint)
        sample_row = QFormLayout()
        sample_row.setSpacing(8)
        self.ws_sample_combo = QComboBox()
        for spec in list_sample_workspaces():
            self.ws_sample_combo.addItem(tr(f'demo.sample_name_{spec.lang}'), spec.sample_id)
        self.s5_sample_lbl = QLabel()
        sample_row.addRow(self.s5_sample_lbl, self.ws_sample_combo)
        sform.addLayout(sample_row)
        lay.addWidget(self.ws_sample_form_widget)

        lay.addWidget(self.ws_mode_new)
        self.ws_new_form_widget = QWidget()
        nform = QFormLayout(self.ws_new_form_widget)
        nform.setContentsMargins(20, 4, 0, 4)
        nform.setSpacing(8)
        self.ws_name_input = QLineEdit()
        self.ws_target_input = QLineEdit()
        self.s5_name_lbl = QLabel()
        self.s5_target_lbl = QLabel()
        nform.addRow(self.s5_name_lbl, self.ws_name_input)
        nform.addRow(self.s5_target_lbl, self.ws_target_input)
        lay.addWidget(self.ws_new_form_widget)

        lay.addWidget(self.ws_mode_skip)

        self.ws_mode_sample.toggled.connect(self.ws_sample_form_widget.setVisible)
        self.ws_mode_new.toggled.connect(self.ws_new_form_widget.setVisible)
        self.ws_mode_sample.setChecked(True)
        self.ws_new_form_widget.setVisible(False)

        self.s5_error = QLabel('')
        self.s5_error.setStyleSheet('color: #ff627d; font-size: 12px;')
        self.s5_error.setWordWrap(True)
        lay.addWidget(self.s5_error)
        lay.addStretch(1)
        self.stack.addWidget(page)

    # ------------------------------------------------------------------
    # Language & UI refresh
    # ------------------------------------------------------------------
    def _apply_language(self, lang: str) -> None:
        set_language(lang)
        self._retranslate()

    def _step_titles(self) -> tuple[str, ...]:
        return (
            tr('wizard.step1_title'),
            tr('wizard.step2_title'),
            tr('wizard.step3_title'),
            tr('wizard.step4_title'),
            tr('wizard.step5_title'),
        )

    def _retranslate(self) -> None:
        self.setWindowTitle(tr('wizard.window_title'))
        self.skip_btn.setText(tr('wizard.btn_skip'))
        self.back_btn.setText(tr('wizard.btn_back'))

        self.s1_desc.setText(tr('wizard.step1_desc'))
        self.lang_ja_radio.setText(tr('wizard.step1_ja'))
        self.lang_en_radio.setText(tr('wizard.step1_en'))

        self.s2_desc.setText(tr('wizard.step2_desc'))
        self.s2_url_lbl.setText(tr('wizard.step2_url_label'))
        self.s2_key_lbl.setText(tr('wizard.step2_key_label'))
        self.llm_key.setPlaceholderText(tr('wizard.step2_key_placeholder'))
        self.s2_model_lbl.setText(tr('wizard.step2_model_label'))
        self.s2_thinking_lbl.setText(tr('thinking.label'))
        self.llm_thinking_mode.setToolTip(tr('thinking.tooltip'))
        warn_tip = tr('thinking.warn_live')
        for idx, mode in enumerate(THINKING_MODES):
            self.llm_thinking_mode.setItemText(idx, tr(f'thinking.{mode}'))
            if mode in THINKING_WARN_MODES:
                self.llm_thinking_mode.setItemData(idx, QColor('#fcb700'), Qt.ItemDataRole.ForegroundRole)
                self.llm_thinking_mode.setItemData(idx, warn_tip, Qt.ItemDataRole.ToolTipRole)
            else:
                self.llm_thinking_mode.setItemData(idx, None, Qt.ItemDataRole.ForegroundRole)
                self.llm_thinking_mode.setItemData(idx, tr('thinking.tooltip'), Qt.ItemDataRole.ToolTipRole)
        self._sync_thinking_warning()
        self.llm_test_btn.setText(tr('wizard.step2_test_btn'))

        self.s3_desc.setText(tr('wizard.step3_desc'))
        self.s3_lang_lbl.setText(tr('wizard.step3_lang_label'))
        self.stt_mode_local.setText(tr('wizard.step3_mode_local'))
        self.stt_mode_external.setText(tr('wizard.step3_mode_external'))
        self.s3_backend_lbl.setText(tr('wizard.step3_local_model_label'))
        cur_stt = self.stt_lang.currentData()
        for idx, code in enumerate(STT_LANGUAGE_CHOICES):
            self.stt_lang.setItemText(idx, tr(f'stt_lang.{code}'))
        if cur_stt is not None:
            self.stt_lang.setCurrentIndex(max(0, self.stt_lang.findData(cur_stt)))
        self.stt_runtime_widget.retranslate()
        self.model_manager.retranslate()
        self.external_stt_widget.retranslate()
        self.stt_smoke_test.retranslate()

        self.s4_desc.setText(tr('wizard.step4_desc'))
        self.s4_mon_lbl.setText(tr('wizard.step4_monitor_label'))
        self.s4_mic_lbl.setText(tr('wizard.step4_mic_label'))
        self.audio_refresh_btn.setText(tr('wizard.step4_refresh_btn'))
        self._update_audio_test_btn_text()
        self.s4_meter_mon_lbl.setText(tr('wizard.step4_meter_monitor'))
        self.s4_meter_mic_lbl.setText(tr('wizard.step4_meter_mic'))
        self.s4_hint.setText(tr('wizard.step4_meter_hint'))
        for combo in (self.audio_monitor, self.audio_mic):
            if combo.count() > 0:
                combo.setItemText(0, tr('common.system_default'))

        self.s5_desc.setText(tr('wizard.step5_desc'))
        self.ws_mode_new.setText(tr('wizard.step5_mode_new'))
        self.ws_mode_sample.setText(tr('wizard.step5_mode_sample'))
        self.ws_mode_skip.setText(tr('wizard.step5_mode_skip'))
        self.ws_sample_hint.setText(tr('wizard.step5_sample_hint'))
        self.s5_sample_lbl.setText(tr('wizard.step5_sample_label'))
        chosen_lang = 'ja' if self.lang_ja_radio.isChecked() else 'en'
        default_sample = default_sample_for_language(chosen_lang).sample_id
        for idx, spec in enumerate(list_sample_workspaces()):
            self.ws_sample_combo.setItemText(idx, tr(f'demo.sample_name_{spec.lang}'))
        self.ws_sample_combo.setCurrentIndex(max(0, self.ws_sample_combo.findData(default_sample)))
        self.s5_name_lbl.setText(tr('wizard.step5_ws_name_label'))
        self.s5_target_lbl.setText(tr('wizard.step5_ws_target_label'))
        cur_ws_name = self.ws_name_input.text().strip()
        if not cur_ws_name or cur_ws_name in (
            tr('wizard.step5_ws_name_default', lang='en'),
            tr('wizard.step5_ws_name_default', lang='ja'),
        ):
            self.ws_name_input.setText(tr('wizard.step5_ws_name_default'))
        if not self.ws_target_input.text().strip():
            self.ws_target_input.setText(tr('wizard.step5_ws_target_default'))

        self._update_step_chrome()

    def _update_step_chrome(self) -> None:
        idx = self.stack.currentIndex()
        titles = self._step_titles()
        self.step_label.setText(
            tr('wizard.step_indicator', current=idx + 1, total=self.TOTAL_STEPS, title=titles[idx])
        )
        self.step_progress.setValue(idx + 1)
        self.back_btn.setEnabled(idx > 0)
        self.next_btn.setText(tr('wizard.btn_finish') if idx == self.TOTAL_STEPS - 1 else tr('wizard.btn_next'))

    def _set_step(self, index: int) -> None:
        if self.stack.currentIndex() == 3 and index != 3:
            self._stop_audio_test()
        self.stack.setCurrentIndex(max(0, min(self.TOTAL_STEPS - 1, index)))
        self._update_step_chrome()

    def _go_back(self) -> None:
        self._set_step(self.stack.currentIndex() - 1)

    def _go_next(self) -> None:
        if self.stack.currentIndex() < self.TOTAL_STEPS - 1:
            self._set_step(self.stack.currentIndex() + 1)
            return
        self._finish()

    # ------------------------------------------------------------------
    # Step 2: LLM connection test
    # ------------------------------------------------------------------
    def _sync_thinking_warning(self) -> None:
        mode = str(self.llm_thinking_mode.currentData() or 'off')
        is_warn = mode in THINKING_WARN_MODES
        if is_warn:
            self.llm_thinking_mode.setStyleSheet('color: #fcb700; font-weight: 600;')
            self.llm_thinking_mode.setToolTip(tr('thinking.warn_live'))
            self.llm_thinking_warn.setText(f'⚠ {tr("thinking.warn_live")}')
            self.llm_thinking_warn.show()
        else:
            self.llm_thinking_mode.setStyleSheet('')
            self.llm_thinking_mode.setToolTip(tr('thinking.tooltip'))
            self.llm_thinking_warn.hide()

    def _run_llm_test(self) -> None:
        url = self.llm_url.text().strip()
        model = self.llm_model.text().strip()
        if not url or not model:
            self.llm_test_status.setStyleSheet('color: #fcb700;')
            self.llm_test_status.setText(tr('wizard.step2_missing_fields'))
            return
        if self._conn_thread is not None and self._conn_thread.isRunning():
            return
        self.llm_test_btn.setEnabled(False)
        self.llm_test_status.setStyleSheet('color: #aab3bf;')
        self.llm_test_status.setText(tr('wizard.step2_testing'))
        thread = _WizardConnectionTestThread(
            self._connection_tester, url, model, self.llm_key.text().strip(), parent=self
        )
        thread.done.connect(self._on_llm_test_done)
        self._conn_thread = thread
        thread.start()

    def _on_llm_test_done(self, ok: bool, ms: int, err: str) -> None:
        self.llm_test_btn.setEnabled(True)
        if ok:
            self.llm_test_status.setStyleSheet('color: #3dd68c; font-weight: bold;')
            self.llm_test_status.setText(tr('wizard.step2_test_ok', ms=ms))
        else:
            self.llm_test_status.setStyleSheet('color: #ff627d;')
            self.llm_test_status.setText(tr('wizard.step2_test_fail', error=err))

    # ------------------------------------------------------------------
    # Step 4: Audio devices & level monitor
    # ------------------------------------------------------------------
    def refresh_audio_devices(self) -> None:
        self.s4_error.setText('')
        try:
            sources = self._sources_fn()
        except (ValueError, OSError, RuntimeError, SubprocessError) as exc:
            self.s4_error.setText(tr('wizard.step4_audio_error', error=str(exc)))
            sources = []
        try:
            streams = self._playback_fn()
        except (ValueError, OSError, RuntimeError, SubprocessError):
            streams = []

        for combo, is_mon, key, default in (
            (self.audio_monitor, True, 'audio/monitor', '@DEFAULT_MONITOR@'),
            (self.audio_mic, False, 'audio/mic', '@DEFAULT_SOURCE@'),
        ):
            selected = combo.currentData() or self.storage.value(key, default)
            combo.clear()
            combo.addItem(tr('common.system_default'), default)
            if is_mon:
                for st in streams:
                    combo.addItem(st.label, st)
            for src in sources:
                if src.monitor == is_mon:
                    combo.addItem(src.label, src.name)
            combo.setCurrentIndex(max(0, combo.findData(selected)))

    def _update_audio_test_btn_text(self) -> None:
        key = 'wizard.step4_test_stop' if self._level_monitor.running else 'wizard.step4_test_start'
        self.audio_test_btn.setText(tr(key))

    def _toggle_audio_test(self) -> None:
        if self._level_monitor.running:
            self._stop_audio_test()
            return
        self.s4_error.setText('')
        mon = self.audio_monitor.currentData() or '@DEFAULT_MONITOR@'
        mic = self.audio_mic.currentData() or '@DEFAULT_SOURCE@'
        try:
            self._level_monitor.start(mon, mic)
        except (ValueError, OSError, RuntimeError) as exc:
            self.s4_error.setText(tr('wizard.step4_audio_error', error=str(exc)))
        self._update_audio_test_btn_text()

    def _stop_audio_test(self) -> None:
        self._level_monitor.stop()
        self.meter_monitor.setValue(0)
        self.meter_mic.setValue(0)
        self._update_audio_test_btn_text()

    def _on_audio_levels(self, mon_lvl: float, mic_lvl: float) -> None:
        self.meter_monitor.setValue(max(0, min(100, int(round(mon_lvl * 100)))))
        self.meter_mic.setValue(max(0, min(100, int(round(mic_lvl * 100)))))

    def _on_audio_monitor_failed(self, msg: str) -> None:
        self.s4_error.setText(tr('wizard.step4_audio_error', error=msg))
        self._update_audio_test_btn_text()

    # ------------------------------------------------------------------
    # Step 5: Workspace creation & persistence
    # ------------------------------------------------------------------
    def _create_or_import_workspace(self) -> Path | None:
        if self.ws_mode_skip.isChecked():
            return None
        ws_root = workspaces_dir() if self._workspaces_root is None else Path(self._workspaces_root)
        ws_root.mkdir(parents=True, exist_ok=True)

        if self.ws_mode_sample.isChecked():
            sample_id = str(self.ws_sample_combo.currentData() or default_sample_for_language('ja').sample_id)
            return import_sample_workspace(sample_id, ws_root)

        name = self.ws_name_input.text().strip() or tr('wizard.step5_ws_name_default')
        target_id = _SLUG_RE.sub('-', self.ws_target_input.text().strip()).strip('-') or 'company-a'
        slug = _SLUG_RE.sub('-', target_id.lower()).strip('-') or 'workspace'
        dest = ws_root / slug
        suffix = 2
        while dest.exists():
            dest = ws_root / f'{slug}-{suffix}'
            suffix += 1
        Workspace.create(dest, WorkspaceConfig(name=name, target_id=target_id))
        return dest

    def _persist_settings(self, *, mark_completed: bool) -> None:
        chosen_lang = 'ja' if self.lang_ja_radio.isChecked() else 'en'
        set_language(chosen_lang)
        self.storage.setValue('ui/language', chosen_lang)
        if self.llm_url.text().strip():
            self.storage.setValue('llm/url', self.llm_url.text().strip())
        if self.llm_key.text().strip():
            save_secret(LLM_API_KEY_NAME, self.llm_key.text().strip())
        if self.storage.value('llm/api_key', ''):
            self.storage.remove('llm/api_key')
        if self.llm_model.text().strip():
            self.storage.setValue('llm/model', self.llm_model.text().strip())
        thinking_mode = str(self.llm_thinking_mode.currentData() or 'off')
        self.storage.setValue('llm/thinking_mode', thinking_mode)
        self.storage.setValue('llm/disable_thinking', thinking_mode == 'off')
        if self.stt_lang.currentData():
            self.storage.setValue('stt/language', self.stt_lang.currentData())
        if self.stt_mode_external.isChecked():
            self.storage.setValue('dev/stt_backend', 'openai_api')
        else:
            mid = str(self.stt_local_model.currentData() or '')
            if mid:
                self.storage.setValue('stt/local_model', mid)
                try:
                    self.storage.setValue('dev/stt_backend', get_model_spec(mid).backend_id)
                except ValueError:
                    self.storage.setValue('dev/stt_backend', DEFAULT_ASR_BACKEND)
        self.external_stt_widget.save_to_storage()

        mon = self.audio_monitor.currentData()
        if isinstance(mon, PlaybackStream):
            self.storage.remove('audio/monitor')
        elif mon:
            self.storage.setValue('audio/monitor', mon)
        if self.audio_mic.currentData():
            self.storage.setValue('audio/mic', self.audio_mic.currentData())
        if mark_completed:
            self.storage.setValue('setup/completed', True)
        self.storage.sync()

    def _finish(self) -> None:
        self.s5_error.setText('')
        self._stop_audio_test()
        try:
            ws_path = self._create_or_import_workspace()
        except Exception as exc:
            self.s5_error.setText(tr('wizard.step5_ws_error', error=str(exc)))
            return
        self.created_workspace_path = ws_path
        self._persist_settings(mark_completed=True)
        self.accept()

    def _on_skip(self) -> None:
        self._stop_audio_test()
        self.storage.setValue('setup/completed', True)
        self.storage.sync()
        self.reject()

    def _current_stt_smoke_config(self) -> dict:
        fallback_lang = 'ja' if self.lang_ja_radio.isChecked() else 'en'
        stt_lang = str(self.stt_lang.currentData() or 'auto')
        if self.stt_mode_external.isChecked():
            return {
                'backend': 'openai_api',
                'local_model': '',
                'language': stt_lang,
                'fallback_lang': fallback_lang,
                'api_base_url': self.external_stt_widget.api_base_url(),
                'api_model': self.external_stt_widget.api_model(),
                'api_key': self.external_stt_widget.api_key(),
            }
        mid = str(self.stt_local_model.currentData() or '')
        try:
            backend = get_model_spec(mid).backend_id
        except ValueError:
            backend = DEFAULT_ASR_BACKEND
        return {
            'backend': backend,
            'local_model': mid,
            'language': stt_lang,
            'fallback_lang': fallback_lang,
        }

    def closeEvent(self, event) -> None:
        self._stop_audio_test()
        if hasattr(self, 'stt_smoke_test'):
            self.stt_smoke_test.stop()
        if hasattr(self, 'external_stt_widget'):
            self.external_stt_widget.server_manager.stop()
        if self._conn_thread is not None and self._conn_thread.isRunning():
            self._conn_thread.wait(1000)
        super().closeEvent(event)
