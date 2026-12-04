"""The two-screen PySide6 desktop interface."""

from dataclasses import replace
from datetime import datetime, timezone
import os
from subprocess import SubprocessError
from pathlib import Path
from time import monotonic_ns
from uuid import uuid4

from PySide6.QtCore import QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QCloseEvent, QKeySequence, QPalette, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QDoubleSpinBox, QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QMainWindow, QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QSplitter, QTabWidget,
    QVBoxLayout, QWidget,
)

from .analyzers import DEFAULT_ANALYZER, list_analyzers
from .answer_report_view import AnswerReportWidget
from .answer_view import AnswerViewHost
from .audio import PlaybackStream, list_playback_streams, list_sources
from .conversations import ConversationStore, SessionInfo
from .core import Cutoff, Interview, InterviewSettings, Proposal, Speaker
from .dialogue import DialogueState, TurnAction, extract_spoken_points_local
from .dialogue_eval_view import DialogueEvalPage
from .generation import _StaticPlanner, dialogue_analyzer, routed_model
from .i18n import STT_LANGUAGE_CHOICES, UI_LANGUAGE_CHOICES, set_language, tr
from .intent import IntentPlanner
from .intent_badges import IntentBadges
from .llm import (
    DEFAULT_ANALYZER_TEMPERATURE,
    DEFAULT_REFINER_TEMPERATURE,
    DEFAULT_RESPONDER_TEMPERATURE,
    LLMConfig,
    OpenAIAnswerModel,
    THINKING_MODES,
    THINKING_WARN_MODES,
    read_thinking_mode_from_storage,
)
from .model_manager import get_model_spec, is_model_installed, list_models
from .model_manager_view import ModelManagerWidget
from .paths import TomlSettings, config_file, is_dev_env
from .refiner_eval_view import RefinerEvalPage
from .refiners import DEFAULT_REFINER, build_refiner, list_refiners
from .replay import cutoff_at, gold_labels, replay_turns
from .demo_audio_dialog import DemoAudioDialog
from .responders import DEFAULT_RESPONDER, get_responder
from .sample_catalog import (
    get_demo_preset,
    get_sample_workspace,
    list_available_demo_presets,
    list_sample_workspaces,
    resolve_demo_audio,
)
from .secrets import LLM_API_KEY_NAME, resolve_secret, save_secret
from .session import AnswerGeneration, DialogueAnswerGeneration
from .single_turn_view import SingleTurnTestPage
from .search import DocumentIndex
from .stt import (
    DEFAULT_ASR_BACKEND,
    default_segmenter_for,
    list_asr_backends,
    list_segmenters_for,
    resolve_segmenter_id,
)
from .stt_engine import DEFAULT_INTERVIEWER_SILENCE_MS
from .stt_eval_view import STTEvalPage
from .stt_runtime_view import ExternalSttServerWidget, SttRuntimeWidget, SttSmokeTestWidget
from .taxonomy import TagRegistry, default_tag_registry
from .transcript_layout import Fragment
from .transcript_topics import load_session_topic_map, topic_map_from_dialogue_state
from .transcript_view import TimelineLegend, TranscriptView
from .workspace_view import WorkspacePage


DESIGN_WINDOW_SIZE = (1280, 800)
INTERVIEW_PANE_WEIGHTS = (45, 55)


_STYLE = """
QWidget { font-size: 14px; color: #f1f3f6; }
QMainWindow, QTabWidget::pane { background: #1d232a; }
QTabWidget::pane { border: 0; border-top: 1px solid #343d48; }
QTabBar::tab { color: #aab3bf; padding: 12px 20px; border-bottom: 2px solid transparent; }
QTabBar::tab:hover { background: #262e38; color: white; }
QTabBar::tab:selected { color: white; border-bottom-color: #605dff; }
QLabel#headline { font-size: 24px; font-weight: bold; }
QLabel[section="true"] { font-size: 16px; font-weight: bold; }
QLabel[muted="true"] { color: #aab3bf; }
QLabel#status { background: #191e24; border-radius: 6px; padding: 7px 11px; }
QLabel[severity="warning"] { color: #fcb700; }
QLabel[severity="error"] { color: #ff627d; }
QPushButton { background: #262e38; border: 1px solid #424d5b; border-radius: 7px; padding: 7px 13px; }
QPushButton:hover { background: #303b49; }
QPushButton:pressed { background: #191e24; }
QPushButton[primary="true"] { background: #605dff; border-color: #605dff; color: white; font-weight: bold; }
QPushButton[primary="true"]:hover { background: #5754ea; }
QPushButton[primary="true"]:pressed { background: #4c49d6; }
QPushButton:focus, QLineEdit:focus, QComboBox:focus, QListWidget:focus { border-color: #8f8dff; }
QPushButton:disabled { background: #232a33; border-color: #343d48; color: #858f9e; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QListWidget {
    background: #191e24; border: 1px solid #424d5b; border-radius: 6px; padding: 5px 8px;
    color: #f1f3f6; selection-background-color: #403d91; selection-color: white;
}
QComboBox QAbstractItemView { background: #191e24; border: 1px solid #424d5b; selection-background-color: #403d91; }
QGroupBox { background: #191e24; border: 1px solid #343d48; border-radius: 10px; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; left: 12px; padding: 0 6px; color: #c5ccd6; font-weight: bold; }
QSplitter::handle { background: #1d232a; }
QSplitter::handle:hover { background: #424d5b; }
QPlainTextEdit, QTextEdit#transcript { background: #191e24; border: 0; selection-background-color: #403d91; selection-color: white; }
QGroupBox#answerPanel { background: #151a21; border: 1px solid #424d62; }
QGroupBox#conversationPanel { background: #171c24; border: 1px solid #424d62; }
QGroupBox#conversationPanel QTextEdit#transcript {
    background: #191e24; border: 1px solid #343f50; border-radius: 7px; padding: 3px;
}
QGroupBox#conversationPanel QTextEdit#transcript[followLatest="true"] {
    border: 1px solid #5c6e8f;
}
QFrame#intentCard, QGroupBox#answerCard, QGroupBox#questionCard, QGroupBox#sourceCard {
    background: #1d242e; border: 1px solid #3b4658; border-radius: 8px;
}
QPlainTextEdit#answer { font-size: 20px; }
QLabel#questionText { font-size: 13px; color: #b8c2d0; }
QPushButton#sourcesToggle {
    text-align: left;
    background: transparent;
    border: 0;
    color: #9aa7b8;
    font-size: 12px;
    font-weight: 600;
    padding: 2px 4px;
}
QPushButton#sourcesToggle:hover { color: #d8e1ec; }
QPlainTextEdit#answer { background: #1d242e; color: white; }
QPlainTextEdit#excerpt { background: #1d232a; border-radius: 6px; color: #c5ccd6; font-size: 13px; }
QLabel#timing { font-size: 12px; }
QScrollBar:vertical { background: transparent; width: 9px; margin: 0; }
QScrollBar::handle:vertical { background: #454f5d; min-height: 26px; border-radius: 4px; }
QScrollBar::handle:vertical:hover { background: #647186; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
"""


def label(text=""):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(True)
    return widget


def tone(widget, name, value):
    if widget.property(name) != value:
        widget.setProperty(name, value)
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.update()


def text_view():
    view = QPlainTextEdit()
    view.setReadOnly(True)
    return view


class _LLMConnectionTestThread(QThread):
    finished_result = Signal(bool, str)

    def __init__(self, base_url: str, model_id: str, api_key: str, parent=None):
        super().__init__(parent)
        self._base_url = base_url.strip().rstrip('/')
        self._model_id = model_id.strip()
        self._api_key = api_key.strip()

    def run(self):
        import httpx

        if not self._base_url:
            self.finished_result.emit(False, tr('settings.test_llm_missing_url'))
            return
        headers = {'Authorization': f'Bearer {self._api_key}'} if self._api_key else {}
        try:
            resp = httpx.get(f'{self._base_url}/models', headers=headers, timeout=5.0)
            resp.raise_for_status()
            data = resp.json()
            ids = [
                str(item.get('id'))
                for item in (data.get('data') or [])
                if isinstance(item, dict) and item.get('id')
            ]
            if self._model_id and ids and self._model_id not in ids:
                preview = ', '.join(ids[:3])
                self.finished_result.emit(
                    True,
                    tr('settings.test_llm_ok_unlisted', model=self._model_id, sample=preview),
                )
            elif ids:
                self.finished_result.emit(
                    True,
                    tr('settings.test_llm_ok_model', model=self._model_id or ids[0]),
                )
            else:
                self.finished_result.emit(True, tr('settings.test_llm_ok_endpoint'))
        except Exception as exc:
            self.finished_result.emit(False, tr('settings.test_llm_error', error=exc))


class _ToastOverlay(QFrame):
    """Floating top-right toast notification (click or timer to dismiss, zero layout shift)."""

    _STYLES = {
        'normal': ('✓', '#71ddc1', '#182926'),
        'warning': ('⚠', '#fcb700', '#2b2416'),
        'error': ('✕', '#ff627d', '#311b22'),
    }

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName('toastOverlay')
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 8, 14, 8)
        row.setSpacing(8)
        self.icon_label = QLabel('')
        self.icon_label.setTextFormat(Qt.TextFormat.PlainText)
        self.text_label = QLabel('')
        self.text_label.setTextFormat(Qt.TextFormat.PlainText)
        self.text_label.setWordWrap(True)
        row.addWidget(self.icon_label, 0, Qt.AlignmentFlag.AlignTop)
        row.addWidget(self.text_label, 1)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        self.hide()

    def show_message(self, message: str, severity: str = 'normal', *, timeout_ms: int | None = None):
        self._timer.stop()
        if not message:
            self.text_label.setText('')
            self.hide()
            return
        icon, accent, bg = self._STYLES.get(severity, self._STYLES['normal'])
        self.icon_label.setText(icon)
        self.icon_label.setStyleSheet(f'color: {accent}; font-weight: bold; font-size: 13px; background: transparent; border: 0;')
        self.text_label.setText(message)
        self.text_label.setStyleSheet('color: #f1f3f6; font-size: 12px; font-weight: 600; background: transparent; border: 0;')
        self.setStyleSheet(
            f'QFrame#toastOverlay {{ background: {bg}; border: 1px solid {accent}; '
            f'border-left: 4px solid {accent}; border-radius: 8px; }}'
        )
        self.reposition()
        self.show()
        self.raise_()
        ms = timeout_ms if timeout_ms is not None else (3500 if severity == 'normal' else 6000)
        if ms > 0:
            self._timer.start(ms)

    def reposition(self):
        parent = self.parentWidget()
        if parent is None:
            return
        max_w = max(240, min(460, parent.width() - 40))
        self.setMaximumWidth(max_w)
        self.adjustSize()
        x = max(16, parent.width() - self.width() - 20)
        y = 14
        self.move(x, y)

    def mousePressEvent(self, event):
        self._timer.stop()
        self.hide()
        super().mousePressEvent(event)


def _settings_section_header(title: str, *, top_margin: int = 8) -> QLabel:
    hdr = QLabel(title)
    hdr.setTextFormat(Qt.TextFormat.PlainText)
    hdr.setStyleSheet(
        f'color: #a9baff; font-size: 12px; font-weight: bold; '
        f'padding-top: {top_margin}px; padding-bottom: 2px; border-bottom: 1px solid #2b3444;'
    )
    return hdr


class SettingsPage(QWidget):
    analyzer_changed = Signal(str)
    refiner_changed = Signal(str)
    stt_options_changed = Signal(str, str, int, str)
    import_sample_requested = Signal(str)

    def __init__(self, storage: QSettings, sources, playback_streams):
        super().__init__()
        self.storage, self.sources, self.playback_streams = storage, sources, playback_streams
        self._conn_test_thread: _LLMConnectionTestThread | None = None
        page_layout = QVBoxLayout(self)
        page_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet('QScrollArea, QWidget#settingsContent { background: #1d232a; }')
        content = QWidget()
        content.setObjectName('settingsContent')
        scroll.setWidget(content)
        page_layout.addWidget(scroll)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(24, 18, 24, 16)
        layout.setSpacing(9)
        form = QFormLayout()
        self.form = form
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(6)
        layout.addLayout(form)

        def _add_tip_row(label_text: str, field, tip: str):
            lbl = QLabel(label_text)
            lbl.setToolTip(tip)
            if isinstance(field, QWidget):
                field.setToolTip(tip)
            form.addRow(lbl, field)

        # --- Section 1: 音声入力 ---
        form.addRow(_settings_section_header(tr('settings.section_audio'), top_margin=0))
        self.monitor, self.mic = QComboBox(), QComboBox()
        _add_tip_row(tr('settings.monitor_label'), self.monitor, tr('settings.monitor_tooltip'))
        _add_tip_row(tr('settings.mic_label'), self.mic, tr('settings.mic_tooltip'))
        refresh = QPushButton(tr('settings.refresh_audio'))
        refresh.setToolTip(tr('settings.refresh_audio_tooltip'))
        refresh.clicked.connect(self.refresh_sources)
        form.addRow("", refresh)

        # --- Section 2: LLM 接続 ---
        form.addRow(_settings_section_header(tr('settings.section_llm')))
        self.url = QLineEdit(storage.value("llm/url", "http://127.0.0.1:8000/v1"))
        self.model = QLineEdit(storage.value("llm/model", "nvidia/Qwen3.6-35B-A3B-NVFP4"))
        self.thinking_mode = QComboBox()
        self.thinking_mode.setAccessibleName(tr('thinking.label'))
        warn_tip = tr('thinking.warn_live')
        for idx, mode in enumerate(THINKING_MODES):
            self.thinking_mode.addItem(tr(f'thinking.{mode}'), mode)
            if mode in THINKING_WARN_MODES:
                self.thinking_mode.setItemData(idx, QColor('#fcb700'), Qt.ItemDataRole.ForegroundRole)
                self.thinking_mode.setItemData(idx, warn_tip, Qt.ItemDataRole.ToolTipRole)
            else:
                self.thinking_mode.setItemData(idx, tr('thinking.tooltip'), Qt.ItemDataRole.ToolTipRole)
        saved_thinking = read_thinking_mode_from_storage(storage)
        self.thinking_mode.setCurrentIndex(max(0, self.thinking_mode.findData(saved_thinking)))
        self.thinking_mode.currentIndexChanged.connect(self._sync_thinking_warning)
        self.thinking_warn = QLabel('')
        self.thinking_warn.setWordWrap(True)
        self.thinking_warn.setStyleSheet('color: #fcb700; font-size: 12px;')
        self.thinking_warn.hide()
        self.key = QLineEdit(
            resolve_secret('LIVEDECK_LLM_API_KEY', LLM_API_KEY_NAME, legacy_storage=storage, legacy_key='llm/api_key')
        )
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.key.setPlaceholderText(tr('settings.llm_key_placeholder'))
        _add_tip_row(tr('settings.llm_url_label'), self.url, tr('settings.llm_url_tooltip'))
        _add_tip_row(tr('settings.llm_model_label'), self.model, tr('settings.llm_model_tooltip'))
        _add_tip_row(tr('settings.llm_key_label'), self.key, tr('settings.llm_key_tooltip'))
        llm_opts = QHBoxLayout()
        llm_opts.setSpacing(10)
        llm_opts.addWidget(self.thinking_mode, 1)
        self.test_llm_btn = QPushButton(tr('settings.test_llm'))
        self.test_llm_btn.setToolTip(tr('settings.test_llm_tooltip'))
        self.test_llm_btn.clicked.connect(self.test_llm_connection)
        llm_opts.addWidget(self.test_llm_btn)
        _add_tip_row(tr('thinking.label'), llm_opts, tr('thinking.tooltip'))
        form.addRow('', self.thinking_warn)
        self._sync_thinking_warning()

        def _make_temp_row(storage_key: str, default_val: float, label_text: str) -> QDoubleSpinBox:
            tip = tr('settings.temp_tooltip', default=default_val)
            spin = QDoubleSpinBox()
            spin.setAccessibleName(label_text)
            spin.setRange(0.0, 2.0)
            spin.setDecimals(1)
            spin.setSingleStep(0.1)
            try:
                saved_val = float(storage.value(storage_key, default_val))
            except (TypeError, ValueError):
                saved_val = default_val
            spin.setValue(max(0.0, min(2.0, saved_val)))
            spin.setToolTip(tip)
            hint = QLabel()
            hint.setStyleSheet('color: #8f9baa; font-size: 12px;')
            hint.setToolTip(tip)
            reset_btn = QPushButton(tr('common.reset_default'))
            reset_btn.setToolTip(tr('settings.temp_reset_tooltip', default=default_val))

            def _sync(*_):
                is_def = abs(spin.value() - default_val) < 1e-6
                hint.setText(
                    tr('settings.temp_default_active', default=default_val)
                    if is_def
                    else tr('settings.temp_default_hint', default=default_val)
                )
                reset_btn.setEnabled(not is_def)

            def _commit():
                storage.setValue(storage_key, round(spin.value(), 2))
                _sync()

            def _reset():
                spin.setValue(default_val)
                _commit()

            spin.valueChanged.connect(_sync)
            spin.editingFinished.connect(_commit)
            reset_btn.clicked.connect(_reset)
            _sync()
            row = QHBoxLayout()
            row.setSpacing(8)
            row.addWidget(spin)
            row.addWidget(hint)
            row.addWidget(reset_btn)
            row.addStretch(1)
            _add_tip_row(label_text, row, tip)
            return spin

        self.refiner_temperature = _make_temp_row(
            'llm/refiner_temperature', DEFAULT_REFINER_TEMPERATURE, tr('settings.temp_refiner_label'),
        )
        self.analyzer_temperature = _make_temp_row(
            'llm/analyzer_temperature', DEFAULT_ANALYZER_TEMPERATURE, tr('settings.temp_analyzer_label'),
        )
        self.responder_temperature = _make_temp_row(
            'llm/responder_temperature', DEFAULT_RESPONDER_TEMPERATURE, tr('settings.temp_responder_label'),
        )

        # --- Section 3: 認識・解析パイプライン ---
        form.addRow(_settings_section_header(tr('settings.section_pipeline')))
        self.stt_backend = QComboBox()
        self.stt_backend.setAccessibleName(tr('settings.stt_backend_label'))
        self.stt_backend.currentIndexChanged.connect(self._on_stt_backend_changed)
        _add_tip_row(tr('settings.stt_backend_label'), self.stt_backend, tr('settings.stt_backend_tooltip'))
        self.external_stt = ExternalSttServerWidget(storage, self)
        self.external_stt.settings_changed.connect(self._on_external_stt_changed)
        form.addRow(self.external_stt)
        self.stt_local_model = QComboBox()
        self.stt_local_model.setAccessibleName(tr('settings.stt_local_model_label'))
        self.stt_local_model.currentIndexChanged.connect(self._on_stt_local_model_changed)
        self.stt_local_model_lbl = QLabel(tr('settings.stt_local_model_label'))
        self.stt_local_model_lbl.setToolTip(tr('settings.stt_local_model_tooltip'))
        self.stt_local_model.setToolTip(tr('settings.stt_local_model_tooltip'))
        form.addRow(self.stt_local_model_lbl, self.stt_local_model)
        self.stt_segmenter = QComboBox()
        self.stt_segmenter.setAccessibleName(tr('settings.stt_segmenter_label'))
        self.stt_segmenter.currentIndexChanged.connect(self._on_stt_segmenter_changed)
        _add_tip_row(tr('settings.stt_segmenter_label'), self.stt_segmenter, tr('settings.stt_segmenter_tooltip'))
        silence_tip = tr('settings.silence_tooltip', default_ms=DEFAULT_INTERVIEWER_SILENCE_MS)
        self.interviewer_silence_ms = QSpinBox()
        self.interviewer_silence_ms.setAccessibleName(tr('settings.silence_label'))
        self.interviewer_silence_ms.setRange(200, 3000)
        self.interviewer_silence_ms.setSingleStep(50)
        self.interviewer_silence_ms.setSuffix(' ms')
        self.interviewer_silence_ms.setValue(
            int(storage.value('interview/interviewer_silence_ms', DEFAULT_INTERVIEWER_SILENCE_MS))
        )
        self.interviewer_silence_ms.setToolTip(silence_tip)
        self.interviewer_silence_ms.editingFinished.connect(self._on_stt_silence_changed)
        self.interviewer_silence_ms.valueChanged.connect(self._sync_silence_default_hint)
        self.silence_default_hint = QLabel(tr('settings.silence_default_hint', default_ms=DEFAULT_INTERVIEWER_SILENCE_MS))
        self.silence_default_hint.setStyleSheet('color: #8f9baa; font-size: 12px;')
        self.silence_default_hint.setToolTip(silence_tip)
        self.silence_reset_btn = QPushButton(tr('common.reset_default'))
        self.silence_reset_btn.setToolTip(tr('settings.silence_reset_tooltip', default_ms=DEFAULT_INTERVIEWER_SILENCE_MS))
        self.silence_reset_btn.clicked.connect(self._reset_stt_silence)
        silence_row = QHBoxLayout()
        silence_row.setSpacing(8)
        silence_row.addWidget(self.interviewer_silence_ms)
        silence_row.addWidget(self.silence_default_hint)
        silence_row.addWidget(self.silence_reset_btn)
        silence_row.addStretch(1)
        self._sync_silence_default_hint()
        _add_tip_row(tr('settings.silence_label'), silence_row, silence_tip)
        self.refresh_stt_backends(selected=storage.value('dev/stt_backend', DEFAULT_ASR_BACKEND))
        self.refresh_stt_segmenters(selected=storage.value('dev/stt_segmenter', 'auto'))
        self.stt_language = QComboBox()
        self.stt_language.setAccessibleName(tr('settings.stt_language_label'))
        for code in STT_LANGUAGE_CHOICES:
            self.stt_language.addItem(tr(f'stt_lang.{code}'), code)
        saved_stt_lang = str(storage.value('stt/language', 'auto') or 'auto')
        self.stt_language.setCurrentIndex(max(0, self.stt_language.findData(saved_stt_lang)))
        self.stt_language.currentIndexChanged.connect(self._on_stt_language_changed)
        _add_tip_row(tr('settings.stt_language_label'), self.stt_language, tr('settings.stt_language_tooltip'))
        self.refiner = QComboBox()
        self.refiner.setAccessibleName(tr('settings.refiner_label'))
        self.refiner.currentIndexChanged.connect(self._on_refiner_changed)
        _add_tip_row(tr('settings.refiner_label'), self.refiner, tr('settings.refiner_tooltip'))
        self.refresh_refiners(selected=storage.value('dev/refiner', DEFAULT_REFINER))
        self.analyzer = QComboBox()
        self.analyzer.setAccessibleName(tr('settings.analyzer_label'))
        self.analyzer.currentIndexChanged.connect(self._on_analyzer_changed)
        _add_tip_row(tr('settings.analyzer_label'), self.analyzer, tr('settings.analyzer_tooltip'))
        self.refresh_analyzers(selected=storage.value('dev/analyzer', DEFAULT_ANALYZER))

        # --- Section 3.5: ローカル STT ランタイム・モデル管理 ---
        self.stt_models_header = _settings_section_header(tr('models.section_title'))
        form.addRow(self.stt_models_header)
        self.stt_runtime = SttRuntimeWidget(self, profile_id=self.selected_stt_backend())
        form.addRow(self.stt_runtime)
        self.model_manager = ModelManagerWidget(self)
        self.model_manager.model_changed.connect(self._on_local_model_catalog_changed)
        form.addRow(self.model_manager)
        self.stt_smoke_test = SttSmokeTestWidget(self._current_stt_smoke_config, self)
        form.addRow(self.stt_smoke_test)
        self._sync_stt_mode_widgets()

        # --- Section 4: 動作オプション ---
        form.addRow(_settings_section_header(tr('settings.section_options')))
        self.ui_language = QComboBox()
        self.ui_language.setAccessibleName(tr('settings.ui_language_label'))
        for code in UI_LANGUAGE_CHOICES:
            self.ui_language.addItem(tr(f'lang.{code}'), code)
        saved_ui_lang = str(storage.value('ui/language', 'auto') or 'auto')
        self.ui_language.setCurrentIndex(max(0, self.ui_language.findData(saved_ui_lang)))
        self.ui_language.currentIndexChanged.connect(self._on_ui_language_changed)
        _add_tip_row(tr('settings.ui_language_label'), self.ui_language, tr('settings.ui_language_tooltip'))
        self.auto = QCheckBox(tr('settings.auto_answer_check'))
        self.auto.setChecked(storage.value("interview/auto_answer", True, type=bool))
        _add_tip_row(tr('settings.auto_answer_label'), self.auto, tr('settings.auto_answer_tooltip'))
        self.avoid_repetition = QCheckBox(tr('settings.avoid_repetition_check'))
        self.avoid_repetition.setChecked(storage.value("interview/avoid_repetition", True, type=bool))
        _add_tip_row(tr('settings.avoid_repetition_label'), self.avoid_repetition, tr('settings.avoid_repetition_tooltip'))
        self.show_developer_views = QCheckBox(tr('settings.developer_views_check'))
        _saved_dev_views = storage.value('ui/show_developer_views', None)
        if _saved_dev_views is None:
            _saved_dev_views = storage.value('ui/developer_mode', False, type=bool)
        else:
            _saved_dev_views = storage.value('ui/show_developer_views', False, type=bool)
        self.show_developer_views.setChecked(bool(_saved_dev_views))
        self.show_developer_views.toggled.connect(lambda enabled: storage.setValue('ui/show_developer_views', enabled))
        _add_tip_row(tr('settings.developer_views_label'), self.show_developer_views, tr('settings.developer_views_tooltip'))
        sample_row = QHBoxLayout()
        sample_row.setSpacing(8)
        self.sample_import_buttons: dict[str, QPushButton] = {}
        for spec in list_sample_workspaces():
            btn = QPushButton(tr(f'demo.import_sample_{spec.lang}'))
            btn.clicked.connect(lambda _checked=False, sid=spec.sample_id: self.import_sample_requested.emit(sid))
            sample_row.addWidget(btn)
            self.sample_import_buttons[spec.sample_id] = btn
        sample_row.addStretch(1)
        _add_tip_row(tr('demo.settings_sample_label'), sample_row, tr('demo.settings_sample_tooltip'))
        self.rerun_wizard_btn = QPushButton(tr('settings.rerun_wizard_btn'))
        self.rerun_wizard_btn.setToolTip(tr('settings.rerun_wizard_tooltip'))
        self.rerun_wizard_btn.clicked.connect(self._open_setup_wizard)
        action_row = QHBoxLayout()
        action_row.addWidget(self.rerun_wizard_btn)
        action_row.addStretch(1)
        save = QPushButton(tr('settings.save_btn'))
        save.setProperty("primary", True)
        save.clicked.connect(self.save)
        action_row.addWidget(save)
        layout.addLayout(action_row)
        disclosure = label(tr('settings.privacy_disclosure'))
        disclosure.setProperty("muted", True)
        layout.addWidget(disclosure)
        layout.addStretch()
        self._toast = _ToastOverlay(self)
        self.notice = self._toast.text_label
        self._install_no_wheel_filter()
        self.refresh_sources()

    def _install_no_wheel_filter(self):
        from PySide6.QtCore import QEvent, QObject

        class _NoWheelFilter(QObject):
            def eventFilter(self, watched, event):
                if event.type() == QEvent.Type.Wheel:
                    event.ignore()
                    return True
                return super().eventFilter(watched, event)

        self._no_wheel_filter = _NoWheelFilter(self)
        for widget in (*self.findChildren(QComboBox), *self.findChildren(QSpinBox), *self.findChildren(QDoubleSpinBox)):
            widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            widget.installEventFilter(self._no_wheel_filter)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, '_toast') and self._toast.isVisible():
            self._toast.reposition()

    def refresh_sources(self):
        try:
            sources = self.sources()
        except (ValueError, OSError, RuntimeError, SubprocessError):
            self.show_notice(tr('settings.audio_list_error'), "warning")
            return
        try:
            streams = self.playback_streams()
        except (ValueError, OSError, RuntimeError, SubprocessError):
            streams = []
        for combo, monitor, key, default in [
            (self.monitor, True, "audio/monitor", "@DEFAULT_MONITOR@"),
            (self.mic, False, "audio/mic", "@DEFAULT_SOURCE@"),
        ]:
            selected = combo.currentData() or self.storage.value(key, default)
            combo.clear()
            combo.addItem(tr('common.system_default'), default)
            if monitor:
                for stream in streams:
                    combo.addItem(stream.label, stream)
            for source in sources:
                if source.monitor == monitor:
                    combo.addItem(source.label, source.name)
            if isinstance(selected, PlaybackStream) and combo.findData(selected) < 0:
                combo.addItem(f"{selected.label}{tr('common.disconnected_suffix')}", selected)
            combo.setCurrentIndex(max(0, combo.findData(selected)))
        self.show_notice("")

    def show_notice(self, message, severity="normal"):
        self._toast.show_message(message, severity)

    def _open_setup_wizard(self):
        from .setup_wizard import SetupWizard

        wizard = SetupWizard(
            self.storage,
            self,
            sources=self.sources,
            playback_streams=self.playback_streams,
        )
        if wizard.exec():
            self.url.setText(str(self.storage.value('llm/url', '') or ''))
            self.model.setText(str(self.storage.value('llm/model', '') or ''))
            saved_thinking = read_thinking_mode_from_storage(self.storage)
            self.thinking_mode.setCurrentIndex(max(0, self.thinking_mode.findData(saved_thinking)))
            self._sync_thinking_warning()
            self.refresh_stt_backends(selected=self.storage.value('dev/stt_backend', DEFAULT_ASR_BACKEND))
            self.refresh_stt_local_models(selected=str(self.storage.value('stt/local_model', '') or ''))
            self.external_stt.load_from_storage()
            self._sync_stt_mode_widgets()
            self.refresh_sources()
            self.stt_runtime.refresh()
            self.model_manager.refresh()
            self.stt_options_changed.emit(
                self.selected_stt_backend(),
                self.selected_stt_segmenter(),
                self.selected_interviewer_silence_ms(),
                self.selected_stt_language(),
            )
            self.show_notice(tr('settings.saved_notice'))

    def save(self):
        monitor = self.monitor.currentData()
        if isinstance(monitor, PlaybackStream):
            self.storage.remove("audio/monitor")  # playback IDs are session-local
        elif monitor:
            self.storage.setValue("audio/monitor", monitor)
        thinking_mode = self.selected_thinking_mode()
        for key, value in {
            "audio/mic": self.mic.currentData(),
            "llm/url": self.url.text().strip(), "llm/model": self.model.text().strip(),
            "llm/thinking_mode": thinking_mode,
            "llm/disable_thinking": thinking_mode == 'off',
            "llm/refiner_temperature": round(self.refiner_temperature.value(), 2),
            "llm/analyzer_temperature": round(self.analyzer_temperature.value(), 2),
            "llm/responder_temperature": round(self.responder_temperature.value(), 2),
            "interview/auto_answer": self.auto.isChecked(),
            "interview/avoid_repetition": self.avoid_repetition.isChecked(),
            "interview/interviewer_silence_ms": self.interviewer_silence_ms.value(),
            "dev/stt_backend": self.selected_stt_backend(),
            "stt/language": self.selected_stt_language(),
            "stt/local_model": self.selected_stt_local_model(),
            "ui/language": self.selected_ui_language(),
        }.items():
            self.storage.setValue(key, value)
        save_secret(LLM_API_KEY_NAME, self.key.text().strip())
        if self.storage.value('llm/api_key', ''):
            self.storage.remove('llm/api_key')
        self.external_stt.save_to_storage()
        self.stt_options_changed.emit(
            self.selected_stt_backend(),
            self.selected_stt_segmenter(),
            self.selected_interviewer_silence_ms(),
            self.selected_stt_language(),
        )
        self.storage.sync()
        if self.storage.status() == QSettings.Status.NoError:
            self.show_notice(tr('settings.saved_notice'))
        else:
            self.show_notice(tr('settings.save_error_notice'), "error")

    def refresh_analyzers(self, selected: str | None = None):
        target = selected or self.analyzer.currentData() or DEFAULT_ANALYZER
        self.analyzer.blockSignals(True)
        try:
            self.analyzer.clear()
            for spec in list_analyzers():
                text = f"{spec.id}{tr('common.default_suffix')}" if spec.id == DEFAULT_ANALYZER else spec.id
                self.analyzer.addItem(text, spec.id)
                self.analyzer.setItemData(self.analyzer.count() - 1, spec.description, Qt.ItemDataRole.ToolTipRole)
            idx = self.analyzer.findData(target)
            self.analyzer.setCurrentIndex(max(0, idx))
        finally:
            self.analyzer.blockSignals(False)

    def set_analyzer(self, name: str):
        idx = self.analyzer.findData(name)
        if idx < 0:
            self.refresh_analyzers(selected=name)
            return
        if self.analyzer.currentIndex() != idx:
            self.analyzer.blockSignals(True)
            try:
                self.analyzer.setCurrentIndex(idx)
            finally:
                self.analyzer.blockSignals(False)
            self.storage.setValue('dev/analyzer', name)

    def _on_analyzer_changed(self):
        name = self.analyzer.currentData()
        if name:
            self.storage.setValue('dev/analyzer', name)
            self.analyzer_changed.emit(name)

    def refresh_refiners(self, selected: str | None = None):
        target = selected or self.refiner.currentData() or DEFAULT_REFINER
        self.refiner.blockSignals(True)
        try:
            self.refiner.clear()
            for spec in list_refiners():
                text = f"{spec.id}{tr('common.default_suffix')}" if spec.id == DEFAULT_REFINER else spec.id
                self.refiner.addItem(text, spec.id)
                self.refiner.setItemData(self.refiner.count() - 1, spec.description, Qt.ItemDataRole.ToolTipRole)
            idx = self.refiner.findData(target)
            self.refiner.setCurrentIndex(max(0, idx))
        finally:
            self.refiner.blockSignals(False)

    def set_refiner(self, name: str):
        idx = self.refiner.findData(name)
        if idx < 0:
            self.refresh_refiners(selected=name)
            return
        if self.refiner.currentIndex() != idx:
            self.refiner.blockSignals(True)
            try:
                self.refiner.setCurrentIndex(idx)
            finally:
                self.refiner.blockSignals(False)
            self.storage.setValue('dev/refiner', name)

    def _on_refiner_changed(self):
        name = self.refiner.currentData()
        if name:
            self.storage.setValue('dev/refiner', name)
            self.refiner_changed.emit(name)

    def refresh_stt_backends(self, selected: str | None = None):
        raw_target = selected if selected is not None else (
            self.stt_backend.currentData() or self.storage.value('dev/stt_backend', '') or ''
        )
        raw_str = str(raw_target or '').strip()
        if raw_str == 'openai_api':
            target_mode = 'openai_api'
        elif raw_str:
            target_mode = 'local'
        else:
            has_local = any(is_model_installed(spec.id) for spec in list_models())
            target_mode = 'local' if has_local else 'openai_api'
        self.stt_backend.blockSignals(True)
        try:
            self.stt_backend.clear()
            self.stt_backend.addItem(tr('settings.stt_mode_api'), 'openai_api')
            self.stt_backend.addItem(tr('settings.stt_mode_local'), 'local')
            idx = self.stt_backend.findData(target_mode)
            self.stt_backend.setCurrentIndex(max(0, idx))
        finally:
            self.stt_backend.blockSignals(False)

    def refresh_stt_segmenters(self, selected: str | None = None):
        backend = self.selected_stt_backend()
        model_default = default_segmenter_for(backend)
        target = selected if selected is not None else (self.stt_segmenter.currentData() or 'auto')
        self.stt_segmenter.blockSignals(True)
        try:
            self.stt_segmenter.clear()
            self.stt_segmenter.addItem(f'auto ({model_default})', 'auto')
            self.stt_segmenter.setItemData(
                0,
                tr('settings.stt_segmenter_auto_tip', seg=model_default),
                Qt.ItemDataRole.ToolTipRole,
            )
            for spec in list_segmenters_for(backend):
                text = f"{spec.id}{tr('common.default_suffix')}" if spec.id == model_default else spec.id
                self.stt_segmenter.addItem(text, spec.id)
                self.stt_segmenter.setItemData(self.stt_segmenter.count() - 1, spec.description, Qt.ItemDataRole.ToolTipRole)
            idx = self.stt_segmenter.findData(target)
            self.stt_segmenter.setCurrentIndex(max(0, idx))
        finally:
            self.stt_segmenter.blockSignals(False)

    def test_llm_connection(self):
        if self._conn_test_thread is not None and self._conn_test_thread.isRunning():
            return
        self.test_llm_btn.setEnabled(False)
        self.show_notice(tr('settings.test_llm_checking'))
        t = _LLMConnectionTestThread(self.url.text(), self.model.text(), self.key.text(), self)
        t.finished_result.connect(self._on_llm_test_finished)
        self._conn_test_thread = t
        t.start()

    def _on_llm_test_finished(self, ok: bool, message: str):
        self.test_llm_btn.setEnabled(True)
        self.show_notice(message, 'normal' if ok else 'error')

    def _sync_thinking_warning(self):
        mode = self.selected_thinking_mode()
        is_warn = mode in THINKING_WARN_MODES
        if is_warn:
            self.thinking_mode.setStyleSheet('color: #fcb700; font-weight: 600;')
            self.thinking_mode.setToolTip(tr('thinking.warn_live'))
            self.thinking_warn.setText(f'⚠ {tr("thinking.warn_live")}')
            self.thinking_warn.show()
        else:
            self.thinking_mode.setStyleSheet('')
            self.thinking_mode.setToolTip(tr('thinking.tooltip'))
            self.thinking_warn.hide()

    def selected_thinking_mode(self) -> str:
        return str(self.thinking_mode.currentData() or 'off')

    def refresh_stt_local_models(self, selected: str | None = None):
        is_local = self.stt_backend.currentData() == 'local'
        installed = [spec for spec in list_models() if is_model_installed(spec.id)]
        target = selected if selected is not None else str(
            self.stt_local_model.currentData() or self.storage.value('stt/local_model', '') or ''
        )
        self.stt_local_model.blockSignals(True)
        try:
            self.stt_local_model.clear()
            if installed:
                for spec in installed:
                    self.stt_local_model.addItem(spec.repo_id, spec.id)
                idx = self.stt_local_model.findData(target)
                self.stt_local_model.setCurrentIndex(max(0, idx))
                self.stt_local_model.setEnabled(True)
            else:
                self.stt_local_model.addItem(tr('settings.stt_local_model_empty'), '')
                self.stt_local_model.setCurrentIndex(0)
                self.stt_local_model.setEnabled(False)
        finally:
            self.stt_local_model.blockSignals(False)
        self.stt_local_model_lbl.setVisible(is_local)
        self.stt_local_model.setVisible(is_local)

    def selected_stt_local_model(self) -> str:
        return str(self.stt_local_model.currentData() or '')

    def _on_local_model_catalog_changed(self, _model_id: str = ''):
        self.refresh_stt_local_models()
        self.refresh_stt_segmenters(selected=self.selected_stt_segmenter())
        if self.stt_backend.currentData() == 'local':
            backend = self.selected_stt_backend()
            self.stt_runtime.set_profile(backend)
            self.storage.setValue('dev/stt_backend', backend)
            self.storage.setValue('stt/local_model', self.selected_stt_local_model())

    def _on_stt_local_model_changed(self):
        mid = self.selected_stt_local_model()
        backend = self.selected_stt_backend()
        self.storage.setValue('stt/local_model', mid)
        self.storage.setValue('dev/stt_backend', backend)
        self.refresh_stt_segmenters(selected='auto')
        self.storage.setValue('dev/stt_segmenter', 'auto')
        self.stt_runtime.set_profile(backend)
        lang = self.selected_stt_language()
        if backend == 'kotoba' and lang == 'en':
            self.show_notice(tr('settings.stt_kotoba_ja_only_note'), 'error')
        self.stt_options_changed.emit(
            backend,
            self.selected_stt_segmenter(),
            self.selected_interviewer_silence_ms(),
            lang,
        )

    def _sync_stt_mode_widgets(self):
        is_ext = self.stt_backend.currentData() == 'openai_api'
        self.refresh_stt_local_models()
        self.stt_models_header.setVisible(not is_ext)
        self.stt_runtime.setVisible(not is_ext)
        self.model_manager.setVisible(not is_ext)
        self.external_stt.setVisible(is_ext)
        if not is_ext:
            self.stt_runtime.set_profile(self.selected_stt_backend())

    def _current_stt_smoke_config(self) -> dict:
        from .i18n import get_language
        backend = self.selected_stt_backend()
        stt_lang = self.selected_stt_language()
        fallback_lang = get_language()
        if backend == 'openai_api':
            return {
                'backend': 'openai_api',
                'local_model': '',
                'language': stt_lang,
                'fallback_lang': fallback_lang,
                'api_base_url': self.external_stt.api_base_url(),
                'api_model': self.external_stt.api_model(),
                'api_key': self.external_stt.api_key(),
            }
        return {
            'backend': backend,
            'local_model': self.selected_stt_local_model(),
            'language': stt_lang,
            'fallback_lang': fallback_lang,
        }

    def _on_external_stt_changed(self):
        self.external_stt.save_to_storage()
        if not self.external_stt.api_base_url():
            return
        backend = self.selected_stt_backend()
        self.storage.setValue('dev/stt_backend', backend)
        self.stt_options_changed.emit(
            backend,
            self.selected_stt_segmenter(),
            self.selected_interviewer_silence_ms(),
            self.selected_stt_language(),
        )

    def _on_stt_backend_changed(self):
        self._sync_stt_mode_widgets()
        backend = self.selected_stt_backend()
        self.refresh_stt_segmenters(selected='auto')
        # Do not restart the STT worker with an incomplete config when merely switching modes.
        if backend == 'openai_api' and not self.external_stt.api_base_url():
            return
        if backend != 'openai_api' and not self.selected_stt_local_model():
            return
        self.storage.setValue('dev/stt_backend', backend)
        self.storage.setValue('dev/stt_segmenter', 'auto')
        lang = self.selected_stt_language()
        if backend == 'kotoba' and lang == 'en':
            self.show_notice(tr('settings.stt_kotoba_ja_only_note'), 'error')
        self.stt_options_changed.emit(backend, 'auto', self.selected_interviewer_silence_ms(), lang)

    def _on_stt_segmenter_changed(self):
        backend = self.selected_stt_backend()
        seg = self.stt_segmenter.currentData() or 'auto'
        self.storage.setValue('dev/stt_segmenter', seg)
        self.stt_options_changed.emit(
            backend, seg, self.selected_interviewer_silence_ms(), self.selected_stt_language(),
        )

    def _on_stt_language_changed(self):
        lang = self.selected_stt_language()
        self.storage.setValue('stt/language', lang)
        backend = self.selected_stt_backend()
        if backend == 'kotoba' and lang == 'en':
            self.show_notice(tr('settings.stt_kotoba_ja_only_note'), 'error')
        self.stt_options_changed.emit(
            backend, self.selected_stt_segmenter(), self.selected_interviewer_silence_ms(), lang,
        )

    def _on_ui_language_changed(self):
        lang = self.selected_ui_language()
        self.storage.setValue('ui/language', lang)
        set_language(lang)
        self.show_notice(tr('settings.ui_language_restart_toast'))

    def _sync_silence_default_hint(self, *_):
        is_default = self.interviewer_silence_ms.value() == DEFAULT_INTERVIEWER_SILENCE_MS
        self.silence_default_hint.setText(
            tr('settings.silence_default_active', default_ms=DEFAULT_INTERVIEWER_SILENCE_MS)
            if is_default
            else tr('settings.silence_default_hint', default_ms=DEFAULT_INTERVIEWER_SILENCE_MS)
        )
        self.silence_reset_btn.setEnabled(not is_default)

    def _reset_stt_silence(self):
        self.interviewer_silence_ms.setValue(DEFAULT_INTERVIEWER_SILENCE_MS)
        self._on_stt_silence_changed()

    def _on_stt_silence_changed(self):
        ms = self.selected_interviewer_silence_ms()
        self._sync_silence_default_hint()
        self.storage.setValue('interview/interviewer_silence_ms', ms)
        self.stt_options_changed.emit(
            self.selected_stt_backend(),
            self.selected_stt_segmenter(),
            ms,
            self.selected_stt_language(),
        )

    def selected_stt_backend(self) -> str:
        mode = self.stt_backend.currentData()
        if mode == 'openai_api':
            return 'openai_api'
        mid = self.selected_stt_local_model()
        if mid:
            try:
                return get_model_spec(mid).backend_id
            except ValueError:
                pass
        saved = str(self.storage.value('dev/stt_backend', '') or '').strip()
        if saved and saved != 'openai_api':
            return saved
        return DEFAULT_ASR_BACKEND

    def selected_stt_segmenter(self) -> str:
        return self.stt_segmenter.currentData() or 'auto'

    def selected_stt_language(self) -> str:
        return self.stt_language.currentData() or 'auto'

    def selected_ui_language(self) -> str:
        return self.ui_language.currentData() or 'auto'

    def selected_interviewer_silence_ms(self) -> int:
        return int(self.interviewer_silence_ms.value())

    def selected_refiner(self) -> str:
        return self.refiner.currentData() or DEFAULT_REFINER

    def selected_analyzer(self) -> str:
        return self.analyzer.currentData() or DEFAULT_ANALYZER

    def selected_responder(self) -> str:
        # Fixed to cue_card per docs/answer-ux-design.md.
        return DEFAULT_RESPONDER

    def llm_config(self):
        mode = self.selected_thinking_mode()
        return LLMConfig(
            self.url.text().strip(),
            self.model.text().strip(),
            self.key.text().strip(),
            disable_qwen_thinking=(mode == 'off'),
            thinking_mode=mode,
            refiner_temperature=round(self.refiner_temperature.value(), 2),
            analyzer_temperature=round(self.analyzer_temperature.value(), 2),
            responder_temperature=round(self.responder_temperature.value(), 2),
        )

    def session_inputs(self, workspace=None):
        monitor, mic = self.monitor.currentData(), self.mic.currentData()
        if not monitor or not mic:
            raise ValueError("設定で相手の音声とマイクを選択してください。")
        if isinstance(monitor, PlaybackStream):
            try:
                current = next((stream for stream in self.playback_streams() if stream.index == monitor.index), None)
            except (ValueError, OSError, SubprocessError) as exc:
                raise ValueError("再生中の音声を確認できません。") from exc
            if current is None:
                raise ValueError("選んだアプリの音声が見つかりません。音声一覧を更新してください。")
            monitor = current
        if workspace is None:
            raise ValueError('先にワークスペースを選択してください。')
        config = workspace.config()
        return monitor, mic, config.settings(), workspace.load_index(config), self.llm_config()


def _discover_e2e_audio_dirs(repo_root: Path, preferred_ws: str = '') -> list[Path]:
    audio_root = repo_root / 'artifacts' / 'audio'
    if not audio_root.is_dir():
        return []
    found = [
        wav.parent
        for wav in sorted(audio_root.glob('*/*/interviewer.wav'))
        if (wav.parent / 'applicant.wav').is_file()
    ]
    if preferred_ws:
        found.sort(key=lambda p: (0 if p.parent.name == preferred_ws else 1, p.parent.name, p.name))
    return found


class _E2EReplayDialog(QDialog):
    def __init__(self, repo_root: Path, preferred_ws: str = '', parent=None):
        super().__init__(parent)
        self.repo_root = repo_root
        self.setWindowTitle('音声リプレイ（E2E 検証）')
        self.setMinimumWidth(460)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        desc = label(
            '2ch 録音音声（interviewer.wav / applicant.wav）を本番と同一の '
            'STT → 中段アナライザ → 回答案UI パイプラインへ流し込みます。\n'
            '実行結果は eval/results/e2e-latest.json（Git 管理外）へ自動上書き保存されます。'
        )
        desc.setProperty('muted', True)
        layout.addWidget(desc)

        form = QFormLayout()
        dir_row = QHBoxLayout()
        self.dir_combo = QComboBox()
        self.dir_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        for path in _discover_e2e_audio_dirs(repo_root, preferred_ws):
            self.dir_combo.addItem(f'{path.parent.name} / {path.name}', str(path))
        browse = QPushButton('別フォルダ…')
        browse.clicked.connect(self._browse)
        dir_row.addWidget(self.dir_combo, 1)
        dir_row.addWidget(browse)
        form.addRow('音声セット', dir_row)

        self.speed_combo = QComboBox()
        self.speed_combo.addItem('1.0x（本番実時間・推奨）', 1.0)
        self.speed_combo.addItem('1.5x（やや高速）', 1.5)
        self.speed_combo.addItem('2.0x（高速確認）', 2.0)
        self.speed_combo.currentIndexChanged.connect(self._sync_monitor_enabled)
        form.addRow('再生速度', self.speed_combo)

        self.monitor_check = QCheckBox('スピーカーから音声も同時再生する（1.0x 時のみ）')
        self.monitor_check.setChecked(True)
        form.addRow('', self.monitor_check)

        self.auto_check = QCheckBox('自動応答 ON（本番と同じ無音区切り＋中段アナライザ）')
        self.auto_check.setChecked(True)
        form.addRow('', self.auto_check)
        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText('リプレイ開始')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('キャンセル')
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.dir_combo.currentIndexChanged.connect(self._sync_monitor_enabled)
        self._sync_monitor_enabled()

    def _browse(self):
        start_dir = str(self.repo_root / 'artifacts' / 'audio')
        if not Path(start_dir).is_dir():
            start_dir = str(self.repo_root)
        chosen = QFileDialog.getExistingDirectory(self, '2ch 音声フォルダを選択', start_dir)
        if not chosen:
            return
        p = Path(chosen)
        if not ((p / 'interviewer.wav').is_file() and (p / 'applicant.wav').is_file()):
            return
        idx = self.dir_combo.findData(str(p))
        if idx < 0:
            self.dir_combo.addItem(f'{p.parent.name} / {p.name}', str(p))
            idx = self.dir_combo.count() - 1
        self.dir_combo.setCurrentIndex(idx)

    def _sync_monitor_enabled(self):
        path = self.selected_dir()
        has_mixed = bool(path is not None and (path / 'mixed.wav').is_file())
        is_1x = abs(float(self.speed_combo.currentData() or 1.0) - 1.0) < 1e-6
        self.monitor_check.setEnabled(has_mixed and is_1x)
        if not (has_mixed and is_1x):
            self.monitor_check.setChecked(False)
        self._ok_btn.setEnabled(path is not None)

    def selected_dir(self) -> Path | None:
        raw = self.dir_combo.currentData()
        return Path(raw) if raw else None


class PipelineStatusPanel(QWidget):
    """Compact developer-mode strip showing real-time status of STT/Refiner/Analyzer/Responder/Scheduler."""

    _LABELS = {
        'stt': ('STT', {
            'booting': ('準備中', '#f6b93b', '#2b2416'),
            'idle': ('待機中', '#9aa5b5', '#202630'),
            'listening': ('聴取中', '#64d2b4', '#182b27'),
            'decoding': ('認識中', '#5fd4e8', '#162b33'),
            'error': ('エラー', '#ff627d', '#361f27'),
        }),
        'refiner_u': ('Refiner(応)', {
            'idle': ('待機', '#9aa5b5', '#202630'),
            'bypass': (tr('pipeline.no_llm_badge'), '#8f9baa', '#202630'),
            'running': ('整形中', '#64d2b4', '#182b27'),
        }),
        'refiner_i': ('Refiner(面)', {
            'idle': ('待機', '#9aa5b5', '#202630'),
            'bypass': (tr('pipeline.no_llm_badge'), '#8f9baa', '#202630'),
            'running': ('整形中', '#8f8dff', '#22213b'),
        }),
        'analyzer': ('Analyzer', {
            'idle': ('待機', '#9aa5b5', '#202630'),
            'running': ('解析中', '#7aa2ff', '#1c263b'),
            'waiting': ('WAIT', '#f6b93b', '#2b2416'),
        }),
        'responder': ('Responder', {
            'idle': ('待機', '#9aa5b5', '#202630'),
            'streaming': ('生成中', '#c58af9', '#2b1f3a'),
        }),
        'scheduler': ('Scheduler', {
            'idle': ('待機', '#9aa5b5', '#202630'),
            'running': ('稼働中', '#7aa2ff', '#1c263b'),
            'queued': ('キュー待ち', '#f6b93b', '#2b2416'),
        }),
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('pipelineStatusPanel')
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(6)
        title = QLabel('パイプライン:')
        title.setStyleSheet('color: #8f9baa; font-size: 12px; font-weight: bold;')
        layout.addWidget(title)
        self._pills: dict[str, QLabel] = {}
        for key, (caption, _) in self._LABELS.items():
            pill = QLabel(f'{caption}: —')
            pill.setStyleSheet(
                'font-size: 12px; padding: 2px 8px; border-radius: 9px; '
                'border: 1px solid #343d48; background: #202630; color: #9aa5b5;'
            )
            layout.addWidget(pill)
            self._pills[key] = pill
        layout.addStretch()
        legend = QLabel('枠線: 灰点=認識中 / 灰実=STT確定 / 色点=整形中 / 色実=整形済')
        legend.setStyleSheet('color: #7d8a9c; font-size: 11px;')
        layout.addWidget(legend)
        self.setStyleSheet(
            'QWidget#pipelineStatusPanel { background: #171c24; border: 1px solid #2b3444; border-radius: 6px; }'
        )
        self.update_state({})

    def update_state(self, state: dict) -> None:
        rev = int(state.get('rev') or 0)
        for key, (caption, mapping) in self._LABELS.items():
            raw = str(state.get(key) or 'idle')
            text, fg, bg = mapping.get(raw, (raw, '#9aa5b5', '#202630'))
            suffix = f' (r{rev})' if (key == 'scheduler' and rev > 0) else ''
            pill = self._pills[key]
            pill.setText(f'{caption}: {text}{suffix}')
            pill.setStyleSheet(
                f'font-size: 12px; padding: 2px 8px; border-radius: 9px; '
                f'border: 1px solid {fg}; background: {bg}; color: {fg}; font-weight: bold;'
            )


class InterviewPage(QWidget):
    def __init__(self, *, review=False, title_text=None, compare_intents=False):
        super().__init__()
        self._review = review
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 12, 18, 14)
        layout.setSpacing(8)
        header_row = QHBoxLayout()
        header_row.setSpacing(12)
        self.heading = label(title_text or (tr('interview.eval_title') if review else tr('interview.title')))
        self.heading.setObjectName("headline")
        self.status = label()
        self.status.setObjectName("status")
        header_row.addWidget(self.heading)
        header_row.addWidget(self.status, 1)
        layout.addLayout(header_row)
        self.pipeline_panel = PipelineStatusPanel()
        self.pipeline_panel.hide()
        layout.addWidget(self.pipeline_panel)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.start = QPushButton(tr('interview.start'))
        self.start.setProperty("primary", True)
        self.end = QPushButton(tr('interview.end'))
        self.demo_run_btn = QPushButton(tr('demo.btn_download_and_try'))
        self.demo_run_btn.hide()
        self.demo_mute_btn = QPushButton(tr('demo.btn_sound_on'))
        self.demo_mute_btn.setCheckable(True)
        self.demo_mute_btn.hide()
        self.replay_e2e = QPushButton(tr('interview.replay_e2e'))
        self.replay_progress_label = label()
        self.replay_progress_label.setProperty("muted", True)
        self.replay_progress_label.hide()
        self.shortcut_hint = label(tr('interview.shortcut_hint'))
        self.shortcut_hint.setWordWrap(False)
        self.shortcut_hint.setProperty("muted", True)
        self.shortcut_hint.setStyleSheet("color: #7d8a9c; font-size: 11px;")
        self.ask = QPushButton(tr('interview.ask_now'))
        self.ask.setObjectName("ask")
        for btn in (self.start, self.end, self.demo_run_btn, self.demo_mute_btn, self.replay_e2e, self.ask):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        buttons.addWidget(self.start)
        buttons.addWidget(self.end)
        buttons.addWidget(self.demo_run_btn)
        buttons.addWidget(self.demo_mute_btn)
        buttons.addWidget(self.replay_e2e)
        buttons.addWidget(self.replay_progress_label)
        buttons.addStretch()
        buttons.addWidget(self.shortcut_hint)
        buttons.addWidget(self.ask)
        layout.addLayout(buttons)
        if review:
            for widget in (
                self.start, self.end, self.demo_run_btn, self.demo_mute_btn,
                self.replay_e2e, self.replay_progress_label, self.shortcut_hint, self.ask,
            ):
                widget.hide()
        self.controls = QHBoxLayout()
        layout.addLayout(self.controls)

        # Non-blocking inline save bar shown after ending a live interview with >= 1 utterance
        self.save_session_bar = QFrame()
        self.save_session_bar.setObjectName('saveSessionBar')
        self.save_session_bar.setStyleSheet(
            'QFrame#saveSessionBar { background: #1a2432; border: 1px solid #3c4f6b; border-radius: 8px; }'
        )
        sb_row = QHBoxLayout(self.save_session_bar)
        sb_row.setContentsMargins(12, 8, 12, 8)
        sb_row.setSpacing(8)
        self.save_session_label = QLabel(tr('interview.save_prompt'))
        self.save_session_label.setTextFormat(Qt.TextFormat.PlainText)
        self.save_session_label.setStyleSheet('color: #e6ebf2; font-size: 12px; font-weight: bold; background: transparent; border: 0;')
        self.save_session_name = QLineEdit()
        self.save_session_name.setPlaceholderText(tr('interview.save_name_placeholder'))
        self.save_session_name.setMinimumWidth(340)
        self.save_session_name.setMaximumWidth(480)
        self.save_interview_btn = QPushButton(tr('interview.save_as_interview'))
        self.save_interview_btn.setProperty('primary', True)
        self.save_practice_btn = QPushButton(tr('interview.save_as_practice'))
        self.save_sample_btn = QPushButton(tr('demo.btn_save_sample'))
        self.save_sample_btn.setProperty('primary', True)
        self.save_sample_btn.hide()
        self.discard_save_btn = QPushButton(tr('interview.discard_session'))
        self.discard_save_btn.clicked.connect(self.save_session_bar.hide)
        for w in (
            self.save_session_label,
            self.save_session_name,
            self.save_interview_btn,
            self.save_practice_btn,
            self.save_sample_btn,
            self.discard_save_btn,
        ):
            sb_row.addWidget(w)
        sb_row.addStretch(1)
        self.save_session_bar.hide()
        layout.addWidget(self.save_session_bar)

        # Post-save guidance bar pointing users to Workspace -> Session History
        self.saved_hint_bar = QFrame()
        self.saved_hint_bar.setObjectName('savedHintBar')
        self.saved_hint_bar.setStyleSheet(
            'QFrame#savedHintBar { background: #162b23; border: 1px solid #2c6e52; border-radius: 8px; }'
        )
        sh_row = QHBoxLayout(self.saved_hint_bar)
        sh_row.setContentsMargins(12, 8, 12, 8)
        sh_row.setSpacing(10)
        self.saved_hint_label = QLabel('')
        self.saved_hint_label.setTextFormat(Qt.TextFormat.PlainText)
        self.saved_hint_label.setWordWrap(True)
        self.saved_hint_label.setStyleSheet('color: #c8f3df; font-size: 12px; background: transparent; border: 0;')
        self.saved_hint_open_btn = QPushButton(tr('demo.btn_open_session_history'))
        self.saved_hint_open_btn.setProperty('primary', True)
        self.saved_hint_close_btn = QPushButton(tr('common.close'))
        self.saved_hint_close_btn.clicked.connect(self.saved_hint_bar.hide)
        sh_row.addWidget(self.saved_hint_label, 1)
        sh_row.addWidget(self.saved_hint_open_btn)
        sh_row.addWidget(self.saved_hint_close_btn)
        self.saved_hint_bar.hide()
        layout.addWidget(self.saved_hint_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, 1)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(10)
        conversation, answer = QGroupBox(), QGroupBox()
        splitter.addWidget(conversation)
        splitter.addWidget(answer)
        self.session_splitter = splitter
        # Seed the ratio after the panes have layouts; equal stretch preserves it on resize.
        for index in range(splitter.count()):
            splitter.setStretchFactor(index, 1)
        conversation.setObjectName('conversationPanel')
        self.conversation_panel = conversation
        history_layout = QVBoxLayout(conversation)
        history_layout.setContentsMargins(16, 14, 16, 14)
        history_title = label(tr('interview.conversation_heading'))
        history_title.setProperty("section", True)
        history_header = QHBoxLayout()
        history_header.addWidget(history_title)
        history_header.addStretch()
        self.timeline_legend = TimelineLegend()
        history_header.addWidget(self.timeline_legend)
        self.history_header = history_header
        history_layout.addLayout(history_header)
        self.history = TranscriptView(turn_numbers=review)
        if not review:
            self.history.set_stream_animation(True)
            tone(self.history, 'followLatest', 'true')
        history_layout.addWidget(self.history, 1)
        answer.setObjectName('answerPanel')
        answer_layout = QVBoxLayout(answer)
        answer_layout.setContentsMargins(12, 12, 12, 12)
        answer_layout.setSpacing(8)
        answer_title = label(tr('interview.answer_heading'))
        answer_title.setProperty("section", True)
        answer_header = QHBoxLayout()
        answer_header.addWidget(answer_title)
        answer_header.addStretch()
        self.latest_button = QPushButton(tr('interview.back_to_latest'))
        self.latest_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.latest_button.hide()
        self.latest_button.clicked.connect(self.clear_answer_selection)
        answer_header.addWidget(self.latest_button)
        answer_layout.addLayout(answer_header)
        self.answer_header = answer_header
        self.question_card = QGroupBox()
        self.question_card.setObjectName('questionCard')
        question_layout = QVBoxLayout(self.question_card)
        question_layout.setContentsMargins(10, 5, 10, 5)
        self.question = label()
        self.question.setObjectName('questionText')
        self.question.setProperty("muted", True)
        self.question.hide()
        self.question.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        question_layout.addWidget(self.question)
        self.question_card.hide()
        answer_layout.addWidget(self.question_card)
        self.compare_intents = compare_intents
        if compare_intents:
            self.intent_badges = IntentBadges(comparison=True, show_legend=True)
            answer_layout.addWidget(self.intent_badges)
        else:
            self.intent_badges = IntentBadges(comparison=False, show_legend=False, compact=True)
        answer_card = QGroupBox()
        answer_card.setObjectName('answerCard')
        body_layout = QVBoxLayout(answer_card)
        body_layout.setContentsMargins(9, 8, 9, 8)
        body_layout.setSpacing(4)
        if not compare_intents:
            body_layout.addWidget(self.intent_badges)
        self.answer = AnswerViewHost()
        body_layout.addWidget(self.answer, 1)
        self.answer_card = answer_card
        answer_layout.addWidget(answer_card, 1)
        self.source_card = QGroupBox()
        self.source_card.setObjectName('sourceCard')
        source_layout = QVBoxLayout(self.source_card)
        source_layout.setContentsMargins(9, 5, 9, 5)
        source_layout.setSpacing(4)
        self.sources_toggle = QPushButton(tr('interview.citations_toggle'))
        self.sources_toggle.setObjectName('sourcesToggle')
        self.sources_toggle.setCheckable(True)
        self.sources_toggle.setChecked(False)
        self.sources_toggle.setFlat(True)
        self.sources_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sources_toggle.toggled.connect(self._toggle_sources)
        source_layout.addWidget(self.sources_toggle)
        self.sources_body = QWidget()
        sources_body_layout = QVBoxLayout(self.sources_body)
        sources_body_layout.setContentsMargins(0, 2, 0, 2)
        sources_body_layout.setSpacing(6)
        self.sources = QListWidget()
        self.sources.setMaximumHeight(85)
        self.sources.currentRowChanged.connect(self._show_source)
        sources_body_layout.addWidget(self.sources)
        self.excerpt = text_view()
        self.excerpt.setObjectName("excerpt")
        self.excerpt.setMinimumHeight(50)
        self.excerpt.setMaximumHeight(82)
        sources_body_layout.addWidget(self.excerpt)
        self.sources_body.hide()
        source_layout.addWidget(self.sources_body)
        answer_layout.addWidget(self.source_card)
        self.source_card.hide()
        self.timing = label()
        self.timing.setObjectName("timing")
        self.timing.setProperty("muted", True)
        self.timing.hide()
        answer_layout.addWidget(self.timing)
        self._citations = ()
        self._show_developer_views = False
        self._last_timing = None
        self._answers = {}
        self._selected = None
        self._latest = ("", None, None)
        self._latest_key = None
        self.history.question_selected.connect(self.select_answer)
        self.history.selection_cleared.connect(self.clear_answer_selection)
        self.history.set_initial_topic_placeholder(True)
        splitter.setSizes([DESIGN_WINDOW_SIZE[0] * weight // 100 for weight in INTERVIEW_PANE_WEIGHTS])
        self._shortcuts: list[QShortcut] = []
        if not review:
            for seq, action in (
                (Qt.Key.Key_Return, 'ask'),
                (Qt.Key.Key_Enter, 'ask'),
                (Qt.Key.Key_Up, 'prev'),
                (Qt.Key.Key_Down, 'next'),
                (Qt.Key.Key_Escape, 'latest'),
            ):
                sc = QShortcut(QKeySequence(seq), self)
                sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
                sc.activated.connect(lambda act=action: self._handle_live_shortcut(act))
                self._shortcuts.append(sc)

    def _is_text_or_combo_focused(self) -> bool:
        fw = QApplication.focusWidget()
        return isinstance(fw, (QLineEdit, QComboBox))

    def _handle_live_shortcut(self, action: str):
        if self._is_text_or_combo_focused():
            return
        if action == 'ask':
            if self.ask.isEnabled():
                self.ask.click()
        elif action == 'prev':
            self.navigate_answer(-1)
        elif action == 'next':
            self.navigate_answer(1)
        elif action == 'latest':
            if self._selected is not None:
                self.clear_answer_selection()

    def navigate_answer(self, delta: int):
        """Move answer focus backward (delta < 0) or forward (delta > 0); stepping past latest returns to follow mode."""
        keys = sorted(self._answers)
        if not keys:
            return
        if self._selected is None:
            if delta < 0:
                target = keys[-2] if len(keys) >= 2 else keys[-1]
                self.select_answer(target)
                self.history.scroll_to_turn(target)
            return
        if self._selected not in keys:
            self.select_answer(keys[-1])
            self.history.scroll_to_turn(keys[-1])
            return
        new_idx = keys.index(self._selected) + delta
        if new_idx < 0:
            new_idx = 0
        if new_idx >= len(keys):
            self.clear_answer_selection()
            return
        target = keys[new_idx]
        self.select_answer(target)
        self.history.scroll_to_turn(target)

    def set_tags(self, tags: TagRegistry):
        self.intent_badges.set_tags(tags)
        self.history.set_tags(tags)
        self.answer.set_tags(tags)

    def clear_answer_selection(self):
        self.select_answer(None)

    def select_answer(self, key):
        self._selected = key
        self._refresh_answer()

    def _refresh_marks(self):
        marks = {key: proposal.intents for key, (_, proposal, _) in self._answers.items()
                 if proposal and proposal.intents}
        self.history.set_answers(self._answers, self._selected, marks)

    def _refresh_answer(self):
        self._refresh_marks()
        self.latest_button.setVisible(self._selected is not None)
        if not self._review:
            tone(self.history, 'followLatest', 'true' if self._selected is None else 'false')
        question, proposal, timing = self._answers.get(self._selected, self._latest)
        self.show_question(question)
        self.show_proposal(proposal)
        if isinstance(timing, str):
            self.timing.setText(timing)
            self.timing.setVisible(bool(timing))
        else:
            self.show_timing(timing)

    def reset_live_session(self):
        self._answers.clear()
        self._selected = None
        self._latest = ("", None, None)
        self._latest_key = None
        self._refresh_answer()

    def live_question(self, question):
        self._latest = (question, None, None)
        self._latest_key = None
        if self._selected is None:
            self._refresh_answer()

    def live_proposal(self, proposal):
        if proposal is None or not (proposal.text.strip() or proposal.intents):
            return
        key = next(t.end_ns for t in reversed(proposal.cutoff.history) if t.speaker == Speaker.INTERVIEWER)
        self._latest_key = key
        self._latest = (proposal.cutoff.question, proposal, self._latest[2])
        self._answers[key] = self._latest
        if self._selected in (None, key):
            self._refresh_answer()
        else:
            self._refresh_marks()

    def live_timing(self, timing):
        self._latest = (*self._latest[:2], timing)
        if self._latest_key is not None:
            self._answers[self._latest_key] = self._latest
        if self._selected in (None, self._latest_key):
            self._refresh_answer()

    def set_show_developer_views(self, enabled: bool) -> None:
        self._show_developer_views = bool(enabled)
        if self._last_timing is not None:
            self.show_timing(self._last_timing)

    def _update_sources_toggle_label(self):
        expanded = self.sources_toggle.isChecked()
        count = len(self._citations)
        if count:
            key = 'interview.citations_open_count' if expanded else 'interview.citations_toggle_count'
            self.sources_toggle.setText(tr(key, count=count))
        else:
            key = 'interview.citations_open' if expanded else 'interview.citations_toggle'
            self.sources_toggle.setText(tr(key))

    def _toggle_sources(self, expanded: bool):
        self.sources_body.setVisible(expanded)
        self._update_sources_toggle_label()

    def show_question(self, text):
        cleaned = (text or '').strip()
        self.question.setText(f"Q: {cleaned}" if cleaned else "")
        self.question.setVisible(bool(cleaned))
        self.question_card.setVisible(bool(cleaned))

    def show_proposal(self, proposal):
        intents = proposal.intents if proposal else ()
        if not self.compare_intents:
            self.intent_badges.show_intents(intents)
        if proposal is None:
            self.answer.clear()
        else:
            self.answer.set_proposal(replace(proposal, text=proposal.text.lstrip()))
        citations = proposal.citations if proposal else ()
        if citations != self._citations:
            selection = self.sources.currentRow()
            self._citations = citations
            self.sources.clear()
            self.source_card.setVisible(bool(citations))
            self._update_sources_toggle_label()
            for source in citations:
                path = ' › '.join((Path(source.path).name, *source.headings))
                self.sources.addItem(f"{path} · L{source.first_line}–{source.last_line}")
            if citations:
                row_height = self.sources.sizeHintForRow(0)
                self.sources.setFixedHeight(min(85, row_height * len(citations) + 14))
                self.sources.setCurrentRow(max(0, selection))
            else:
                self.excerpt.clear()

    def _show_source(self, row):
        if 0 <= row < len(self._citations):
            source = self._citations[row]
            self.excerpt.setPlainText(f"{source.path}\nL{source.first_line}–{source.last_line}\n\n{source.text}")

    def show_timing(self, timing):
        self._last_timing = timing
        self.timing.setVisible(timing is not None)
        if timing is None:
            self.timing.clear()
            return
        total_s = f"{timing.completion_ms / 1000:.2f}"
        if not self._show_developer_views:
            self.timing.setText(tr('interview.timing_simple', total_s=total_s))
            return
        first = "—" if timing.first_sentence_ms is None else f"{timing.first_sentence_ms / 1000:.2f}s"
        self.timing.setText(
            tr(
                'interview.timing_dev',
                flush_s=f"{timing.flush_ms / 1000:.2f}",
                first=first,
                total_s=total_s,
            )
        )





class ReplayPage(InterviewPage):
    busy_changed = Signal()
    analyzer_changed = Signal(str)

    def __init__(self, llm_config, model_factory):
        super().__init__(review=True, title_text='会話リプレイ', compare_intents=True)
        self.llm_config, self.model_factory = llm_config, model_factory
        self.workspace = self.conversation = self.job = None
        self.turns = ()
        self.gold = {}
        self.latest_button.setText('選択解除')
        self.queue = []
        self.batch_size = self.batch_errors = 0
        self._analyzer = None
        self._use_dialogue_run = False
        self._use_isolated_run = False
        self._isolated_planner = None
        self._topic_map = {}
        self._replay_dialogue = DialogueState()
        self._replay_recorded_upto = 0
        self.mode_combo = QComboBox()
        self.mode_combo.setAccessibleName('評価モード')
        self.mode_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.mode_combo.setMinimumContentsLength(14)
        self.mode_combo.addItem('単体評価（話題分割済み正解）', 'isolated')
        self.mode_combo.addItem('通し E2E（中段アナライザ経由）', 'e2e')
        self.mode_combo.currentIndexChanged.connect(lambda _: self._refresh_answer())
        self.generate_all = QPushButton('一括生成')
        self.generate_all.clicked.connect(self.start_batch)
        self.analyzer = QComboBox()
        self.analyzer.setAccessibleName('中段アナライザ')
        self.analyzer.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.analyzer.setMinimumContentsLength(16)
        self.analyzer.currentIndexChanged.connect(self._on_analyzer_changed)
        self.refresh_analyzers()
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(-0.01, 2.0)
        self.temperature.setSingleStep(0.1)
        self.temperature.setSpecialValueText('API 既定')
        self.temperature.setValue(-0.01)
        self.temperature.setAccessibleName('回答案の温度')
        self.avoid_repetition = QCheckBox('既出重複防止')
        self.avoid_repetition.setChecked(True)
        self.avoid_repetition.setToolTip('同じ話題で応募者が既に話した要点をプロンプトへ渡し、重複提案を抑えます')

        def _nowrap(text):
            w = label(text)
            w.setWordWrap(False)
            return w

        self.gen_controls = QHBoxLayout()
        self.gen_controls.setSpacing(8)
        self.gen_controls.addWidget(_nowrap('モード'))
        self.gen_controls.addWidget(self.mode_combo)
        self.gen_controls.addWidget(_nowrap('中段アナライザ'))
        self.gen_controls.addWidget(self.analyzer)
        self.gen_controls.addWidget(_nowrap('温度'))
        self.gen_controls.addWidget(self.temperature)
        self.gen_controls.addWidget(self.avoid_repetition)
        self.gen_controls.addWidget(self.generate_all)
        self.gen_controls.addStretch()
        self.layout().insertLayout(self.layout().indexOf(self.session_splitter), self.gen_controls)
        self.controls.addStretch()
        self.history.set_inline_generate(True)
        self.history.generate_requested.connect(self.generate_row)
        self.clear_conversation()

    def refresh_analyzers(self, selected: str | None = None):
        target = selected or self.analyzer.currentData() or DEFAULT_ANALYZER
        self.analyzer.blockSignals(True)
        try:
            self.analyzer.clear()
            for spec in list_analyzers():
                text = f'{spec.id}（既定）' if spec.id == DEFAULT_ANALYZER else spec.id
                self.analyzer.addItem(text, spec.id)
                self.analyzer.setItemData(self.analyzer.count() - 1, spec.description, Qt.ItemDataRole.ToolTipRole)
            idx = self.analyzer.findData(target)
            self.analyzer.setCurrentIndex(max(0, idx))
        finally:
            self.analyzer.blockSignals(False)

    def set_analyzer(self, name: str):
        idx = self.analyzer.findData(name)
        if idx < 0:
            self.refresh_analyzers(selected=name)
            return
        if self.analyzer.currentIndex() != idx:
            self.analyzer.blockSignals(True)
            try:
                self.analyzer.setCurrentIndex(idx)
            finally:
                self.analyzer.blockSignals(False)

    def _on_analyzer_changed(self):
        name = self.analyzer.currentData()
        if name:
            self.analyzer_changed.emit(name)

    def clear_conversation(self):
        self.workspace = self.conversation = None
        self.turns = ()
        self.gold, self._answers = {}, {}
        self._selected = None
        self._replay_dialogue = DialogueState()
        self._replay_recorded_upto = 0
        self._topic_map = {}
        self.history.set_topic_map({})
        self.history.set_turns(())
        self.status.setText('保存済みの会話を選んでください。')
        self._refresh_answer()

    def load_conversation(self, workspace, conversation):
        if self.job is not None:
            raise ValueError('生成が終わってから別の会話を開いてください。')
        gold = gold_labels(workspace, conversation)
        self.workspace, self.conversation = workspace, conversation
        self.turns = replay_turns(conversation)
        self.gold = {i: gold[t.id] for i, t in enumerate(conversation.turns, 1) if t.id in gold}
        self._answers = {i: (t.text, None, None) for i, t in enumerate(self.turns, 1)
                         if t.speaker == Speaker.INTERVIEWER}
        self._topic_map = load_session_topic_map(workspace.root, conversation)
        self.history.set_topic_map(self._topic_map)
        self.history.set_turns(tuple(Fragment(t.speaker, t.start_ns, t.end_ns, t.text) for t in self.turns))
        self._selected = next(iter(self._answers), None)
        self.status.setText(conversation.info.name)
        self._refresh_answer()

    def _refresh_answer(self):
        super()._refresh_answer()
        available = self.job is None and not self.queue
        is_e2e = self.mode_combo.currentData() == 'e2e'
        self.mode_combo.setEnabled(available and bool(self._answers))
        self.generate_all.setEnabled(available and bool(self._answers))
        self.analyzer.setEnabled(available and bool(self._answers) and is_e2e)
        self.temperature.setEnabled(available and bool(self._answers))
        self.avoid_repetition.setEnabled(available and bool(self._answers))
        self.history.set_inline_generate(True, available)
        proposal = self._answers.get(self._selected, ('', None, None))[1]
        predicted = proposal.intents if proposal else ()
        gold = self.gold.get(self._selected)
        self.intent_badges.show_intents(predicted, gold)

    def generate_row(self, key):
        if self.job is None and key in self._answers:
            self.select_answer(key)
            self._begin([key], batch=False)

    def start_batch(self):
        if self.job is None and self._answers:
            if self.model_factory is routed_model and self.mode_combo.currentData() == 'isolated' and self.gold:
                keys = [k for k in self._answers if k in self.gold]
            else:
                keys = list(self._answers)
            self._begin(keys, batch=True)

    def _isolated_cutoff(self, key: int) -> Cutoff:
        """Build a topic-scoped Cutoff from gold topic_map without invoking the mid-stage analyzer."""
        base = cutoff_at(self.turns, key)
        target_meta = self._topic_map.get(base.time_ns)
        if target_meta is None:
            return base
        scoped = tuple(
            turn for turn in base.history
            if (meta := self._topic_map.get(turn.end_ns)) is not None and meta.topic_id == target_meta.topic_id
        )
        if not scoped:
            return base
        fragments: list[str] = []
        for turn in reversed(scoped):
            if turn.speaker == Speaker.INTERVIEWER:
                fragments.append(turn.text.strip())
            elif fragments:
                break
        question = '\n'.join(reversed(fragments)) if fragments else base.question
        return Cutoff(base.time_ns, scoped, question)

    def _begin(self, keys, *, batch):
        try:
            config = self.workspace.config()
            self._settings = config.settings()
            records = self.workspace.records()
            self._search = self.workspace.validate(records, config=config)
            llm_config = self.llm_config()
            if self.temperature.value() >= 0:
                llm_config = replace(llm_config, temperature=self.temperature.value())
            ws_tags = self.workspace.tags()
            is_isolated = self.model_factory is routed_model and self.mode_combo.currentData() == 'isolated'
            analyzer_name = 'gold' if is_isolated else (self.analyzer.currentData() or DEFAULT_ANALYZER)
            responder_name = DEFAULT_RESPONDER
            self._use_isolated_run = is_isolated
            self._use_dialogue_run = self.model_factory is routed_model and not is_isolated
            self._analyzer = (dialogue_analyzer(llm_config, analyzer_name=analyzer_name, tags=ws_tags)
                              if self._use_dialogue_run else None)
            self._isolated_planner = (
                IntentPlanner(
                    None,
                    lambda prompt: OpenAIAnswerModel(llm_config, prompt=prompt),
                    responder=get_responder(responder_name),
                    tags=ws_tags,
                )
                if is_isolated else None
            )
            self._replay_dialogue = DialogueState()
            self._replay_recorded_upto = 0
            self._model = (
                None if is_isolated else (
                    routed_model(llm_config, analyzer_name=analyzer_name, responder_name=responder_name, tags=ws_tags)
                    if self.model_factory is routed_model else self.model_factory(llm_config)
                )
            )
        except (ValueError, OSError) as exc:
            self.status.setText(str(exc))
            return
        self.batch_size = len(keys) if batch else 0
        self.batch_errors = 0
        self.queue = keys
        self._next_job()
        self.busy_changed.emit()

    def _advance_replay_dialogue(self, upto_key: int):
        while self._replay_recorded_upto < upto_key and self._replay_recorded_upto < len(self.turns):
            idx = self._replay_recorded_upto
            turn = self.turns[idx]
            turn_id = self.conversation.turns[idx].id
            self._replay_dialogue.record(turn_id, turn)
            self._replay_recorded_upto += 1

    def _next_job(self):
        key = self.queue.pop(0)
        cutoff = self._isolated_cutoff(key) if self._use_isolated_run else cutoff_at(self.turns, key)
        self._job_key = key
        self._answers[key] = (cutoff.question, None, None)
        if self._use_isolated_run and self._isolated_planner is not None:
            raw_intents = self.gold.get(key) or ('experience',)
            spoken_used: tuple[str, ...] = ()
            if self.avoid_repetition.isChecked():
                prior_user = [t.text for t in cutoff.history[:-1] if t.speaker == Speaker.USER][-2:]
                spoken_used = tuple(p for txt in prior_user for p in extract_spoken_points_local(txt))
            items = tuple((str(intent_item), cutoff.question) for intent_item in raw_intents)
            routed, intents = self._isolated_planner._route_parts(
                cutoff, items, self._settings, self._search, spoken_points=spoken_used,
            )
            plan = self._isolated_planner.build_plan(routed, intents)
            static_model = _StaticPlanner(plan, self._isolated_planner.responder)
            self.job = AnswerGeneration(
                Interview(), cutoff, self._settings, self._search, static_model, monotonic_ns(), self,
            )
        elif self._use_dialogue_run and self._analyzer is not None:
            self._advance_replay_dialogue(key)
            force = not bool(self.batch_size)
            self.job = DialogueAnswerGeneration(
                Interview(),
                self._replay_dialogue,
                cutoff,
                self._settings,
                self._search,
                self._analyzer,
                self._model,
                monotonic_ns(),
                self,
                force=force,
                avoid_repetition=self.avoid_repetition.isChecked(),
            )
            self.job.analysis_ready.connect(self._replay_analysis_ready)
            self.job.question_ready.connect(self._replay_question_ready)
        else:
            self.job = AnswerGeneration(Interview(), cutoff, self._settings, self._search, self._model, monotonic_ns(), self)
        self.job.update.connect(self._update)
        self.job.outcome.connect(self._outcome)
        self.job.finished.connect(self._finished)
        self.status.setText(f'一括生成中：{self.batch_size - len(self.queue)} / {self.batch_size}'
                            if self.batch_size else '回答案を生成中…')
        self._refresh_answer()
        self.job.start()

    def _replay_analysis_ready(self, analysis):
        if analysis.action != TurnAction.WAIT:
            self._replay_dialogue.apply_analysis(analysis)
        if self.batch_size:
            self.history.set_topic_map(topic_map_from_dialogue_state(self._replay_dialogue))

    def _replay_question_ready(self, question: str):
        _, proposal, timing = self._answers[self._job_key]
        self._answers[self._job_key] = (question, proposal, timing)
        if self._selected == self._job_key:
            self._refresh_answer()

    def _update(self, proposal):
        self._answers[self._job_key] = (proposal.cutoff.question, proposal, None)
        if self._selected == self._job_key:
            self._refresh_answer()
        else:
            self._refresh_marks()

    def _outcome(self, timing, error):
        question, proposal, _ = self._answers[self._job_key]
        if error:
            label_text = error
        else:
            kind_text = '生成完了' if self.job.has_answer else '応答不要'
            label_text = f'{kind_text}：{timing.completion_ms / 1000:.2f} 秒' if timing is not None else kind_text
        self._answers[self._job_key] = (question, proposal, label_text)
        self._refresh_marks()
        if self.batch_size:
            self.batch_errors += bool(error)
        else:
            self.status.setText(error or ('生成完了' if self.job.has_answer else '応答不要'))
        if self._selected == self._job_key:
            self._refresh_answer()

    def _finished(self):
        job, self.job = self.job, None
        job.deleteLater()
        if self.queue:
            self._next_job()
            return
        if self.batch_size:
            self.status.setText(f'一括生成完了：{self.batch_size}件（失敗 {self.batch_errors}件）')
        self._refresh_answer()
        self.busy_changed.emit()


class MainWindow(QMainWindow):
    def __init__(self, session, *, storage=None, sources=list_sources,
                 playback_streams=list_playback_streams, model_factory=routed_model, workspace_path=None):
        super().__init__()
        self.session = session
        self.model_factory = model_factory
        storage = storage if storage is not None else TomlSettings(config_file())
        set_language(str(storage.value('ui/language', 'auto') or 'auto'))
        title = tr('nav.window_title')
        self.setWindowTitle(f'{title} [DEV]' if is_dev_env() else title)
        self.resize(*DESIGN_WINDOW_SIZE)
        palette = self.palette()
        for role, color in {
            QPalette.ColorRole.Window: "#1d232a", QPalette.ColorRole.Base: "#191e24",
            QPalette.ColorRole.Button: "#262e38", QPalette.ColorRole.WindowText: "#f1f3f6",
            QPalette.ColorRole.Text: "#f1f3f6", QPalette.ColorRole.ButtonText: "#f1f3f6",
            QPalette.ColorRole.PlaceholderText: "#aab3bf", QPalette.ColorRole.Highlight: "#403d91",
            QPalette.ColorRole.HighlightedText: "#ffffff",
        }.items():
            palette.setColor(role, QColor(color))
        self.setPalette(palette)
        self.setStyleSheet(_STYLE)
        self._active_sample_id: str = ''
        self._dismissed_sample_banners: set[str] = set()
        self._active_demo_preset: str | None = None
        self._pending_sample_save_preset: str | None = None
        self._last_saved_session_id: str | None = None
        self._was_replay_running: bool = False

        central = QWidget()
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)

        self.sample_banner = QFrame()
        self.sample_banner.setStyleSheet(
            'QFrame { background: #182a3d; border-bottom: 1px solid #2b4766; }'
            'QLabel { background: transparent; border: none; color: #dbe9f8; font-size: 12px; }'
        )
        banner_lay = QHBoxLayout(self.sample_banner)
        banner_lay.setContentsMargins(14, 7, 14, 7)
        banner_lay.setSpacing(10)
        self.sample_banner_text = QLabel(tr('demo.banner_text'))
        self.sample_banner_text.setWordWrap(True)
        banner_lay.addWidget(self.sample_banner_text, 1)
        self.sample_banner_try_btn = QPushButton(tr('demo.banner_try_btn'))
        self.sample_banner_try_btn.setProperty('primary', True)
        self.sample_banner_try_btn.clicked.connect(self._on_sample_banner_try)
        banner_lay.addWidget(self.sample_banner_try_btn)
        self.sample_banner_close_btn = QPushButton(tr('common.close'))
        self.sample_banner_close_btn.clicked.connect(self._dismiss_sample_banner)
        banner_lay.addWidget(self.sample_banner_close_btn)
        self.sample_banner.hide()
        central_layout.addWidget(self.sample_banner)

        self.tabs = QTabWidget()
        central_layout.addWidget(self.tabs, 1)
        self.setCentralWidget(central)
        self.interview = InterviewPage()
        self.settings = SettingsPage(storage, sources, playback_streams)
        self.tabs.addTab(self.interview, tr('nav.interview'))
        self.workspace_page = WorkspacePage(self.settings, workspace_path)
        self.tabs.addTab(self.workspace_page, tr('nav.workspace'))
        self.workspace_labels, self.workspace_buttons, self.workspace_switchers = [], [], []
        self.interview.controls.addLayout(self._workspace_bar())
        self._build_review()
        self.tabs.addTab(self.settings, tr('nav.settings'))
        self.workspace_page.changed.connect(self._sync_workspace)
        self.tabs.currentChanged.connect(self._workspace_tab_changed)
        self._sync_workspace()
        self.settings.show_developer_views.toggled.connect(self._toggle_developer_views)
        self.settings.stt_options_changed.connect(self._apply_stt_options)
        self.settings.import_sample_requested.connect(self._import_sample_from_settings)
        self._toggle_developer_views(self.settings.show_developer_views.isChecked())
        self._apply_stt_options(
            self.settings.selected_stt_backend(),
            self.settings.selected_stt_segmenter(),
            self.settings.selected_interviewer_silence_ms(),
            self.settings.selected_stt_language(),
        )
        view = self.interview
        view.start.clicked.connect(self._start)
        view.end.clicked.connect(self._end_interview)
        view.demo_run_btn.clicked.connect(self._on_demo_button_clicked)
        view.demo_mute_btn.toggled.connect(self._on_demo_mute_toggled)
        view.replay_e2e.clicked.connect(self._start_replay_e2e)
        view.ask.clicked.connect(session.ask)
        view.save_interview_btn.clicked.connect(lambda: self._save_current_session('interview'))
        view.save_practice_btn.clicked.connect(lambda: self._save_current_session('practice'))
        view.save_sample_btn.clicked.connect(self._save_sample_session)
        view.saved_hint_open_btn.clicked.connect(self._open_saved_session_history)
        session.status_changed.connect(self._show_status)
        session.capabilities_changed.connect(self._buttons)
        session.transcript_changed.connect(self._transcript)
        session.topics_changed.connect(self._topics)
        session.question_changed.connect(view.live_question)
        session.proposal_changed.connect(view.live_proposal)
        session.timing_changed.connect(view.live_timing)
        if hasattr(session, 'replay_progress'):
            session.replay_progress.connect(self._on_replay_progress)
        if hasattr(session, 'pipeline_state_changed'):
            session.pipeline_state_changed.connect(view.pipeline_panel.update_state)
            view.pipeline_panel.update_state(session.pipeline_state)
        self._show_status(session.status)
        self._buttons()

    def _workspace_bar(self):
        bar = QHBoxLayout()
        bar.setSpacing(8)
        switcher = QComboBox()
        switcher.setMinimumWidth(180)
        switcher.setMaximumWidth(280)
        switcher.setToolTip(tr('interview.workspace_switcher_tooltip'))
        switcher.activated.connect(lambda idx, cb=switcher: self.workspace_page.handle_switcher_activated(cb, idx))
        summary = label()
        summary.setWordWrap(True)
        summary.setTextFormat(Qt.TextFormat.PlainText)
        button = QPushButton(tr('interview.workspace_manage'))
        button.clicked.connect(self._open_workspace)
        bar.addWidget(switcher)
        bar.addWidget(summary, 1)
        bar.addWidget(button)
        self.workspace_switchers.append(switcher)
        self.workspace_labels.append(summary)
        self.workspace_buttons.append(button)
        return bar

    def _open_workspace(self):
        self.tabs.setCurrentWidget(self.workspace_page)

    def _workspace_tab_changed(self, index):
        if self.tabs.widget(index) in (self.interview, self.review):
            self._sync_workspace()

    def _build_review(self):
        repo_root = Path(__file__).resolve().parents[2]
        self.repo_root = repo_root
        self.review = QWidget()
        layout = QVBoxLayout(self.review)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        self.review_tabs = QTabWidget()
        layout.addWidget(self.review_tabs, 1)

        replay_tab = QWidget()
        replay_layout = QVBoxLayout(replay_tab)
        replay_layout.setContentsMargins(0, 6, 0, 0)
        bar = QHBoxLayout()
        bar.addLayout(self._workspace_bar(), 1)
        replay_layout.addLayout(bar)
        self.replay = ReplayPage(self.settings.llm_config, self.model_factory)
        self.replay.heading.hide()
        self.replay_sessions = QComboBox()
        self.replay_sessions.setAccessibleName('保存済みの会話')
        self.replay_sessions.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.replay_sessions.setMinimumContentsLength(18)
        self.replay_open = QPushButton('会話を開く')
        self.replay_open.clicked.connect(self._open_replay)
        self.replay.controls.insertWidget(0, self.replay_sessions, 1)
        self.replay.controls.insertWidget(1, self.replay_open)
        replay_layout.addWidget(self.replay, 1)
        self.replay.busy_changed.connect(self._buttons)
        self.review_tabs.addTab(replay_tab, tr('nav.replay'))

        self.single_turn_page = SingleTurnTestPage(self.settings.llm_config, repo_root=repo_root)
        self.single_turn_page.busy_changed.connect(self._buttons)
        self.review_tabs.addTab(self.single_turn_page, tr('nav.single_turn'))

        self.answer_report = AnswerReportWidget(repo_root=repo_root)
        self.review_tabs.addTab(self.answer_report, tr('nav.report'))

        self.stt_eval_page = STTEvalPage(self.settings.llm_config, repo_root=repo_root)
        self.stt_eval_page.busy_changed.connect(self._buttons)
        self.tabs.addTab(self.stt_eval_page, tr('nav.stt_eval'))
        self.refiner_eval_page = RefinerEvalPage(
            repo_root=repo_root,
            llm_config_provider=self.settings.llm_config,
            workspace_provider=lambda: (
                self.workspace_page.workspace.root if self.workspace_page.workspace is not None else None
            ),
        )
        self.refiner_eval_page.busy_changed.connect(self._buttons)
        self.tabs.addTab(self.refiner_eval_page, tr('nav.refiner_eval'))
        self.dialogue_eval_page = DialogueEvalPage(self.settings.llm_config, repo_root=repo_root)
        self.dialogue_eval_page.busy_changed.connect(self._buttons)
        self.tabs.addTab(self.dialogue_eval_page, tr('nav.dialogue_eval'))
        self.tabs.addTab(self.review, tr('nav.answer_eval'))
        self.settings.refiner_changed.connect(self._sync_refiner)
        self.refiner_eval_page.refiner_changed.connect(self._sync_refiner)
        self._sync_refiner(self.settings.refiner.currentData() or DEFAULT_REFINER)
        self.settings.analyzer_changed.connect(self._sync_analyzer)
        self.dialogue_eval_page.analyzer_changed.connect(self._sync_analyzer)
        self.replay.analyzer_changed.connect(self._sync_analyzer)
        self._sync_analyzer(self.settings.analyzer.currentData() or DEFAULT_ANALYZER)

    def _sync_refiner(self, name: str):
        self.settings.set_refiner(name)
        self.refiner_eval_page.set_refiner(name)

    def _sync_analyzer(self, name: str):
        self.settings.set_analyzer(name)
        self.dialogue_eval_page.set_analyzer(name)
        self.replay.set_analyzer(name)

    def _sync_workspace(self, *_):
        workspace = self.workspace_page.workspace
        current = self.replay.workspace
        if current is not None and (workspace is None or current.root != workspace.root):
            self.replay.clear_conversation()
        summary = tr('interview.workspace_none')
        path = ''
        if workspace is not None:
            path = str(workspace.root)
            try:
                config = workspace.config()
                try:
                    if self.workspace_page.job is not None:
                        state = tr('interview.workspace_preparing')
                    else:
                        workspace.load_index(config)
                        state = tr('interview.workspace_ready')
                except (ValueError, OSError) as exc:
                    state = str(exc)
                summary = state
            except (ValueError, OSError):
                summary = tr('interview.workspace_load_error')
        for switcher in self.workspace_switchers:
            self.workspace_page.populate_switcher_combo(switcher)
        for widget in self.workspace_labels:
            widget.setText(summary)
            widget.setToolTip(path)
        choices = self.replay_sessions
        selected = choices.currentData() if current and workspace and current.root == workspace.root else None
        choices.clear()
        store = ConversationStore(workspace.root) if workspace is not None else None
        if store is not None:
            try:
                for session_id in store.list_ids():
                    try:
                        conversation = store.load(session_id)
                    except (ValueError, OSError):
                        continue
                    choices.addItem(f'{conversation.info.name} · {session_id}', session_id)
            except (ValueError, OSError) as exc:
                self.replay.status.setText(str(exc))
        choices.setCurrentIndex(max(0, choices.findData(selected)))
        self.stt_eval_page.set_workspace(workspace)
        self.dialogue_eval_page.set_workspace(workspace)
        try:
            active_tags = workspace.tags() if workspace is not None else default_tag_registry()
        except (ValueError, OSError):
            active_tags = default_tag_registry()
        self.interview.set_tags(active_tags)
        self.replay.set_tags(active_tags)
        self.single_turn_page.set_workspace(workspace, active_tags)
        if workspace is not None:
            try:
                self.session.set_stt_initial_prompt(workspace.stt_initial_prompt())
            except (ValueError, OSError):
                pass
        self._sync_sample_ui()
        self._buttons()

    def _sync_sample_ui(self):
        ws = self.workspace_page.workspace
        sample_id = ''
        if ws is not None:
            try:
                cfg = ws.config()
                if cfg.sample_id and get_sample_workspace(cfg.sample_id) is not None:
                    sample_id = cfg.sample_id
            except (ValueError, OSError):
                sample_id = ''
        self._active_sample_id = sample_id
        is_sample = bool(sample_id)
        self.sample_banner.setVisible(is_sample and sample_id not in self._dismissed_sample_banners)
        self.interview.demo_run_btn.setVisible(is_sample)
        if is_sample:
            available = list_available_demo_presets(sample_id)
            self.interview.demo_run_btn.setText(
                tr('demo.btn_run_demo') if available else tr('demo.btn_download_and_try')
            )

    def _dismiss_sample_banner(self):
        if self._active_sample_id:
            self._dismissed_sample_banners.add(self._active_sample_id)
        self.sample_banner.hide()

    def _on_sample_banner_try(self):
        self.tabs.setCurrentWidget(self.interview)
        if self._active_sample_id and self.session.can_start:
            self._on_demo_button_clicked()

    def _on_demo_mute_toggled(self, muted: bool):
        self.interview.demo_mute_btn.setText(
            tr('demo.btn_sound_muted') if muted else tr('demo.btn_sound_on')
        )
        setter = getattr(self.session, 'set_replay_muted', None)
        if setter is not None:
            setter(muted)

    def _on_demo_button_clicked(self):
        sample_id = self._active_sample_id
        if not sample_id or not self.session.can_start:
            return
        dlg = DemoAudioDialog(sample_id, self)
        result = dlg.exec()
        self._sync_sample_ui()
        if result != QDialog.DialogCode.Accepted or not dlg.selected_preset_id:
            return
        preset_id = dlg.selected_preset_id
        triplet = resolve_demo_audio(sample_id, preset_id)
        if triplet is None:
            return
        interviewer_wav, _applicant_wav, mixed_wav = triplet
        self._active_demo_preset = preset_id
        self.interview.demo_mute_btn.blockSignals(True)
        self.interview.demo_mute_btn.setChecked(False)
        self.interview.demo_mute_btn.setText(tr('demo.btn_sound_on'))
        self.interview.demo_mute_btn.blockSignals(False)
        setter = getattr(self.session, 'set_replay_muted', None)
        if setter is not None:
            setter(False)
        self.start_replay_e2e_from_dir(
            interviewer_wav.parent,
            speed=1.0,
            monitor_audio=mixed_wav,
            auto_answer=True,
            write_snapshot=False,
        )

    def _toggle_developer_views(self, enabled):
        if not enabled and self.tabs.currentWidget() in (
            self.stt_eval_page, self.refiner_eval_page, self.dialogue_eval_page, self.review,
        ):
            self.tabs.setCurrentWidget(self.settings)
        self.tabs.setTabVisible(self.tabs.indexOf(self.stt_eval_page), enabled)
        self.tabs.setTabVisible(self.tabs.indexOf(self.refiner_eval_page), enabled)
        self.tabs.setTabVisible(self.tabs.indexOf(self.dialogue_eval_page), enabled)
        self.tabs.setTabVisible(self.tabs.indexOf(self.review), enabled)
        self.interview.pipeline_panel.setVisible(enabled)
        self.interview.replay_e2e.setVisible(enabled)
        self.interview.set_show_developer_views(enabled)
        if not enabled:
            self.interview.replay_progress_label.hide()
        self._apply_stt_options(
            self.settings.selected_stt_backend(),
            self.settings.selected_stt_segmenter(),
            self.settings.selected_interviewer_silence_ms(),
            self.settings.selected_stt_language(),
        )

    def _apply_stt_options(
        self,
        backend: str,
        segmenter: str,
        interviewer_silence_ms: int | None = None,
        language: str | None = None,
    ):
        api_base_url = self.settings.external_stt.api_base_url()
        if backend == 'openai_api' and not api_base_url:
            return
        setter = getattr(self.session, 'set_stt_options', None)
        if setter is not None:
            setter(
                backend=backend,
                segmenter=segmenter,
                interviewer_silence_ms=interviewer_silence_ms,
                language=language,
                local_model=self.settings.selected_stt_local_model(),
                api_base_url=api_base_url,
                api_model=self.settings.external_stt.api_model(),
                api_key=self.settings.external_stt.api_key(),
            )

    def _open_replay(self):
        if not self.settings.show_developer_views.isChecked():
            return
        session_id = self.replay_sessions.currentData()
        ws = self.workspace_page.workspace
        store = ConversationStore(ws.root) if ws is not None else None
        if not session_id or store is None:
            return
        try:
            self.replay.load_conversation(ws, store.load(session_id))
        except (ValueError, OSError) as exc:
            self.replay.status.setText(str(exc))

    def _show_status(self, text):
        tone(self.interview.status, "severity", self.session.status_severity)
        self.interview.status.setText(text)

    def _on_replay_progress(self, cur_ms: int, total_ms: int):
        cur_s, total_s = cur_ms // 1000, total_ms // 1000
        self.interview.replay_progress_label.setText(
            f'{cur_s // 60:02d}:{cur_s % 60:02d} / {total_s // 60:02d}:{total_s % 60:02d}'
        )
        self.interview.replay_progress_label.show()

    def _buttons(self):
        self.interview.start.setEnabled(self.session.can_start)
        self.interview.end.setEnabled(self.session.capture.running)
        self.interview.end.setText(tr('interview.stop') if self.session.replay_running else tr('interview.end'))
        self.interview.demo_run_btn.setEnabled(self.session.can_start)
        self.interview.demo_mute_btn.setVisible(self.session.replay_running)
        self.interview.replay_e2e.setEnabled(self.session.can_start)
        if self._was_replay_running and not self.session.replay_running:
            self._show_demo_save_bar_if_needed()
        self._was_replay_running = bool(self.session.replay_running)
        if not self.session.replay_running:
            self.interview.replay_progress_label.hide()
        self.interview.ask.setEnabled(self.session.can_ask)
        self.settings.setEnabled(not self.session.capture.running)
        workspace_available = (not self.session.capture.running and self.replay.job is None
                               and self.single_turn_page.job is None
                               and self.stt_eval_page.worker is None
                               and self.refiner_eval_page.worker is None
                               and self.dialogue_eval_page.worker is None)
        self.workspace_page.setEnabled(workspace_available)
        for switcher in self.workspace_switchers:
            switcher.setEnabled(workspace_available)
        for button in self.workspace_buttons:
            button.setEnabled(workspace_available)
        self.replay_sessions.setEnabled(self.replay.job is None and self.replay_sessions.count() > 0)
        self.replay_open.setEnabled(self.replay_sessions.isEnabled())

    def _import_sample_from_settings(self, sample_id: str):
        dest = self.workspace_page.import_sample(sample_id)
        if dest is not None:
            self.settings.show_notice(tr('demo.import_sample_ok', name=dest.name))

    def _open_saved_session_history(self):
        self.interview.saved_hint_bar.hide()
        self.tabs.setCurrentWidget(self.workspace_page)
        self.workspace_page.open_sessions_tab(self._last_saved_session_id)

    def _set_save_bar_sample_mode(self, is_sample: bool) -> None:
        self.interview.save_interview_btn.setVisible(not is_sample)
        self.interview.save_practice_btn.setVisible(not is_sample)
        self.interview.save_sample_btn.setVisible(is_sample)

    def _show_demo_save_bar_if_needed(self) -> bool:
        preset_id = self._active_demo_preset
        if not preset_id:
            return False
        self._active_demo_preset = None
        ws = self.workspace_page.workspace
        units_count = len(self.session.dialogue.units)
        if ws is None or units_count == 0:
            return False
        self._pending_sample_save_preset = preset_id
        started = getattr(self, '_session_started_at', None) or datetime.now().astimezone()
        preset_label = tr('demo.preset_quick_short') if preset_id == 'quick' else tr('demo.preset_full_short')
        default_name = tr('demo.saved_session_name', preset=preset_label, stamp=started.strftime('%Y-%m-%d %H:%M'))
        preset = get_demo_preset(self._active_sample_id, preset_id)
        if preset is not None:
            try:
                existing = ConversationStore(ws.root).load(preset.session_id)
                if existing.info.name.strip():
                    default_name = existing.info.name.strip()
            except (ValueError, OSError):
                pass
        self.interview.save_session_label.setText(tr('demo.save_prompt_count', count=units_count))
        self.interview.save_session_name.setText(default_name)
        self._set_save_bar_sample_mode(True)
        self.interview.saved_hint_bar.hide()
        self.interview.save_session_bar.show()
        return True

    def _save_sample_session(self):
        ws = self.workspace_page.workspace
        if ws is None or not self.session.dialogue.units:
            self.interview.save_session_bar.hide()
            return
        preset_id = self._pending_sample_save_preset or 'quick'
        preset = get_demo_preset(self._active_sample_id, preset_id)
        target_session_id = preset.session_id if preset is not None else None
        store = ConversationStore(ws.root)
        existing_started_at = None
        existing_name = ''
        if target_session_id:
            try:
                existing = store.load(target_session_id)
                existing_started_at = existing.info.started_at
                existing_name = existing.info.name.strip()
            except (ValueError, OSError):
                # Parse timestamp prefix from target_session_id (YYYY-MM-DD_HH-MM-SS-...) if missing on disk.
                try:
                    existing_started_at = datetime.strptime(target_session_id[:19], '%Y-%m-%d_%H-%M-%S').replace(
                        tzinfo=timezone.utc
                    )
                except ValueError:
                    existing_started_at = None
        started = existing_started_at or getattr(self, '_session_started_at', None) or datetime.now().astimezone()
        preset_label = tr('demo.preset_quick_short') if preset_id == 'quick' else tr('demo.preset_full_short')
        name = (
            self.interview.save_session_name.text().strip()
            or existing_name
            or tr('demo.saved_session_name', preset=preset_label, stamp=started.strftime('%Y-%m-%d %H:%M'))
        )
        info = SessionInfo(
            name=name,
            kind='example',
            started_at=started,
            variant='live_stt',
        )
        try:
            saved = store.save_dialogue(
                info,
                self.session.dialogue,
                self.interview._answers,
                overwrite_session_id=target_session_id,
            )
        except (ValueError, OSError) as exc:
            self._show_status(tr('interview.save_session_error', error=exc))
            return
        self._pending_sample_save_preset = None
        self._last_saved_session_id = saved.id
        self.interview.save_session_bar.hide()
        self.workspace_page.reload_workspace()
        self.interview.saved_hint_label.setText(tr('demo.saved_history_hint', name=saved.info.name))
        self.interview.saved_hint_bar.show()
        self._show_status(tr('demo.saved_session_status', name=saved.info.name))

    def _end_interview(self):
        ws = self.workspace_page.workspace
        was_demo = self._active_demo_preset is not None
        self.session.end()
        if was_demo:
            self._show_demo_save_bar_if_needed()
            return
        units_count = len(self.session.dialogue.units)
        if ws is not None and units_count > 0:
            started = getattr(self, '_session_started_at', None) or datetime.now().astimezone()
            self.interview.save_session_label.setText(tr('interview.save_prompt_count', count=units_count))
            self.interview.save_session_name.setText(
                tr('interview.default_session_name', stamp=started.strftime('%Y-%m-%d %H:%M'))
            )
            self._set_save_bar_sample_mode(False)
            self.interview.saved_hint_bar.hide()
            self.interview.save_session_bar.show()

    def _save_current_session(self, kind: str):
        ws = self.workspace_page.workspace
        if ws is None or not self.session.dialogue.units:
            self.interview.save_session_bar.hide()
            return
        started = getattr(self, '_session_started_at', None) or datetime.now().astimezone()
        name = self.interview.save_session_name.text().strip() or tr(
            'interview.default_session_name', stamp=started.strftime('%Y-%m-%d %H:%M')
        )
        info = SessionInfo(
            name=name,
            kind='interview' if kind == 'interview' else 'practice',
            started_at=started,
            variant='live_stt',
        )
        try:
            saved = ConversationStore(ws.root).save_dialogue(info, self.session.dialogue, self.interview._answers)
        except (ValueError, OSError) as exc:
            self._show_status(tr('interview.save_session_error', error=exc))
            return
        self.interview.save_session_bar.hide()
        self.workspace_page.reload_workspace()
        kind_label = tr('interview.kind_interview') if info.kind == 'interview' else tr('interview.kind_practice')
        self._show_status(tr('interview.saved_session_status', kind_label=kind_label, name=saved.info.name))

    def _start_replay_e2e(self):
        ws = self.workspace_page.workspace
        preferred = ws.root.name if ws is not None else ''
        dlg = _E2EReplayDialog(self.repo_root, preferred_ws=preferred, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        audio_dir = dlg.selected_dir()
        if audio_dir is None:
            return
        speed = float(dlg.speed_combo.currentData() or 1.0)
        monitor_wav = (audio_dir / 'mixed.wav') if dlg.monitor_check.isChecked() else None
        self.start_replay_e2e_from_dir(
            audio_dir,
            speed=speed,
            monitor_audio=monitor_wav,
            auto_answer=dlg.auto_check.isChecked(),
        )

    def start_replay_e2e_from_dir(
        self,
        audio_dir: Path,
        *,
        speed: float = 1.0,
        monitor_audio: Path | None = None,
        auto_answer: bool = True,
        snapshot_path: Path | None = None,
        write_snapshot: bool = True,
    ):
        try:
            ws = self.workspace_page.workspace
            if ws is None:
                raise ValueError('先にワークスペースを選択してください。')
            config = ws.config()
            search = ws.load_index(config)
            llm_cfg = self.settings.llm_config()
            use_default = self.model_factory is routed_model
            analyzer_name = self.settings.selected_analyzer()
            refiner_name = self.settings.selected_refiner()
            ws_tags = ws.tags()
            model = (routed_model(llm_cfg,
                                  analyzer_name=analyzer_name,
                                  responder_name=self.settings.selected_responder(),
                                  tags=ws_tags)
                     if use_default else self.model_factory(llm_cfg))
            analyzer = (dialogue_analyzer(llm_cfg, analyzer_name=analyzer_name, tags=ws_tags)
                        if use_default else None)
            try:
                refiner = build_refiner(refiner_name, llm_cfg) if use_default else build_refiner('passthrough')
            except ValueError:
                refiner = build_refiner('merge_bubbles_v1')
            paths = (audio_dir / 'interviewer.wav', audio_dir / 'applicant.wav')
            snap = (
                (snapshot_path if snapshot_path is not None else (self.repo_root / 'eval/results/e2e-latest.json'))
                if write_snapshot else None
            )
            self.interview.save_session_bar.hide()
            self.interview.saved_hint_bar.hide()
            self.interview.reset_live_session()
            self._session_started_at = datetime.now().astimezone()
            self.session.start_replay_e2e(
                paths,
                config.settings(),
                search,
                model,
                auto_answer=auto_answer,
                avoid_repetition=self.settings.avoid_repetition.isChecked(),
                analyzer=analyzer,
                refiner=refiner,
                speed=speed,
                monitor_audio=monitor_audio,
                snapshot_path=snap,
                meta={
                    'workspace': ws.root.name,
                    'audio_set': f'{audio_dir.parent.name}/{audio_dir.name}',
                    'model': llm_cfg.model,
                    'stt_backend': self.settings.selected_stt_backend(),
                    'stt_segmenter': resolve_segmenter_id(
                        self.settings.selected_stt_backend(),
                        self.settings.selected_stt_segmenter(),
                    ),
                    'interviewer_silence_ms': self.settings.selected_interviewer_silence_ms(),
                    'refiner': refiner_name if use_default else 'passthrough',
                    'analyzer': analyzer_name if use_default else 'custom',
                    'stt_initial_prompt': ws.stt_initial_prompt(),
                },
            )
        except (ValueError, OSError) as exc:
            self._show_status(str(exc))

    def _start(self):
        try:
            if self.workspace_page.job is not None:
                raise ValueError('資料の準備が終わってから面接を開始してください。')
            monitor, mic, settings, search, config = self.settings.session_inputs(self.workspace_page.workspace)
            use_default = self.model_factory is routed_model
            analyzer_name = self.settings.selected_analyzer()
            refiner_name = self.settings.selected_refiner()
            ws_tags = (self.workspace_page.workspace.tags()
                       if self.workspace_page.workspace is not None else default_tag_registry())
            model = (routed_model(config,
                                  analyzer_name=analyzer_name,
                                  responder_name=self.settings.selected_responder(),
                                  tags=ws_tags)
                     if use_default else self.model_factory(config))
            analyzer = dialogue_analyzer(config, analyzer_name=analyzer_name, tags=ws_tags) if use_default else None
            try:
                refiner = build_refiner(refiner_name, config) if use_default else build_refiner('passthrough')
            except ValueError:
                refiner = build_refiner('merge_bubbles_v1')
            self.interview.save_session_bar.hide()
            self.interview.saved_hint_bar.hide()
            self.interview.reset_live_session()
            self._session_started_at = datetime.now().astimezone()
            self.session.start(monitor, mic, settings, search, model,
                               auto_answer=self.settings.auto.isChecked(),
                               avoid_repetition=self.settings.avoid_repetition.isChecked(),
                               analyzer=analyzer,
                               refiner=refiner)
        except (ValueError, OSError) as exc:
            self.tabs.setCurrentWidget(self.settings)
            self.settings.show_notice(str(exc), "error")

    def _topics(self):
        self.interview.history.set_topic_map(topic_map_from_dialogue_state(self.session.dialogue))

    def _transcript(self):
        view = self.interview
        units = self.session.dialogue.units
        refining_ids = self.session.refining_unit_ids
        if units:
            turns = []
            for unit in units:
                if unit.unit_id in refining_ids:
                    stage = 'refining'
                elif unit.refined or unit.backchannel:
                    # Backchannels intentionally skip Stage 1.5 refinement; if rendered as a
                    # standalone bubble (e.g. following the same speaker), style with speaker color.
                    stage = 'refined'
                else:
                    stage = 'stt_final'
                turns.append(Fragment(unit.speaker, unit.start_ns, unit.end_ns, unit.text, True, stage))
        else:
            turns = [Fragment(turn.speaker, turn.start_ns, turn.end_ns, turn.text, True, 'stt_final')
                     for turn in self.session.interview.history]
        turns.extend(Fragment(speaker, start, start, text, False, 'stt_interim')
                     for speaker, text in self.session.interims.items() if text
                     for start in (self.session.interim_starts[speaker],))
        view.history.set_turns(tuple(sorted(turns, key=lambda turn: (not turn.final, turn.start_ns))))

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, "_boot_scheduled", False):
            self._boot_scheduled = True
            ws = self.workspace_page.workspace
            if ws is not None:
                try:
                    self.session.set_stt_initial_prompt(ws.stt_initial_prompt())
                except (ValueError, OSError):
                    pass
            if (
                self.settings.selected_stt_backend() == 'openai_api'
                and self.settings.external_stt.server_autostart()
                and self.settings.external_stt.server_command()
            ):
                self.settings.external_stt.server_manager.start(
                    self.settings.external_stt.server_command(),
                    base_url=self.settings.external_stt.api_base_url(),
                )
            QTimer.singleShot(0, self, self.session.boot)

    def closeEvent(self, event: QCloseEvent):
        if self.workspace_page.job is not None:
            self._open_workspace()
            event.ignore()
            return
        if self.replay.job is not None:
            self.replay.queue.clear()
            self.replay.job.cancel()
            self.replay.job.wait()
        self.single_turn_page.stop_worker()
        self.stt_eval_page.stop_worker()
        self.refiner_eval_page.stop_worker()
        self.dialogue_eval_page.stop_worker()
        self.settings.stt_smoke_test.stop()
        self.settings.external_stt.server_manager.stop()
        self.session.close()
        super().closeEvent(event)
