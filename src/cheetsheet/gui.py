"""The two-screen PySide6 desktop interface."""

from dataclasses import replace
import os
from subprocess import SubprocessError
from pathlib import Path
from time import monotonic_ns
from uuid import uuid4

from PySide6.QtCore import QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QCloseEvent, QPalette
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QMainWindow, QPlainTextEdit, QPushButton,
    QScrollArea, QSplitter, QStackedWidget, QTabWidget, QVBoxLayout, QWidget,
)

from .answer_view import AnswerViewHost, ParallelCompareDeck
from .audio import PlaybackStream, list_playback_streams, list_sources
from .classifiers import DEFAULT_CLASSIFIER, list_classifiers
from .core import Interview, InterviewSettings, Proposal, Speaker
from .eval_view import EvalBenchmarkPage
from .full_eval import EvaluationBatch, EvaluationStore
from .generation import routed_model
from .intent_badges import IntentBadges
from .replay import cutoff_at, gold_labels, replay_turns
from .attempts import Attempt, AttemptStore, Conditions
from .responders import DEFAULT_RESPONDER, list_responders
from .session import AnswerGeneration, ParallelAnswerGeneration
from .llm import LLMConfig
from .search import DocumentIndex
from .transcript_layout import Fragment
from .transcript_view import LAYOUTS, TimelineLegend, TranscriptView
from .workspace_view import WorkspacePage


DESIGN_WINDOW_SIZE = (1280, 800)
INTERVIEW_PANE_WEIGHTS = (45, 55)


_STYLE = """
QWidget { font-size: 14px; color: #f1f3f6; }
QMainWindow, QTabWidget::pane { background: #1d232a; }
QTabWidget::pane { border: 0; border-top: 1px solid #343d48; }
QTabBar::tab { color: #aab3bf; padding: 12px 28px; border-bottom: 2px solid transparent; }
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
QLineEdit, QComboBox, QDoubleSpinBox, QListWidget {
    background: #191e24; border: 1px solid #424d5b; border-radius: 6px; padding: 5px 8px;
    color: #f1f3f6; selection-background-color: #403d91; selection-color: white;
}
QComboBox QAbstractItemView { background: #191e24; border: 1px solid #424d5b; selection-background-color: #403d91; }
QGroupBox { background: #191e24; border: 1px solid #343d48; border-radius: 10px; }
QSplitter::handle { background: #1d232a; }
QSplitter::handle:hover { background: #424d5b; }
QPlainTextEdit, QTextEdit#transcript { background: #191e24; border: 0; selection-background-color: #403d91; selection-color: white; }
QGroupBox#answerPanel { background: #151a21; border: 1px solid #424d62; }
QGroupBox#conversationPanel { background: #171c24; border: 1px solid #424d62; }
QGroupBox#conversationPanel QTextEdit#transcript {
    background: #191f28; border: 1px solid #343f50; border-radius: 7px; padding: 3px;
}
QFrame#intentCard, QGroupBox#answerCard, QGroupBox#questionCard, QGroupBox#sourceCard {
    background: #1d242e; border: 1px solid #3b4658; border-radius: 8px;
}
QPlainTextEdit#answer, QLabel#questionText { font-size: 20px; }
QPlainTextEdit#answer { background: #1d242e; color: white; }
QPlainTextEdit#excerpt { background: #1d232a; border-radius: 6px; color: #c5ccd6; font-size: 13px; }
QLabel#timing { font-size: 12px; }
QScrollBar:vertical { background: transparent; width: 9px; margin: 0; }
QScrollBar::handle:vertical { background: #454f5d; min-height: 26px; border-radius: 4px; }
QScrollBar::handle:vertical:hover { background: #647186; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
"""
_INGCROWD = Path(__file__).resolve().parents[2] / "artifacts" / "ingcrowd"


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


class SettingsPage(QWidget):
    classifier_changed = Signal(str)
    responder_changed = Signal(str)

    def __init__(self, storage: QSettings, sources, playback_streams):
        super().__init__()
        self.storage, self.sources, self.playback_streams = storage, sources, playback_streams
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
        self.monitor, self.mic = QComboBox(), QComboBox()
        form.addRow("相手の音声", self.monitor)
        form.addRow("本人のマイク", self.mic)
        refresh = QPushButton("音声一覧を更新")
        refresh.clicked.connect(self.refresh_sources)
        form.addRow("", refresh)
        self.url = QLineEdit(storage.value("llm/url", "http://127.0.0.1:8000/v1"))
        self.model = QLineEdit(storage.value("llm/model", "nvidia/Qwen3.6-35B-A3B-NVFP4"))
        self.thinking = QCheckBox("対応する Qwen API の推論モードを無効にする")
        self.thinking.setChecked(storage.value("llm/disable_thinking", True, type=bool))
        self.key = QLineEdit(os.environ.get("OPENAI_API_KEY", ""))
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.key.setPlaceholderText("認証不要なら空欄・ディスクには保存しません")
        form.addRow("LLM 接続先", self.url)
        form.addRow("モデル ID", self.model)
        form.addRow("API キー", self.key)
        form.addRow("", self.thinking)
        self.auto = QCheckBox("相手の発話が約0.9秒止まったら回答案を生成する")
        self.auto.setChecked(storage.value("interview/auto_answer", True, type=bool))
        form.addRow("自動生成", self.auto)
        self.timeline_hover = QCheckBox("マウスを重ねた発言を強調する")
        self.timeline_hover.setChecked(storage.value("ui/timeline_hover", True, type=bool))
        self.timeline_hover.toggled.connect(lambda enabled: storage.setValue("ui/timeline_hover", enabled))
        form.addRow("タイムライン", self.timeline_hover)
        self.developer_mode = QCheckBox()
        self.developer_mode.setChecked(storage.value('ui/developer_mode', False, type=bool))
        self.developer_mode.toggled.connect(lambda enabled: storage.setValue('ui/developer_mode', enabled))
        form.addRow('開発者モード', self.developer_mode)
        self.classifier = QComboBox()
        self.classifier.setAccessibleName('種別判定器')
        self.classifier.currentIndexChanged.connect(self._on_classifier_changed)
        form.addRow('種別判定器', self.classifier)
        self.refresh_classifiers(selected=storage.value('dev/classifier', DEFAULT_CLASSIFIER))
        self.responder = QComboBox()
        self.responder.setAccessibleName('回答形式')
        self.responder.currentIndexChanged.connect(self._on_responder_changed)
        form.addRow('回答形式', self.responder)
        self.refresh_responders(selected=storage.value('dev/responder', DEFAULT_RESPONDER))
        self.developer_mode.toggled.connect(self._update_developer_rows)
        self._update_developer_rows(self.developer_mode.isChecked())
        save = QPushButton("設定を保存")
        save.setProperty("primary", True)
        save.clicked.connect(self.save)
        layout.addWidget(save, alignment=Qt.AlignmentFlag.AlignRight)
        disclosure = label("回答生成時に、実際の会話と関連資料の抜粋を指定した API に送信します。音声はローカル処理です。")
        disclosure.setProperty("muted", True)
        layout.addWidget(disclosure)
        self.notice = label()
        layout.addWidget(self.notice)
        layout.addStretch()
        self.refresh_sources()

    def refresh_sources(self):
        try:
            sources = self.sources()
        except (ValueError, OSError, SubprocessError):
            self.show_notice("音声入力元を取得できません。PipeWire と pactl を確認してください。", "warning")
            return
        try:
            streams = self.playback_streams()
        except (ValueError, OSError, SubprocessError):
            streams = []
        for combo, monitor, key, default in [
            (self.monitor, True, "audio/monitor", "@DEFAULT_MONITOR@"),
            (self.mic, False, "audio/mic", "@DEFAULT_SOURCE@"),
        ]:
            selected = combo.currentData() or self.storage.value(key, default)
            combo.clear()
            combo.addItem("システムデフォルト", default)
            if monitor:
                for stream in streams:
                    combo.addItem(stream.label, stream)
            for source in sources:
                if source.monitor == monitor:
                    combo.addItem(source.label, source.name)
            if isinstance(selected, PlaybackStream) and combo.findData(selected) < 0:
                combo.addItem(f"{selected.label}（未接続）", selected)
            combo.setCurrentIndex(max(0, combo.findData(selected)))
        self.show_notice("")

    def show_notice(self, message, severity="normal"):
        tone(self.notice, "severity", severity)
        self.notice.setText(message)
        self.notice.setVisible(bool(message))

    def save(self):
        monitor = self.monitor.currentData()
        if isinstance(monitor, PlaybackStream):
            self.storage.remove("audio/monitor")  # playback IDs are session-local
        elif monitor:
            self.storage.setValue("audio/monitor", monitor)
        for key, value in {
            "audio/mic": self.mic.currentData(),
            "llm/url": self.url.text().strip(), "llm/model": self.model.text().strip(),
            "llm/disable_thinking": self.thinking.isChecked(),
            "interview/auto_answer": self.auto.isChecked(),
        }.items():
            self.storage.setValue(key, value)
        self.storage.sync()
        if self.storage.status() == QSettings.Status.NoError:
            self.show_notice("設定を保存しました。")
        else:
            self.show_notice("設定をディスクに保存できませんでした。", "error")

    def refresh_classifiers(self, selected: str | None = None):
        target = selected or self.classifier.currentData() or DEFAULT_CLASSIFIER
        self.classifier.blockSignals(True)
        try:
            self.classifier.clear()
            for spec in list_classifiers():
                self.classifier.addItem(spec.label, spec.id)
                self.classifier.setItemData(self.classifier.count() - 1, spec.description, Qt.ItemDataRole.ToolTipRole)
            idx = self.classifier.findData(target)
            self.classifier.setCurrentIndex(max(0, idx))
        finally:
            self.classifier.blockSignals(False)

    def set_classifier(self, name: str):
        idx = self.classifier.findData(name)
        if idx < 0:
            self.refresh_classifiers(selected=name)
            return
        if self.classifier.currentIndex() != idx:
            self.classifier.blockSignals(True)
            try:
                self.classifier.setCurrentIndex(idx)
            finally:
                self.classifier.blockSignals(False)
            self.storage.setValue('dev/classifier', name)

    def _on_classifier_changed(self):
        name = self.classifier.currentData()
        if name:
            self.storage.setValue('dev/classifier', name)
            self.classifier_changed.emit(name)

    def _update_developer_rows(self, enabled: bool):
        self.form.setRowVisible(self.classifier, enabled)
        self.form.setRowVisible(self.responder, enabled)

    def selected_classifier(self) -> str:
        if not self.developer_mode.isChecked():
            return DEFAULT_CLASSIFIER
        return self.classifier.currentData() or DEFAULT_CLASSIFIER

    def refresh_responders(self, selected: str | None = None):
        target = selected or self.responder.currentData() or DEFAULT_RESPONDER
        self.responder.blockSignals(True)
        try:
            self.responder.clear()
            for spec in list_responders():
                self.responder.addItem(spec.label, spec.id)
                self.responder.setItemData(self.responder.count() - 1, spec.description, Qt.ItemDataRole.ToolTipRole)
            idx = self.responder.findData(target)
            self.responder.setCurrentIndex(max(0, idx))
        finally:
            self.responder.blockSignals(False)

    def set_responder(self, name: str):
        idx = self.responder.findData(name)
        if idx < 0:
            self.refresh_responders(selected=name)
            return
        if self.responder.currentIndex() != idx:
            self.responder.blockSignals(True)
            try:
                self.responder.setCurrentIndex(idx)
            finally:
                self.responder.blockSignals(False)
            self.storage.setValue('dev/responder', name)

    def _on_responder_changed(self):
        name = self.responder.currentData()
        if name:
            self.storage.setValue('dev/responder', name)
            self.responder_changed.emit(name)

    def selected_responder(self) -> str:
        if not self.developer_mode.isChecked():
            return DEFAULT_RESPONDER
        return self.responder.currentData() or DEFAULT_RESPONDER

    def llm_config(self):
        return LLMConfig(self.url.text().strip(), self.model.text().strip(), self.key.text().strip(),
                         disable_qwen_thinking=self.thinking.isChecked())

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
        if workspace is not None:
            config = workspace.config()
            return monitor, mic, config.settings(), workspace.load_index(config), self.llm_config()
        # Retain previously saved non-workspace profiles without editing them here.
        legacy = InterviewSettings(self.storage.value("interview/situation", ""),
                                   self.storage.value("interview/policy", ""),
                                   self.storage.value("interview/target_id", ""))
        documents = self.storage.value("interview/documents", [], type=list)
        return monitor, mic, legacy, DocumentIndex.load(map(Path, documents)), self.llm_config()


class InterviewPage(QWidget):
    def __init__(self, *, review=False, title_text=None, compare_intents=False, show_layout_selector=False):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 18)
        layout.setSpacing(12)
        self.heading = label(title_text or ("回答の評価結果" if review else "面接セッション"))
        self.heading.setObjectName("headline")
        layout.addWidget(self.heading)
        self.status = label()
        self.status.setObjectName("status")
        layout.addWidget(self.status)
        buttons = QHBoxLayout()
        self.start = QPushButton("面接を開始")
        self.start.setProperty("primary", True)
        self.end = QPushButton("面接を終了")
        self.test = QPushButton("テスト（IngCrowd）")
        self.ask = QPushButton("今すぐ回答案を生成")
        self.ask.setObjectName("ask")
        buttons.addWidget(self.start)
        buttons.addWidget(self.end)
        buttons.addWidget(self.test)
        buttons.addStretch()
        buttons.addWidget(self.ask)
        layout.addLayout(buttons)
        if review:
            for widget in (self.start, self.end, self.test, self.ask):
                widget.hide()
        self.controls = QHBoxLayout()
        layout.addLayout(self.controls)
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
        history_layout = QVBoxLayout(conversation)
        history_layout.setContentsMargins(16, 14, 16, 14)
        history_title = label("会話")
        history_title.setProperty("section", True)
        history_header = QHBoxLayout()
        history_header.addWidget(history_title)
        history_header.addStretch()
        self.timeline_legend = TimelineLegend()
        history_header.addWidget(self.timeline_legend)
        self.history_mode = None
        if show_layout_selector:
            self.history_mode = QComboBox()
            self.history_mode.setAccessibleName("会話の表示形式")
            for mode, title in LAYOUTS:
                self.history_mode.addItem(title, mode)
            history_header.addWidget(self.history_mode)
        history_layout.addLayout(history_header)
        self.history = TranscriptView(turn_numbers=review)
        if self.history_mode is not None:
            self.history_mode.currentIndexChanged.connect(self._change_history_mode)
        history_layout.addWidget(self.history, 1)
        answer.setObjectName('answerPanel')
        answer_layout = QVBoxLayout(answer)
        answer_layout.setContentsMargins(12, 12, 12, 12)
        answer_layout.setSpacing(8)
        answer_title = label("回答案")
        answer_title.setProperty("section", True)
        answer_header = QHBoxLayout()
        answer_header.addWidget(answer_title)
        answer_header.addStretch()
        self.latest_button = QPushButton("最新に戻る")
        self.latest_button.hide()
        self.latest_button.clicked.connect(self.clear_answer_selection)
        answer_header.addWidget(self.latest_button)
        answer_layout.addLayout(answer_header)
        self.answer_header = answer_header
        self.question_card = QGroupBox()
        self.question_card.setObjectName('questionCard')
        question_layout = QVBoxLayout(self.question_card)
        question_layout.setContentsMargins(12, 8, 12, 8)
        self.question = label()
        self.question.setObjectName('questionText')
        self.question.setProperty("muted", True)
        self.question.hide()
        self.question.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        question_layout.addWidget(self.question)
        self.question_card.hide()
        answer_layout.addWidget(self.question_card)
        self.intent_badges = IntentBadges(comparison=compare_intents, show_legend=not review)
        self.compare_intents = compare_intents
        answer_layout.addWidget(self.intent_badges)
        self.answer_stack = QStackedWidget()
        answer_card = QGroupBox()
        answer_card.setObjectName('answerCard')
        body_layout = QVBoxLayout(answer_card)
        body_layout.setContentsMargins(9, 8, 9, 8)
        self.answer = AnswerViewHost()
        body_layout.addWidget(self.answer)
        self.answer_card = answer_card
        self.parallel_deck = ParallelCompareDeck()
        self.answer_stack.addWidget(answer_card)
        self.answer_stack.addWidget(self.parallel_deck)
        self.answer_stack.setCurrentWidget(answer_card)
        answer_layout.addWidget(self.answer_stack, 1)
        self.source_card = QGroupBox()
        self.source_card.setObjectName('sourceCard')
        source_layout = QVBoxLayout(self.source_card)
        source_layout.setContentsMargins(9, 8, 9, 8)
        self.sources_title = label("出典")
        self.sources_title.setProperty("section", True)
        source_layout.addWidget(self.sources_title)
        self.sources = QListWidget()
        self.sources.setMaximumHeight(85)
        self.sources.currentRowChanged.connect(self._show_source)
        source_layout.addWidget(self.sources)
        self.excerpt = text_view()
        self.excerpt.setObjectName("excerpt")
        self.excerpt.setMinimumHeight(50)
        self.excerpt.setMaximumHeight(82)
        source_layout.addWidget(self.excerpt)
        answer_layout.addWidget(self.source_card)
        self.source_card.hide()
        self.timing = label()
        self.timing.setObjectName("timing")
        self.timing.setProperty("muted", True)
        self.timing.hide()
        answer_layout.addWidget(self.timing)
        self._citations = ()
        self._answers = {}
        self._selected = None
        self._latest = ("", None, None)
        self._latest_key = None
        self.history.question_selected.connect(self.select_answer)
        splitter.setSizes([DESIGN_WINDOW_SIZE[0] * weight // 100 for weight in INTERVIEW_PANE_WEIGHTS])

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
        question, proposal, timing = self._answers.get(self._selected, self._latest)
        self.show_question(question)
        self.show_proposal(proposal)
        if isinstance(timing, str):
            self.timing.setText(timing)
            self.timing.setVisible(bool(timing))
        else:
            self.show_timing(timing)

    def live_question(self, question):
        if not question:
            self._answers.clear()
            self._selected = None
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

    def _change_history_mode(self, _index):
        mode = self.history_mode.currentData()
        self.timeline_legend.setVisible(mode == "timeline")
        self.history.set_mode(mode)

    def show_question(self, text):
        self.question.setText(text)
        self.question.setVisible(bool(text))
        self.question_card.setVisible(bool(text))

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
            for source in citations:
                path = ' › '.join((Path(source.path).name, *source.headings))
                self.sources.addItem(f"{path} · {source.first_line}–{source.last_line} 行")
            if citations:
                row_height = self.sources.sizeHintForRow(0)
                self.sources.setFixedHeight(min(85, row_height * len(citations) + 14))
                self.sources.setCurrentRow(max(0, selection))
            else:
                self.excerpt.clear()

    def _show_source(self, row):
        if 0 <= row < len(self._citations):
            source = self._citations[row]
            self.excerpt.setPlainText(f"{source.path}\n{source.first_line}–{source.last_line} 行\n\n{source.text}")

    def show_timing(self, timing):
        self.timing.setVisible(timing is not None)
        if timing is None:
            self.timing.clear()
            return
        first = "—" if timing.first_sentence_ms is None else f"{timing.first_sentence_ms / 1000:.2f} 秒"
        self.timing.setText(f"区切りから：確定 {timing.flush_ms / 1000:.2f} 秒 ／ 一文 {first} ／ 完了 {timing.completion_ms / 1000:.2f} 秒")





class ReplayPage(InterviewPage):
    busy_changed = Signal()
    classifier_changed = Signal(str)
    responder_changed = Signal(str)

    def __init__(self, llm_config, model_factory):
        super().__init__(review=True, title_text='会話リプレイ', compare_intents=True)
        self.llm_config, self.model_factory = llm_config, model_factory
        self.workspace = self.conversation = self.job = self.parallel_job = None
        self.turns = ()
        self.gold = {}
        self.latest_button.setText('選択解除')
        self.queue = []
        self.batch_size = self.batch_errors = 0
        self._parallel_results = {}
        self._parallel_view_active = False
        self.generate_all = QPushButton('一括生成')
        self.generate_all.clicked.connect(self.start_batch)
        self.run_eval = QPushButton('評価を実行')
        self.run_eval.clicked.connect(self.start_evaluation)
        self.compare_responders_btn = QPushButton('3案並列比較')
        self.compare_responders_btn.setProperty('primary', True)
        self.compare_responders_btn.clicked.connect(self.start_parallel_compare)
        self.single_view_btn = QPushButton('単独表示へ')
        self.single_view_btn.clicked.connect(self._exit_parallel_view)
        self.single_view_btn.hide()
        self.classifier = QComboBox()
        self.classifier.setAccessibleName('種別判定器')
        self.classifier.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.classifier.setMinimumContentsLength(14)
        self.classifier.currentIndexChanged.connect(self._on_classifier_changed)
        self.refresh_classifiers()
        self.responder = QComboBox()
        self.responder.setAccessibleName('回答形式')
        self.responder.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.responder.setMinimumContentsLength(14)
        self.responder.currentIndexChanged.connect(self._on_responder_changed)
        self.refresh_responders()
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(-0.01, 2.0)
        self.temperature.setSingleStep(0.1)
        self.temperature.setSpecialValueText('API 既定')
        self.temperature.setValue(-0.01)
        self.temperature.setAccessibleName('回答案の温度')

        def _nowrap(text):
            w = label(text)
            w.setWordWrap(False)
            return w

        self.gen_controls = QHBoxLayout()
        self.gen_controls.setSpacing(8)
        self.gen_controls.addWidget(_nowrap('判定器'))
        self.gen_controls.addWidget(self.classifier)
        self.gen_controls.addWidget(_nowrap('形式'))
        self.gen_controls.addWidget(self.responder)
        self.gen_controls.addWidget(_nowrap('温度'))
        self.gen_controls.addWidget(self.temperature)
        self.gen_controls.addWidget(self.generate_all)
        self.gen_controls.addWidget(self.compare_responders_btn)
        self.gen_controls.addWidget(self.single_view_btn)
        self.gen_controls.addWidget(self.run_eval)
        self.gen_controls.addStretch()
        self.layout().insertLayout(self.layout().indexOf(self.session_splitter), self.gen_controls)
        self.controls.addStretch()
        self.attempts = QComboBox()
        self.attempts.setAccessibleName('選択中の発言の試行履歴')
        self.attempts.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.attempts.setMinimumContentsLength(12)
        self.attempts.currentIndexChanged.connect(self._choose_attempt)
        self.answer_header.insertWidget(2, self.attempts)
        self.attempt_store = None
        self._history = {}
        self._chosen = {}
        self.eval_store = self._eval_batch = self._evaluation = None
        self.eval_picker = QComboBox()
        self.eval_picker.setAccessibleName('表示する評価')
        self.eval_picker.currentIndexChanged.connect(self._choose_evaluation)
        self.controls.insertWidget(self.controls.count() - 1, self.eval_picker)
        self.eval_summary = label()
        self.eval_summary.setWordWrap(True)
        self.layout().insertWidget(self.layout().indexOf(self.session_splitter), self.eval_summary)
        self.eval_detail = text_view()
        self.eval_detail.setFixedHeight(94)
        self.timing.parentWidget().layout().insertWidget(
            self.timing.parentWidget().layout().indexOf(self.timing), self.eval_detail)
        self.history.set_inline_generate(True)
        self.history.generate_requested.connect(self.generate_row)
        self.clear_conversation()

    def refresh_classifiers(self, selected: str | None = None):
        target = selected or self.classifier.currentData() or DEFAULT_CLASSIFIER
        self.classifier.blockSignals(True)
        try:
            self.classifier.clear()
            for spec in list_classifiers():
                self.classifier.addItem(spec.label, spec.id)
                self.classifier.setItemData(self.classifier.count() - 1, spec.description, Qt.ItemDataRole.ToolTipRole)
            idx = self.classifier.findData(target)
            self.classifier.setCurrentIndex(max(0, idx))
        finally:
            self.classifier.blockSignals(False)

    def set_classifier(self, name: str):
        idx = self.classifier.findData(name)
        if idx < 0:
            self.refresh_classifiers(selected=name)
            return
        if self.classifier.currentIndex() != idx:
            self.classifier.blockSignals(True)
            try:
                self.classifier.setCurrentIndex(idx)
            finally:
                self.classifier.blockSignals(False)

    def _on_classifier_changed(self):
        name = self.classifier.currentData()
        if name:
            self.classifier_changed.emit(name)

    def refresh_responders(self, selected: str | None = None):
        target = selected or self.responder.currentData() or DEFAULT_RESPONDER
        self.responder.blockSignals(True)
        try:
            self.responder.clear()
            for spec in list_responders():
                self.responder.addItem(spec.label, spec.id)
                self.responder.setItemData(self.responder.count() - 1, spec.description, Qt.ItemDataRole.ToolTipRole)
            idx = self.responder.findData(target)
            self.responder.setCurrentIndex(max(0, idx))
        finally:
            self.responder.blockSignals(False)

    def set_responder(self, name: str):
        idx = self.responder.findData(name)
        if idx < 0:
            self.refresh_responders(selected=name)
            return
        if self.responder.currentIndex() != idx:
            self.responder.blockSignals(True)
            try:
                self.responder.setCurrentIndex(idx)
            finally:
                self.responder.blockSignals(False)

    def _on_responder_changed(self):
        name = self.responder.currentData()
        if not name:
            return
        self.responder_changed.emit(name)
        self._apply_responder_preview(name)

    def _apply_responder_preview(self, name: str):
        """Show matching cached attempt/parallel output when switching responder, or prompt to regenerate."""
        if self._selected not in self._answers or self.job is not None or self.parallel_job is not None:
            return
        # Prefer an existing parallel result for this responder if present.
        parallel = self._parallel_results.get(self._selected, {}).get(name)
        if parallel and parallel[0] is not None:
            prop, timing, err = parallel
            self._parallel_view_active = False
            self._answers[self._selected] = (prop.cutoff.question, prop, err or (
                f'並列比較結果：{timing.completion_ms / 1000:.2f} 秒' if timing else ''
            ))
            self._refresh_answer()
            return
        # Otherwise look for the latest saved attempt generated with this responder.
        rows = self._history.get(self._turn_id(self._selected), ())
        matched = next((r for r in reversed(rows) if r.conditions.responder == name), None)
        if matched is not None:
            self._parallel_view_active = False
            self._show_attempt(self._selected, matched)
            self._refresh_answer()
            return
        label_text = self.responder.currentText()
        self.status.setText(f'形式を「{label_text}」に変更しました（「生成」「一括生成」または「3案並列比較」で反映されます）。')

    def _exit_parallel_view(self):
        self._parallel_view_active = False
        self.answer_stack.setCurrentWidget(self.answer_card)
        self.single_view_btn.hide()
        self._refresh_answer()

    def clear_conversation(self):
        self._parallel_results.clear()
        self._parallel_view_active = False
        self.answer_stack.setCurrentWidget(self.answer_card)
        self.single_view_btn.hide()
        self.workspace = self.conversation = self.attempt_store = self.eval_store = None
        self._evaluation = None
        self._set_evaluations([])
        self.turns = ()
        self.gold, self._history, self._chosen, self._answers = {}, {}, {}, {}
        self._selected = None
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
        self.attempt_store = AttemptStore(workspace, conversation)
        self.eval_store = EvaluationStore(self.attempt_store)
        self._history = {}
        self._chosen = {}
        self._answers = {i: (t.text, None, None) for i, t in enumerate(self.turns, 1)
                         if t.speaker == Speaker.INTERVIEWER}
        self.history.set_turns(tuple(Fragment(t.speaker, t.start_ns, t.end_ns, t.text) for t in self.turns))
        self._selected = next(iter(self._answers), None)
        self.status.setText(conversation.info.name)
        try:
            self._history = self.attempt_store.load()
            for key in self._answers:
                rows = self._history.get(self._turn_id(key))
                if rows:
                    self._show_attempt(key, rows[-1])
        except (ValueError, OSError, TypeError):
            self.status.setText('試行履歴を読み込めません。')
        try:
            self._set_evaluations(self.eval_store.load())
        except (ValueError, OSError):
            self._set_evaluations([])
            self.status.setText('評価履歴を読み込めません。')
        self._refresh_answer()

    def _set_evaluations(self, evaluations, selected=None):
        self.eval_picker.blockSignals(True)
        try:
            self.eval_picker.clear()
            self.eval_picker.addItem('手動試行', None)
            for i, evaluation in reversed(list(enumerate(evaluations, 1))):
                self.eval_picker.addItem(f'評価 {i} · {evaluation.created_at.astimezone():%m/%d %H:%M}', evaluation)
                if evaluation.id == selected:
                    self.eval_picker.setCurrentIndex(self.eval_picker.count() - 1)
        finally:
            self.eval_picker.blockSignals(False)
        self._evaluation = self.eval_picker.currentData()

    def _choose_evaluation(self, _index=None):
        self._evaluation = self.eval_picker.currentData()
        for key in self._answers:
            turn_id = self._turn_id(key)
            self._answers[key] = (cutoff_at(self.turns, key).question, None, None)
            self._chosen.pop(key, None)
            rows = self._history.get(turn_id, ())
            if self._evaluation is None:
                row = rows[-1] if rows else None
            else:
                score = self._evaluation.turns.get(turn_id)
                row = next((a for a in rows if score and a.id == score.attempt_id), None)
            if row is not None:
                self._show_attempt(key, row)
        self._refresh_answer()

    @staticmethod
    def _pct(value):
        return '—' if value is None else f'{value:.1%}'

    def _show_evaluation(self):
        evaluation = self._evaluation
        self.eval_summary.setVisible(evaluation is not None)
        score = None
        if evaluation is not None:
            s = evaluation.summary()
            self.eval_summary.setText(
                f"種別一致 {self._pct(s['intent_accuracy'])}（{s['intent_count']}件）   "
                f"Recall@3 {self._pct(s['recall_at_3'])}   Precision@3 {self._pct(s['precision_at_3'])}"
                f"（{s['retrieval_count']}件）   不要な検索 {s['unexpected_retrieval']}/{s['no_retrieval_count']}   "
                f"失敗 {s['failed']}/{s['total']}")
            if self._selected in self._answers:
                score = evaluation.turns.get(self._turn_id(self._selected))
        self.eval_detail.setVisible(score is not None)
        if score is not None:
            def records(ids):
                if ids is None:
                    return '未計測／未付与'
                return '、'.join(f'{evaluation.record_titles[record_id]} [{record_id}]'
                                if record_id in evaluation.record_titles else record_id for record_id in ids) or 'なし'
            self.eval_detail.setPlainText(
                f'正解レコード：{records(score.gold.relevant_record_ids)}\n'
                f'検索上位3件：{records(score.ranked)}\n引用：{records(score.cited)}\n'
                f'Recall@3 {self._pct(score.recall)} ／ Precision@3 {self._pct(score.precision)}'
                + (f'\n{score.error}' if score.error else ''))
        return score

    def _turn_id(self, key):
        return self.conversation.turns[key - 1].id

    @staticmethod
    def _result_label(row):
        if row.status == 'failed':
            return row.error or '生成失敗'
        message = '応答不要' if row.status == 'no_action' else '生成完了'
        return f'{message}：{row.completion_ms / 1000:.2f} 秒' if row.completion_ms is not None else message

    def _show_attempt(self, key, row):
        self._chosen[key] = row.id
        cutoff = cutoff_at(self.turns, key)
        self._answers[key] = (cutoff.question, Proposal(cutoff, row.answer, row.sources(),
                              tuple(i.value for i in row.predicted_intents),
                              format_id=row.conditions.responder), self._result_label(row))

    def _choose_attempt(self, _index=None):
        if self._selected not in self._answers or self.job is not None:
            return
        attempt_id = self.attempts.currentData()
        for row in self._history.get(self._turn_id(self._selected), ()):
            if row.id == attempt_id:
                self._show_attempt(self._selected, row)
                self._refresh_answer()
                break

    def _refresh_attempts(self, available):
        self.attempts.blockSignals(True)
        try:
            self.attempts.clear()
            if self._selected in self._answers:
                rows = self._history.get(self._turn_id(self._selected), ())
                for number, row in reversed(list(enumerate(rows, 1))):
                    conditions = row.conditions
                    temp = 'API 既定' if conditions.temperature is None else f'T={conditions.temperature:g}'
                    title = f'試行 {number} · {temp}'
                    self.attempts.addItem(title, row.id)
                    self.attempts.setItemData(self.attempts.count() - 1,
                                              f'{conditions.model} · 判定器: {conditions.classifier} · 形式: {conditions.responder}\n'
                                              f'生成ロジック版: {conditions.logic_sha256[:12]}'
                                              f'\n資料版: {conditions.records_sha256[:12]}',
                                              Qt.ItemDataRole.ToolTipRole)
                self.attempts.setCurrentIndex(self.attempts.findData(self._chosen.get(self._selected)))
            self.attempts.setVisible(self.attempts.count() > 0)
            self.attempts.setEnabled(available and self.attempts.count() > 1)
        finally:
            self.attempts.blockSignals(False)

    def _refresh_answer(self):
        super()._refresh_answer()
        available = self.job is None and self.parallel_job is None and not self.queue
        self.generate_all.setEnabled(available and bool(self._answers))
        self.compare_responders_btn.setEnabled(available and self._selected in self._answers)
        self.classifier.setEnabled(available and bool(self._answers))
        self.responder.setEnabled(available and bool(self._answers))
        self.temperature.setEnabled(available and bool(self._answers))
        self.run_eval.setEnabled(available and bool(self.gold))
        self.eval_picker.setVisible(self.eval_picker.count() > 1)
        self.eval_picker.setEnabled(available)
        self._refresh_attempts(available and self._evaluation is None)
        self.attempts.setVisible(self.attempts.count() > 0 and self._evaluation is None)
        self.history.set_inline_generate(True, available)
        if self._parallel_view_active and self._selected in self._parallel_results:
            self.answer_stack.setCurrentWidget(self.parallel_deck)
            self.single_view_btn.show()
            self.source_card.hide()
            saved_parallel = self._parallel_results[self._selected]
            for rid, (prop, timing, err) in saved_parallel.items():
                if prop is not None:
                    self.parallel_deck.update_proposal(rid, prop)
                if timing is not None or err:
                    self.parallel_deck.set_outcome(rid, timing, err)
        elif not self._parallel_view_active:
            self.answer_stack.setCurrentWidget(self.answer_card)
            self.single_view_btn.hide()
        score = self._show_evaluation()
        proposal = self._answers.get(self._selected, ('', None, None))[1]
        predicted = score.predicted_intents if score else proposal.intents if proposal else ()
        gold = (tuple(i.value for i in score.gold.intents) if score else
                self.gold.get(self._selected) if self._evaluation is None else None)
        self.intent_badges.show_intents(predicted, gold)

    def generate_row(self, key):
        if self.job is None and self.parallel_job is None and key in self._answers:
            self._parallel_view_active = False
            self.select_answer(key)
            self._begin([key], batch=False)

    def start_batch(self):
        if self.job is None and self.parallel_job is None and self._answers:
            self._parallel_view_active = False
            self._begin(list(self._answers), batch=True)

    def start_evaluation(self):
        if self.job is None and self.parallel_job is None and self.gold:
            self._parallel_view_active = False
            self._begin([], batch=True, evaluate=True)

    def start_parallel_compare(self):
        if self.job is not None or self.parallel_job is not None or self._selected not in self._answers:
            return
        try:
            config = self.workspace.config()
            settings = config.settings()
            records = self.workspace.records()
            search = self.workspace.validate(records, config=config)
            llm_config = self.llm_config()
            if self.temperature.value() >= 0:
                llm_config = replace(llm_config, temperature=self.temperature.value())
            classifier_name = self.classifier.currentData() or DEFAULT_CLASSIFIER
            responder_ids = tuple(spec.id for spec in list_responders())
            planner = None if self.model_factory is routed_model else self.model_factory(llm_config)
        except (ValueError, OSError) as exc:
            self.status.setText(str(exc))
            return
        key = self._selected
        cutoff = cutoff_at(self.turns, key)
        self._parallel_key = key
        self._parallel_done = 0
        self._parallel_total = len(responder_ids)
        self._parallel_results[key] = {rid: (None, None, '') for rid in responder_ids}
        self._parallel_view_active = True
        self.parallel_deck.configure(responder_ids)
        self.parallel_deck.reset('分類・検索中…')
        self.answer_stack.setCurrentWidget(self.parallel_deck)
        self.single_view_btn.show()
        self.source_card.hide()
        self.parallel_job = ParallelAnswerGeneration(
            cutoff, settings, search, llm_config, responder_ids, monotonic_ns(), self,
            classifier_name=classifier_name, planner=planner,
        )
        self.parallel_job.update.connect(self._parallel_update)
        self.parallel_job.outcome.connect(self._parallel_outcome)
        self.parallel_job.failed.connect(self._parallel_failed)
        self.parallel_job.finished.connect(self._parallel_finished)
        self.status.setText(f'3案並列比較を実行中（0 / {self._parallel_total} 完了）…')
        self._refresh_answer()
        self.busy_changed.emit()
        self.parallel_job.start()

    def _parallel_update(self, responder_id, proposal):
        key = self._parallel_key
        if key in self._parallel_results:
            _, timing, err = self._parallel_results[key].get(responder_id, (None, None, ''))
            self._parallel_results[key][responder_id] = (proposal, timing, err)
        if self._selected == key and self._parallel_view_active:
            self.parallel_deck.update_proposal(responder_id, proposal)
            if proposal.intents:
                self.intent_badges.show_intents(proposal.intents, self.gold.get(key))

    def _parallel_outcome(self, responder_id, timing, error):
        key = self._parallel_key
        self._parallel_done += 1
        if key in self._parallel_results:
            prop, _, _ = self._parallel_results[key].get(responder_id, (None, None, ''))
            self._parallel_results[key][responder_id] = (prop, timing, error)
        if self._selected == key and self._parallel_view_active:
            self.parallel_deck.set_outcome(responder_id, timing, error)
        self.status.setText(f'3案並列比較を実行中（{self._parallel_done} / {self._parallel_total} 完了）…')

    def _parallel_failed(self, message):
        self.status.setText(message)

    def _parallel_finished(self):
        job, self.parallel_job = self.parallel_job, None
        if job is not None:
            job.deleteLater()
        if self._parallel_done >= self._parallel_total:
            self.status.setText(f'3案並列比較完了（{self._parallel_total}案）')
        self._refresh_answer()
        self.busy_changed.emit()

    def _begin(self, keys, *, batch, evaluate=False):
        try:
            config = self.workspace.config()
            self._settings = config.settings()
            records = self.workspace.records()
            self._search = self.workspace.validate(records, config=config)
            llm_config = self.llm_config()
            if self.temperature.value() >= 0:
                llm_config = replace(llm_config, temperature=self.temperature.value())
            classifier_name = self.classifier.currentData() or DEFAULT_CLASSIFIER
            responder_name = self.responder.currentData() or DEFAULT_RESPONDER
            self._conditions = Conditions.capture(config, llm_config, records,
                                                  classifier=classifier_name, responder=responder_name)
            self._model = (routed_model(llm_config, classifier_name=classifier_name, responder_name=responder_name)
                           if self.model_factory is routed_model else self.model_factory(llm_config))
            eval_batch = EvaluationBatch(self.workspace, self.conversation, records, self._conditions) if evaluate else None
            if eval_batch:
                keys = [key for key in self._answers if self._turn_id(key) in eval_batch.points]
        except (ValueError, OSError) as exc:
            self.status.setText(str(exc))
            return
        self.eval_picker.setCurrentIndex(0)
        self._eval_batch = eval_batch
        self._batch_id = eval_batch.id if eval_batch else uuid4().hex if batch else None
        self.batch_size = len(keys) if batch else 0
        self.batch_errors = 0
        self.queue = keys
        self._next_job()
        self.busy_changed.emit()

    def _next_job(self):
        key = self.queue.pop(0)
        cutoff = cutoff_at(self.turns, key)
        self._job_key = key
        self._answers[key] = (cutoff.question, None, None)
        self.job = AnswerGeneration(Interview(), cutoff, self._settings, self._search, self._model, monotonic_ns(), self)
        self.job.update.connect(self._update)
        self.job.outcome.connect(self._outcome)
        self.job.finished.connect(self._finished)
        batch_label = '評価中' if self._eval_batch else '一括生成中'
        self.status.setText(f'{batch_label}：{self.batch_size - len(self.queue)} / {self.batch_size}'
                            if self.batch_size else '回答案を生成中…')
        self._refresh_answer()
        self.job.start()

    def _update(self, proposal):
        self._answers[self._job_key] = (proposal.cutoff.question, proposal, None)
        if self._selected == self._job_key:
            self._refresh_answer()
        else:
            self._refresh_marks()

    def _outcome(self, timing, error):
        question, proposal, _ = self._answers[self._job_key]
        try:
            row = Attempt.from_proposal(self._conditions, self._batch_id, proposal, timing, error)
            self._history = self.attempt_store.append(self._turn_id(self._job_key), row)
            self._show_attempt(self._job_key, row)
        except (ValueError, OSError, TypeError):
            message = '試行履歴に保存できませんでした。'
            error = f'{error} ／ {message}' if error else message
            self._answers[self._job_key] = (question, proposal, error)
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
        eval_batch, self._eval_batch = self._eval_batch, None
        if eval_batch:
            result = eval_batch.score(self._history)
            try:
                self._set_evaluations(self.eval_store.append(result), selected=result.id)
                self._choose_evaluation()
                self.status.setText(f'評価完了：{self.batch_size}件（失敗 {self.batch_errors}件）')
            except (ValueError, OSError):
                self.status.setText('評価履歴に保存できませんでした。')
        elif self.batch_size:
            self.status.setText(f'一括生成完了：{self.batch_size}件（失敗 {self.batch_errors}件）')
        self._refresh_answer()
        self.busy_changed.emit()


class MainWindow(QMainWindow):
    def __init__(self, session, *, storage=None, sources=list_sources,
                 playback_streams=list_playback_streams, model_factory=routed_model, workspace_path=None):
        super().__init__()
        self.session = session
        self.model_factory = model_factory
        self.setWindowTitle("面接チートシート")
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
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.interview = InterviewPage()
        storage = storage if storage is not None else QSettings("Cheetsheet", "Interview")
        self.settings = SettingsPage(storage, sources, playback_streams)
        hover = self.settings.timeline_hover
        self.interview.history.set_hover_enabled(hover.isChecked())
        hover.toggled.connect(self.interview.history.set_hover_enabled)
        if (mode := self.interview.history_mode) is not None:
            mode.setCurrentIndex(max(0, mode.findData(storage.value("ui/transcript_layout", "timeline"))))
            mode.currentIndexChanged.connect(lambda _: storage.setValue("ui/transcript_layout", mode.currentData()))
        self.tabs.addTab(self.interview, "面接")
        self.workspace_page = WorkspacePage(self.settings, workspace_path)
        self.tabs.addTab(self.workspace_page, 'ワークスペース')
        self.workspace_labels, self.workspace_buttons = [], []
        self.interview.controls.addLayout(self._workspace_bar())
        self._build_review()
        self.tabs.addTab(self.settings, '設定')
        self.workspace_page.changed.connect(self._sync_workspace)
        self.tabs.currentChanged.connect(self._workspace_tab_changed)
        self._sync_workspace()
        self.settings.developer_mode.toggled.connect(self._developer_mode)
        self._developer_mode(self.settings.developer_mode.isChecked())
        view = self.interview
        view.start.clicked.connect(self._start)
        view.end.clicked.connect(session.end)
        view.test.clicked.connect(self._start_test)
        view.ask.clicked.connect(session.ask)
        session.status_changed.connect(self._show_status)
        session.capabilities_changed.connect(self._buttons)
        session.transcript_changed.connect(self._transcript)
        session.question_changed.connect(view.live_question)
        session.proposal_changed.connect(view.live_proposal)
        session.timing_changed.connect(view.live_timing)
        self._show_status(session.status)
        self._buttons()

    def _workspace_bar(self):
        bar = QHBoxLayout()
        summary = label()
        summary.setWordWrap(True)
        summary.setTextFormat(Qt.TextFormat.PlainText)
        button = QPushButton('ワークスペース管理')
        button.clicked.connect(self._open_workspace)
        bar.addWidget(summary, 1)
        bar.addWidget(button)
        self.workspace_labels.append(summary)
        self.workspace_buttons.append(button)
        return bar

    def _open_workspace(self):
        self.tabs.setCurrentWidget(self.workspace_page)

    def _workspace_tab_changed(self, index):
        if self.tabs.widget(index) in (self.interview, self.review):
            self._sync_workspace()

    def _build_review(self):
        self.review = QWidget()
        layout = QVBoxLayout(self.review)
        bar = QHBoxLayout()
        bar.addLayout(self._workspace_bar(), 1)
        layout.addLayout(bar)
        self.replay = ReplayPage(self.settings.llm_config, self.model_factory)
        self.replay.heading.hide()
        self.replay_sessions = QComboBox()
        self.replay_sessions.setAccessibleName('保存済みの会話')
        self.replay_open = QPushButton('会話を開く')
        self.replay_open.clicked.connect(self._open_replay)
        self.replay.controls.insertWidget(0, self.replay_sessions, 1)
        self.replay.controls.insertWidget(1, self.replay_open)
        layout.addWidget(self.replay, 1)
        self.replay.busy_changed.connect(self._buttons)
        self.tabs.addTab(self.review, '会話リプレイ')
        self.eval_page = EvalBenchmarkPage(self.settings.llm_config,
                                           repo_root=Path(__file__).resolve().parents[2],
                                           model_factory=self.model_factory)
        self.tabs.addTab(self.eval_page, '評価ベンチマーク')
        self.settings.classifier_changed.connect(self._sync_classifier)
        self.replay.classifier_changed.connect(self._sync_classifier)
        self.eval_page.classifier_changed.connect(self._sync_classifier)
        self._sync_classifier(self.settings.classifier.currentData() or DEFAULT_CLASSIFIER)
        self.settings.responder_changed.connect(self._sync_responder)
        self.replay.responder_changed.connect(self._sync_responder)
        self.eval_page.responder_changed.connect(self._sync_responder)
        self._sync_responder(self.settings.responder.currentData() or DEFAULT_RESPONDER)

    def _sync_classifier(self, name: str):
        self.settings.set_classifier(name)
        self.replay.set_classifier(name)
        self.eval_page.set_classifier(name)

    def _sync_responder(self, name: str):
        self.settings.set_responder(name)
        self.replay.set_responder(name)
        self.eval_page.set_responder(name)

    def _sync_workspace(self, *_):
        workspace = self.workspace_page.workspace
        current = self.replay.workspace
        if current is not None and (workspace is None or current.root != workspace.root):
            self.replay.clear_conversation()
        summary = 'ワークスペース未選択'
        path = ''
        if workspace is not None:
            path = str(workspace.root)
            try:
                config = workspace.config()
                try:
                    if self.workspace_page.job is not None:
                        state = '資料を準備中'
                    else:
                        workspace.load_index(config)
                        state = '資料準備済み'
                except (ValueError, OSError) as exc:
                    state = str(exc)
                summary = f'{config.name} · {state}'
            except (ValueError, OSError):
                summary = 'ワークスペースの設定を読み込めません。'
        for widget in self.workspace_labels:
            widget.setText(summary)
            widget.setToolTip(path)
        choices = self.replay_sessions
        selected = choices.currentData() if current and workspace and current.root == workspace.root else None
        choices.clear()
        store = self.workspace_page.conversations.store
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
        self._buttons()

    def _developer_mode(self, enabled):
        if not enabled and self.tabs.currentWidget() in (self.review, self.eval_page):
            self.tabs.setCurrentWidget(self.settings)
        self.tabs.setTabVisible(self.tabs.indexOf(self.review), enabled)
        self.tabs.setTabVisible(self.tabs.indexOf(self.eval_page), enabled)

    def _open_replay(self):
        if not self.settings.developer_mode.isChecked():
            return
        session_id = self.replay_sessions.currentData()
        store = self.workspace_page.conversations.store
        if not session_id or store is None:
            return
        try:
            self.replay.load_conversation(self.workspace_page.workspace, store.load(session_id))
        except (ValueError, OSError) as exc:
            self.replay.status.setText(str(exc))

    def _show_status(self, text):
        tone(self.interview.status, "severity", self.session.status_severity)
        self.interview.status.setText(text)

    def _buttons(self):
        self.interview.start.setEnabled(self.session.can_start)
        self.interview.end.setEnabled(self.session.capture.running)
        self.interview.end.setText("停止" if self.session.test_running else "面接を終了")
        self.interview.test.setEnabled(self.session.can_start)
        self.interview.ask.setEnabled(self.session.can_ask)
        self.settings.setEnabled(not self.session.capture.running)
        workspace_available = (not self.session.capture.running and self.replay.job is None
                               and self.replay.parallel_job is None)
        self.workspace_page.setEnabled(workspace_available)
        for button in self.workspace_buttons:
            button.setEnabled(workspace_available)
        self.replay_sessions.setEnabled(self.replay.job is None and self.replay.parallel_job is None
                                        and self.replay_sessions.count() > 0)
        self.replay_open.setEnabled(self.replay_sessions.isEnabled())

    def _start_test(self):
        paths = tuple(_INGCROWD / f"japanese-themed-dialogue01_individual_audio{i}.wav" for i in (1, 2))
        self.session.start_test(paths)

    def _start(self):
        try:
            if self.workspace_page.job is not None:
                raise ValueError('資料の準備が終わってから面接を開始してください。')
            monitor, mic, settings, search, config = self.settings.session_inputs(self.workspace_page.workspace)
            model = (routed_model(config,
                                  classifier_name=self.settings.selected_classifier(),
                                  responder_name=self.settings.selected_responder())
                     if self.model_factory is routed_model else self.model_factory(config))
            self.session.start(monitor, mic, settings, search, model,
                               auto_answer=self.settings.auto.isChecked())
        except (ValueError, OSError) as exc:
            self.tabs.setCurrentWidget(self.settings)
            self.settings.show_notice(str(exc), "error")

    def _transcript(self):
        view = self.interview
        turns = [Fragment(turn.speaker, turn.start_ns, turn.end_ns, turn.text)
                 for turn in self.session.interview.history]
        turns.extend(Fragment(speaker, start, start, text, False)
                     for speaker, text in self.session.interims.items() if text
                     for start in (self.session.interim_starts[speaker],))
        view.history.set_turns(tuple(sorted(turns, key=lambda turn: turn.start_ns)))

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, "_boot_scheduled", False):
            self._boot_scheduled = True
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
        if self.replay.parallel_job is not None:
            self.replay.parallel_job.cancel()
            self.replay.parallel_job.wait()
        self.eval_page.stop_worker()
        self.session.close()
        super().closeEvent(event)
