"""The two-screen PySide6 desktop interface."""

import json
import os
from subprocess import SubprocessError
from pathlib import Path
from statistics import median
from time import monotonic_ns

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QColor, QCloseEvent, QPalette
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QMainWindow, QPlainTextEdit, QPushButton,
    QScrollArea, QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from .audio import PlaybackStream, list_playback_streams, list_sources
from .core import Cutoff, Interview, InterviewSettings, Proposal, Source, Speaker
from .intent import IntentPlanner
from .intent_badges import IntentBadges
from .replay import cutoff_at, gold_labels, replay_turns
from .replay_runs import ReplayRunStore, RunResult
from .session import AnswerGeneration
from .llm import LLMConfig, OpenAIAnswerModel, classify_intent
from .search import DocumentIndex
from .transcript_layout import Fragment
from .transcript_view import LAYOUTS, TimelineLegend, TranscriptView
from .workspace_view import WorkspacePage


def routed_model(config):
    return IntentPlanner(lambda question, history: classify_intent(config, question, history),
                         lambda prompt: OpenAIAnswerModel(config, prompt=prompt))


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
QLineEdit, QComboBox, QListWidget {
    background: #191e24; border: 1px solid #424d5b; border-radius: 6px; padding: 5px 8px;
    selection-background-color: #403d91; selection-color: white;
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
        self.situation = QLineEdit(storage.value("interview/situation", ""))
        self.policy = QLineEdit(storage.value("interview/policy", ""))
        self.target = QLineEdit(storage.value("interview/target_id", ""))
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
        form.addRow("面接の設定", self.situation)
        form.addRow("回答方針", self.policy)
        form.addRow("応募先 ID", self.target)
        self.docs = QListWidget()
        self.docs.addItems(storage.value("interview/documents", [], type=list))
        self.docs.setMinimumHeight(90)
        layout.addWidget(label("参照資料（UTF-8 の .md / .txt）"))
        layout.addWidget(self.docs, 1)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        for title, callback in [("ファイルを追加…", self.add_files), ("フォルダーを追加…", self.add_directory),
                                ("選択項目を削除", self.remove_document)]:
            button = QPushButton(title)
            button.clicked.connect(callback)
            actions.addWidget(button)
        actions.addStretch()
        save = QPushButton("設定を保存")
        save.setProperty("primary", True)
        save.clicked.connect(self.save)
        actions.addWidget(save)
        disclosure = label("回答生成時に、実際の会話と関連資料の抜粋を指定した API に送信します。音声はローカル処理です。")
        disclosure.setProperty("muted", True)
        layout.addWidget(disclosure)
        self.notice = label()
        layout.addWidget(self.notice)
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

    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "参照資料を選択", filter="テキスト資料 (*.md *.txt)")
        self._add(paths)

    def add_directory(self):
        path = QFileDialog.getExistingDirectory(self, "参照資料フォルダーを選択")
        if path:
            self._add([path])

    def remove_document(self):
        for item in self.docs.selectedItems():
            self.docs.takeItem(self.docs.row(item))

    def _documents(self):
        return [self.docs.item(index).text() for index in range(self.docs.count())]

    def _add(self, paths):
        for path in paths:
            if path not in self._documents():
                self.docs.addItem(path)

    def save(self):
        monitor = self.monitor.currentData()
        if isinstance(monitor, PlaybackStream):
            self.storage.remove("audio/monitor")  # playback IDs are session-local
        elif monitor:
            self.storage.setValue("audio/monitor", monitor)
        for key, value in {
            "audio/mic": self.mic.currentData(),
            "llm/url": self.url.text().strip(), "llm/model": self.model.text().strip(),
            "llm/disable_thinking": self.thinking.isChecked(), "interview/documents": self._documents(),
            "interview/target_id": self.target.text().strip(),
            "interview/situation": self.situation.text(), "interview/policy": self.policy.text(),
            "interview/auto_answer": self.auto.isChecked(),
        }.items():
            self.storage.setValue(key, value)
        self.storage.sync()
        if self.storage.status() == QSettings.Status.NoError:
            self.show_notice("設定を保存しました。")
        else:
            self.show_notice("設定をディスクに保存できませんでした。", "error")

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
        return (monitor, mic, InterviewSettings(self.situation.text(), self.policy.text(), self.target.text().strip()),
                DocumentIndex.load(map(Path, self._documents())), self.llm_config())


class InterviewPage(QWidget):
    def __init__(self, *, review=False, title_text=None, compare_intents=False, show_layout_selector=False):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 18)
        layout.setSpacing(12)
        title = label(title_text or ("回答の評価結果" if review else "面接セッション"))
        title.setObjectName("headline")
        layout.addWidget(title)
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
        self.intent_badges = IntentBadges(comparison=compare_intents)
        self.compare_intents = compare_intents
        answer_layout.addWidget(self.intent_badges)
        answer_card = QGroupBox()
        answer_card.setObjectName('answerCard')
        body_layout = QVBoxLayout(answer_card)
        body_layout.setContentsMargins(9, 8, 9, 8)
        self.answer = text_view()
        self.answer.setObjectName("answer")
        body_layout.addWidget(self.answer)
        answer_layout.addWidget(answer_card, 1)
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
        self.answer.setPlainText(proposal.text.lstrip() if proposal else "")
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


class EvaluationPage(InterviewPage):
    def __init__(self):
        super().__init__(review=True)
        self.latest_button.setText("選択解除")
        self.timing.setWordWrap(True)
        self.timing.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.open_report = QPushButton("結果を開く")
        self.open_report.clicked.connect(self._choose_report)
        self.variant = QComboBox()
        for name, title in (("baseline", "現行：回答案"), ("guidance", "比較：回答方針")):
            self.variant.addItem(title, name)
        self.variant.currentIndexChanged.connect(self._load_variant)
        self.controls.addWidget(self.open_report)
        self.controls.addWidget(self.variant)
        self.controls.addStretch()
        self._report = None
        self._latest = ("", None, None)
        self.status.setText("評価結果の JSON を開いてください。")
        path = Path(__file__).resolve().parents[2] / "artifacts" / "interview-transcripts" / "answer-eval.json"
        if path.is_file():
            self.load_report(path)

    def _choose_report(self):
        path, _ = QFileDialog.getOpenFileName(self, "評価結果を開く", "", "JSON (*.json)")
        if path:
            self.load_report(Path(path))

    def load_report(self, path):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            if report["version"] != 1:
                raise ValueError("unknown version")
            # Parse both variants before replacing the displayed report.
            turns = tuple(Fragment(**t) for t in report["turns"])
            if any(t.speaker not in (Speaker.INTERVIEWER, Speaker.USER) for t in turns):
                raise ValueError("unknown speaker")
            marked = {t.end_ns for t in turns if t.speaker == Speaker.INTERVIEWER}
            if not all(case["end_ns"] in marked for case in report["cases"]):
                raise ValueError("case does not refer to an interviewer turn")
            variants = {self.variant.itemData(i): self._report_entries(report, self.variant.itemData(i))
                        for i in range(self.variant.count())}
        except (OSError, TypeError, ValueError, KeyError, AttributeError):
            self.status.setText("評価結果を開けませんでした。")
            return
        self._report = (report["title"], variants)
        self._selected = None
        self.history.set_turns(turns)
        self._load_variant()

    @staticmethod
    def _report_entries(report, variant):
        answers = {}
        passed = ungrounded = scored = found = expected = 0
        usable_times = []
        for case in report["cases"]:
            key, question = case["end_ns"], case["question"]
            result = case["outputs"][variant]
            grade = result.get("grade")
            elapsed = f"完了 {result['completion_ms'] / 1000:.2f} 秒"
            expected += len(result["expected_sources"])
            found += len(result["expected_sources"]) - len(result["missing_sources"])
            if grade:
                flags = (("relevant", "質問への適合"), ("coverage", "要点"),
                         ("grounded", "根拠"), ("glanceable", "読みやすさ"))
                scored += 1
                passed += all(grade[k] for k, _ in flags)
                ungrounded += not grade["grounded"]
                first = result["first_unit_ms"]
                usable_first = grade["first_usable"] and first is not None
                if usable_first:
                    usable_times.append(first)
                first_label = f"{first / 1000:.2f} 秒" if usable_first else "—"
                elapsed = f"最初の有用な要点 {first_label} ／ {elapsed}"
                elapsed += "\n" + " ／ ".join(f"{label} {'○' if grade[k] else '×'}" for k, label in flags)
                elapsed += f"\n{grade['reason']}"
            if result["error"]:
                elapsed += f"\n{result['error']}"
            if result["missing_sources"]:
                elapsed += "\n検索漏れ: " + ", ".join(result["missing_sources"])
            proposal = Proposal(Cutoff(key, (), question), result["text"],
                                tuple(Source(**s) for s in result["citations"]))
            answers[key] = (question, proposal, elapsed)
        search = f" ／ 根拠の取得 {found}/{expected}" if expected else ""
        speed = f"（中央値 {median(usable_times) / 1000:.2f} 秒）" if usable_times else ""
        return answers, (f"全項目合格 {passed}/{scored} ／ 根拠の問題 {ungrounded}/{scored} ／ 未採点 {len(answers)-scored}{search}"
                         f"\n最初の要点が有用 {len(usable_times)}/{scored}{speed}")

    def _load_variant(self, _index=None):
        if self._report is None:
            return
        title, variants = self._report
        self._answers, summary = variants[self.variant.currentData()]
        self.status.setText(f"{title}\n{summary}")
        if self._selected is None:
            self._selected = next(iter(self._answers), None)
        self._refresh_answer()


class ReplayPage(InterviewPage):
    def __init__(self, llm_config, model_factory):
        super().__init__(review=True, title_text='会話リプレイ', compare_intents=True)
        self.llm_config, self.model_factory = llm_config, model_factory
        self.workspace = self.conversation = self.job = None
        self.turns = ()
        self.gold = {}
        self.latest_button.setText('選択解除')
        self.queue = []
        self.batch_size = self.batch_errors = 0
        self.generate_all = QPushButton('一括生成')
        self.generate_all.clicked.connect(self.start_batch)
        self.controls.addWidget(self.generate_all)
        self.controls.addStretch()
        self.generate_all.setEnabled(False)
        self.replays = QComboBox()
        self.replays.setAccessibleName('リプレイ')
        self.replays.setMinimumContentsLength(22)
        self.replays.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.replays.currentIndexChanged.connect(self._restore_replay)
        self.controls.insertWidget(0, self.replays, 1)
        self.save_replay = QPushButton('リプレイを保存')
        self.save_replay.clicked.connect(self._save_snapshot)
        self.controls.insertWidget(1, self.save_replay)
        self.attempts = QComboBox()
        self.attempts.setAccessibleName('選択中の発言の試行履歴')
        self.attempts.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.attempts.setMinimumContentsLength(12)
        self.attempts.currentIndexChanged.connect(self._choose_attempt)
        self.answer_header.insertWidget(2, self.attempts)
        self.run_store = self.run_id = self.replay_id = None
        self._selection = {}
        self._catalog = {}
        self._list_replays()
        self._refresh_answer()
        self.history.set_inline_generate(True)
        self.history.generate_requested.connect(self.generate_row)
        self.status.setText('ワークスペースで保存済みの会話を選んでください。')

    def load_conversation(self, workspace, conversation):
        if self.job is not None:
            raise ValueError('生成が終わってから別の会話を開いてください。')
        gold = gold_labels(workspace, conversation)
        self.workspace, self.conversation = workspace, conversation
        self.turns = replay_turns(conversation)
        self.gold = {i: gold[t.id] for i, t in enumerate(conversation.turns, 1) if t.id in gold}
        self.run_store = ReplayRunStore(workspace, conversation)
        self.run_id = None
        self._clear_results()
        self.history.set_turns(tuple(Fragment(t.speaker, t.start_ns, t.end_ns, t.text) for t in self.turns))
        self._selected = next(iter(self._answers), None)
        self._index_attempts()
        self._list_replays()
        self._restore_replay()

    def _clear_results(self):
        self._answers = {i: (t.text, None, None) for i, t in enumerate(self.turns, 1)
                         if t.speaker == Speaker.INTERVIEWER}

    def _index_attempts(self):
        self._catalog = {}
        for run_id in self.run_store.list_ids():
            try:
                self._catalog[run_id] = self.run_store.load(run_id)
            except (ValueError, OSError, TypeError):
                continue

    def _list_replays(self, replay_id=None):
        self.replays.blockSignals(True)
        try:
            self.replays.clear()
            self.replays.addItem('作業中', None)
            for saved_id in self.run_store.list_replays() if self.run_store else ():
                try:
                    saved = self.run_store.selection(saved_id)
                except (ValueError, OSError):
                    continue
                title = f'{saved.saved_at.astimezone():%Y-%m-%d %H:%M:%S} · {len(saved.attempts)}件'
                self.replays.addItem(title, saved_id)
                self.replays.setItemData(self.replays.count() - 1, saved_id, Qt.ItemDataRole.ToolTipRole)
            self.replays.setCurrentIndex(max(0, self.replays.findData(replay_id)))
        finally:
            self.replays.blockSignals(False)

    @staticmethod
    def _result_label(row):
        if row.status == 'failed':
            return row.error or '生成失敗'
        message = '応答不要' if row.status == 'no_action' else '生成完了'
        return f'{message}：{row.completion_ms / 1000:.2f} 秒' if row.completion_ms is not None else message

    def _show_attempt(self, key, row):
        cutoff = cutoff_at(self.turns, key)
        self._answers[key] = (cutoff.question, Proposal(cutoff, row.answer, row.sources(),
                              tuple(i.value for i in row.predicted_intents)), self._result_label(row))

    def _restore_replay(self, _index=None):
        if self.conversation is None or self.job is not None:
            return
        self.replay_id = self.replays.currentData()
        self._selection = {}
        self._clear_results()
        self.status.setText(self.conversation.info.name)
        try:
            saved = self.run_store.selection(self.replay_id)
            # Existing generation history remains available even before a working view has been saved.
            selection = saved.attempts if saved is not None else {
                turn_id: run_id for run_id in sorted(self._catalog)
                for turn_id in self._catalog[run_id][1]
            }
            results = self.run_store.resolve(selection)
            for key in self._answers:
                row = results.get(self.conversation.turns[key - 1].id)
                if row is not None:
                    self._show_attempt(key, row)
            self._selection = dict(selection)
        except (ValueError, OSError, TypeError):
            self._clear_results()
            self.status.setText('リプレイの表示状態を読み込めません。')
        self._refresh_answer()

    def _save_snapshot(self):
        try:
            replay_id = self.run_store.save_selection(self._selection, snapshot=True)
            self._list_replays(replay_id)
            self._restore_replay()
            self.status.setText('リプレイを保存しました。')
        except (ValueError, OSError, TypeError):
            self.status.setText('リプレイを保存できませんでした。')

    def _choose_attempt(self, _index=None):
        if self._selected not in self._answers or self.job is not None or self.replay_id is not None:
            return
        run_id = self.attempts.currentData()
        turn_id = self.conversation.turns[self._selected - 1].id
        if run_id is None or run_id == self._selection.get(turn_id):
            return
        selection = {**self._selection, turn_id: run_id}
        try:
            self.run_store.save_selection(selection)
        except (ValueError, OSError, TypeError):
            self.status.setText('表示状態を保存できませんでした。')
        else:
            self._selection = selection
            self._show_attempt(self._selected, self._catalog[run_id][1][turn_id])
        self._refresh_answer()

    def _refresh_attempts(self, available):
        if not available:
            self.attempts.setEnabled(False)
            return
        self.attempts.blockSignals(True)
        try:
            self.attempts.clear()
            if self._selected in self._answers:
                turn_id = self.conversation.turns[self._selected - 1].id
                selected = self._selection.get(turn_id)
                self.attempts.addItem('未生成', None)
                history = [run_id for run_id in sorted(self._catalog) if turn_id in self._catalog[run_id][1]]
                for number, run_id in reversed(list(enumerate(history, 1))):
                    if self.replay_id is not None and run_id != selected:
                        continue
                    info, _ = self._catalog[run_id]
                    title = f'試行 {number} · {info.started_at.astimezone():%m/%d %H:%M:%S}'
                    self.attempts.addItem(title, run_id)
                    self.attempts.setItemData(self.attempts.count() - 1,
                                              f'{info.model}\n{run_id}\nプロンプト版: {info.prompt_sha256[:12]}\n資料版: {info.records_sha256[:12]}',
                                              Qt.ItemDataRole.ToolTipRole)
                self.attempts.setCurrentIndex(max(0, self.attempts.findData(selected)))
                if selected is not None:
                    self.attempts.removeItem(0)
            self.attempts.setVisible(self.attempts.count() > 0)
            self.attempts.setEnabled(self.replay_id is None and self.attempts.count() > 1)
        finally:
            self.attempts.blockSignals(False)

    def _refresh_answer(self):
        super()._refresh_answer()
        available = self.job is None and not self.queue
        self.generate_all.setEnabled(available and bool(self._answers))
        self.replays.setEnabled(available and self.replays.count() > 1)
        self.save_replay.setEnabled(available and self.replay_id is None and bool(self._selection))
        self._refresh_attempts(available)
        self.history.set_inline_generate(True, available)
        proposal = self._answers.get(self._selected, ('', None, None))[1]
        self.intent_badges.show_intents(proposal.intents if proposal else (), self.gold.get(self._selected))

    def generate_row(self, key):
        if self.job is None and key in self._answers:
            self.select_answer(key)
            self._begin([key], batch=False)

    def start_batch(self):
        if self.job is None and self._answers:
            self._begin(list(self._answers), batch=True)

    def _begin(self, keys, *, batch):
        try:
            config = self.workspace.config()
            self._settings = config.settings()
            records = self.workspace.records()
            self._search = self.workspace.validate(records, config=config)
            llm_config = self.llm_config()
            self._model = self.model_factory(llm_config)
            self.run_id = self.run_store.create(config, llm_config, records,
                                                [self.conversation.turns[k - 1].id for k in keys])
        except (ValueError, OSError) as exc:
            self.status.setText(str(exc))
            return
        self._pending_selection = {} if batch else dict(self._selection)
        if batch:
            self._clear_results()
        self.batch_size = len(keys) if batch else 0
        self.batch_errors = 0
        self.queue = keys
        self._next_job()

    def _next_job(self):
        key = self.queue.pop(0)
        cutoff = cutoff_at(self.turns, key)
        self._job_key = key
        self._answers[key] = (cutoff.question, None, None)
        self.job = AnswerGeneration(Interview(), cutoff, self._settings, self._search, self._model, monotonic_ns(), self)
        self.job.update.connect(self._update)
        self.job.outcome.connect(self._outcome)
        self.job.finished.connect(self._finished)
        self.status.setText(f'一括生成中：{self.batch_size - len(self.queue)} / {self.batch_size}'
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
            row = RunResult.from_proposal(self.conversation.turns[self._job_key - 1].id, proposal, timing, error)
            self.run_store.save(self.run_id, row)
            self._pending_selection[row.turn_id] = self.run_id
            elapsed = self._result_label(row)
        except (ValueError, OSError, TypeError):
            message = '実行結果を保存できませんでした。'
            error = f'{error} ／ {message}' if error else message
            elapsed = error
        self._answers[self._job_key] = (question, proposal, elapsed)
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
        message = (f'一括生成完了：{self.batch_size}件（失敗 {self.batch_errors}件）'
                   if self.batch_size else self.status.text())
        try:
            if self._pending_selection:
                self.run_store.save_selection(self._pending_selection)
                if self.batch_size and len(self._pending_selection) == self.batch_size:
                    self.run_store.save_selection(self._pending_selection, snapshot=True)
        except (ValueError, OSError, TypeError):
            message += ' ／ リプレイの表示状態を保存できませんでした。'
        try:
            self._catalog[self.run_id] = self.run_store.load(self.run_id)
        except (ValueError, OSError, TypeError):
            message += ' ／ 生成結果を読み込めませんでした。'
        self._list_replays()
        self._restore_replay()
        self.status.setText(message)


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
        self.evaluation = EvaluationPage()
        self.tabs.addTab(self.evaluation, "評価結果")
        self.workspace_page = WorkspacePage(self.settings, workspace_path)
        self.tabs.addTab(self.workspace_page, "ワークスペース")
        self.tabs.addTab(self.settings, "設定")
        self.replay = ReplayPage(self.settings.llm_config, self.model_factory)
        self.tabs.addTab(self.replay, '会話リプレイ')
        self.workspace_page.conversations.replay_button.clicked.connect(self._open_replay)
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

    def _developer_mode(self, enabled):
        self.tabs.setTabVisible(self.tabs.indexOf(self.replay), enabled)
        self.workspace_page.conversations.replay_button.setVisible(enabled)

    def _open_replay(self):
        if not self.settings.developer_mode.isChecked():
            return
        view = self.workspace_page.conversations
        session_id = view.choices.currentData()
        if not session_id or view.store is None:
            return
        try:
            self.replay.load_conversation(self.workspace_page.workspace, view.store.load(session_id))
        except (ValueError, OSError) as exc:
            view.info.setText(str(exc))
            return
        self.tabs.setCurrentWidget(self.replay)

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
        self.workspace_page.setEnabled(not self.session.capture.running)

    def _start_test(self):
        paths = tuple(_INGCROWD / f"japanese-themed-dialogue01_individual_audio{i}.wav" for i in (1, 2))
        self.session.start_test(paths)

    def _start(self):
        try:
            if self.workspace_page.job is not None:
                raise ValueError('資料の準備が終わってから面接を開始してください。')
            monitor, mic, settings, search, config = self.settings.session_inputs(self.workspace_page.workspace)
            self.session.start(monitor, mic, settings, search, self.model_factory(config),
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
            self.tabs.setCurrentWidget(self.workspace_page)
            event.ignore()
            return
        if self.replay.job is not None:
            self.replay.queue.clear()
            self.replay.job.cancel()
            self.replay.job.wait()
        self.session.close()
        super().closeEvent(event)
