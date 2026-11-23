"""The two-screen PySide6 desktop interface."""

import os
from subprocess import SubprocessError
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QColor, QCloseEvent, QPalette, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QMainWindow, QPlainTextEdit, QPushButton,
    QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from .audio import PlaybackStream, list_playback_streams, list_sources
from .core import InterviewSettings, Speaker
from .llm import LLMConfig, OpenAIAnswerModel
from .search import DocumentIndex
from .transcript_layout import Bunkai, Fragment, display_runs, sentence_offsets


_STYLE = """
QWidget { font-size: 14px; }
QLabel#headline { font-size: 24px; font-weight: bold; }
QLabel#status { padding: 8px; background: palette(alternate-base); }
QPushButton#ask { font-weight: bold; padding: 10px 20px; }
QPlainTextEdit#answer { font-size: 19px; }
QGroupBox { font-weight: bold; margin-top: 1em; padding-top: 0.5em; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; }
"""
_LABELS = {Speaker.INTERVIEWER: "面接官", Speaker.USER: "自分"}
_INGCROWD = Path(__file__).resolve().parents[2] / "artifacts" / "ingcrowd"


def label(text=""):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(True)
    return widget


def text_view():
    view = QPlainTextEdit()
    view.setReadOnly(True)
    return view


class SettingsPage(QWidget):
    def __init__(self, storage: QSettings, sources, playback_streams):
        super().__init__()
        self.storage, self.sources, self.playback_streams = storage, sources, playback_streams
        layout = QVBoxLayout(self)
        form = QFormLayout()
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
        self.auto = QCheckBox("相手の発話が約0.9秒止まったら回答案を生成する")
        self.auto.setChecked(storage.value("interview/auto_answer", True, type=bool))
        form.addRow("自動生成", self.auto)
        form.addRow("面接の設定", self.situation)
        form.addRow("回答方針", self.policy)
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
        save.clicked.connect(self.save)
        actions.addWidget(save)
        layout.addWidget(label("回答生成時に、実際の会話と関連資料の抜粋を指定した API に送信します。音声はローカル処理です。"))
        self.notice = label()
        layout.addWidget(self.notice)
        self.refresh_sources()

    def refresh_sources(self):
        try:
            sources = self.sources()
        except (ValueError, OSError, SubprocessError):
            self.notice.setText("音声入力元を取得できません。PipeWire と pactl を確認してください。")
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
        self.notice.clear()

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
            "interview/situation": self.situation.text(), "interview/policy": self.policy.text(),
            "interview/auto_answer": self.auto.isChecked(),
        }.items():
            self.storage.setValue(key, value)
        self.storage.sync()
        self.notice.setText("設定を保存しました。" if self.storage.status() == QSettings.Status.NoError
                            else "設定をディスクに保存できませんでした。")

    def session_inputs(self):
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
        config = LLMConfig(self.url.text().strip(), self.model.text().strip(), self.key.text().strip(),
                           disable_qwen_thinking=self.thinking.isChecked())
        return (monitor, mic, InterviewSettings(self.situation.text(), self.policy.text()),
                DocumentIndex.load(map(Path, self._documents())), config)


class InterviewPage(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        title = label("面接セッション")
        title.setObjectName("headline")
        layout.addWidget(title)
        self.status = label()
        self.status.setObjectName("status")
        layout.addWidget(self.status)
        buttons = QHBoxLayout()
        self.start = QPushButton("面接を開始")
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
        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, 1)
        conversation, answer = QGroupBox("会話"), QGroupBox("回答案")
        splitter.addWidget(conversation)
        splitter.addWidget(answer)
        splitter.setSizes([440, 540])
        history_layout = QVBoxLayout(conversation)
        self.history = text_view()
        palette = self.history.palette()
        palette.setColor(QPalette.ColorRole.Base, QColor("#1c1e22"))
        palette.setColor(QPalette.ColorRole.Text, QColor("#ffffff"))
        self.history.setPalette(palette)
        history_layout.addWidget(self.history, 1)
        self._turns = ()
        self._splitter = Bunkai()
        answer_layout = QVBoxLayout(answer)
        self.question = label("対象の質問：—")
        self.question.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        answer_layout.addWidget(self.question)
        self.answer = text_view()
        self.answer.setObjectName("answer")
        answer_layout.addWidget(self.answer, 3)
        answer_layout.addWidget(label("出典"))
        self.sources = QListWidget()
        self.sources.setMaximumHeight(85)
        self.sources.currentRowChanged.connect(self._show_source)
        answer_layout.addWidget(self.sources)
        self.excerpt = text_view()
        answer_layout.addWidget(self.excerpt, 2)
        self.timing = label()
        answer_layout.addWidget(self.timing)
        self._citations = ()

    def show_proposal(self, proposal):
        self.answer.setPlainText(proposal.text.lstrip() if proposal else "")
        citations = proposal.citations if proposal else ()
        if citations != self._citations:
            selection = self.sources.currentRow()
            self._citations = citations
            self.sources.clear()
            for source in citations:
                self.sources.addItem(f"{Path(source.path).name} · {source.first_line}–{source.last_line} 行")
            if citations:
                self.sources.setCurrentRow(max(0, selection))
            else:
                self.excerpt.clear()

    def _show_source(self, row):
        if 0 <= row < len(self._citations):
            source = self._citations[row]
            self.excerpt.setPlainText(f"{source.path}\n{source.first_line}–{source.last_line} 行\n\n{source.text}")

    def show_timing(self, timing):
        if timing is None:
            self.timing.clear()
            return
        first = "—" if timing.first_sentence_ms is None else f"{timing.first_sentence_ms / 1000:.2f} 秒"
        self.timing.setText(f"区切りから：確定 {timing.flush_ms / 1000:.2f} 秒 ／ 一文 {first} ／ 完了 {timing.completion_ms / 1000:.2f} 秒")


class MainWindow(QMainWindow):
    def __init__(self, session, *, storage=None, sources=list_sources,
                 playback_streams=list_playback_streams, model_factory=OpenAIAnswerModel):
        super().__init__()
        self.session = session
        self.model_factory = model_factory
        self.setWindowTitle("面接チートシート")
        self.resize(1040, 720)
        self.setStyleSheet(_STYLE)
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.interview = InterviewPage()
        self.settings = SettingsPage(storage if storage is not None else QSettings("Cheetsheet", "Interview"),
                                     sources, playback_streams)
        self.tabs.addTab(self.interview, "面接")
        self.tabs.addTab(self.settings, "設定")
        view = self.interview
        view.start.clicked.connect(self._start)
        view.end.clicked.connect(session.end)
        view.test.clicked.connect(self._start_test)
        view.ask.clicked.connect(session.ask)
        session.status_changed.connect(view.status.setText)
        session.capabilities_changed.connect(self._buttons)
        session.transcript_changed.connect(self._transcript)
        session.question_changed.connect(lambda text: view.question.setText(f"対象の質問：{text or '—'}"))
        session.proposal_changed.connect(view.show_proposal)
        session.timing_changed.connect(view.show_timing)
        view.status.setText(session.status)
        self._buttons()

    def _buttons(self):
        self.interview.start.setEnabled(self.session.can_start)
        self.interview.end.setEnabled(self.session.capture.running)
        self.interview.end.setText("停止" if self.session.test_running else "面接を終了")
        self.interview.test.setEnabled(self.session.can_start)
        self.interview.ask.setEnabled(self.session.can_ask)
        self.settings.setEnabled(not self.session.capture.running)

    def _start_test(self):
        paths = tuple(_INGCROWD / f"japanese-themed-dialogue01_individual_audio{i}.wav" for i in (1, 2))
        self.session.start_test(paths)

    def _start(self):
        try:
            monitor, mic, settings, search, config = self.settings.session_inputs()
            self.session.start(monitor, mic, settings, search, self.model_factory(config),
                               auto_answer=self.settings.auto.isChecked())
        except (ValueError, OSError) as exc:
            self.tabs.setCurrentWidget(self.settings)
            self.settings.notice.setText(str(exc))

    def _transcript(self):
        view = self.interview
        turns = [Fragment(turn.speaker, turn.start_ns, turn.end_ns, turn.text)
                 for turn in self.session.interview.history]
        turns.extend(Fragment(speaker, start, start, text, False)
                     for speaker, text in self.session.interims.items() if text
                     for start in (self.session.interim_starts[speaker],))
        ordered = tuple(sorted(turns, key=lambda turn: turn.start_ns))
        if ordered == view._turns:
            return
        view._turns = ordered
        scrollbar = view.history.verticalScrollBar()
        position = scrollbar.value()
        follow = position == scrollbar.maximum()
        view.history.clear()
        cursor = QTextCursor(view.history.document())
        for index, (continuation, run) in enumerate(display_runs(ordered)):
            if index:
                cursor.insertBlock()
                if not continuation:
                    cursor.insertBlock()
            confirmed = ''.join(turn.text for turn in run if turn.final)
            breaks = set(sentence_offsets(confirmed, view._splitter))
            position_in_run = 0
            for turn_index, turn in enumerate(run):
                fmt = QTextCharFormat()
                fmt.setForeground(QColor("#ffffff" if turn.final else "#9ba1ac"))
                if turn_index == 0:
                    cursor.insertText(f"{_LABELS[turn.speaker]}：", fmt)
                end = position_in_run + len(turn.text)
                left = position_in_run
                for boundary in sorted(b for b in breaks if left <= b < end):
                    cursor.insertText(turn.text[left - position_in_run:boundary - position_in_run], fmt)
                    cursor.insertBlock()
                    left = boundary
                cursor.insertText(turn.text[left - position_in_run:], fmt)
                position_in_run = end
        scrollbar.setValue(scrollbar.maximum() if follow else position)

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, "_boot_scheduled", False):
            self._boot_scheduled = True
            QTimer.singleShot(0, self, self.session.boot)

    def closeEvent(self, event: QCloseEvent):
        self.session.close()
        super().closeEvent(event)
