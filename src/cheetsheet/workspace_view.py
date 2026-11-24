"""Workspace selection and preparation controls for the desktop app."""

import asyncio
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QThread, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QInputDialog, QLabel, QMessageBox,
                               QPushButton, QVBoxLayout, QWidget)

from .conversation_view import ConversationView
from .preparation import prepare_workspace
from .preparation.openai_backend import OpenAIPreparation
from .workspace import Workspace, WorkspaceConfig, workspace_root


class PreparationJob(QThread):
    result = Signal(str)

    def __init__(self, workspace, backend, parent):
        super().__init__(parent)
        self.workspace, self.backend = workspace, backend

    def run(self):
        try:
            result = asyncio.run(prepare_workspace(self.workspace, self.backend))
            self.result.emit(f'{len(result.records)}件の資料を準備しました。')
        except (ValueError, OSError) as exc:
            self.result.emit(str(exc))
        except Exception:
            self.result.emit('資料を準備できませんでした。設定と接続先を確認してください。')


class WorkspacePage(QWidget):
    def __init__(self, settings, path=None):
        super().__init__()
        self.settings = settings
        self.workspace = None
        self.job = None
        layout = QVBoxLayout(self)
        self.name = QLabel('ワークスペース未選択')
        self.name.setWordWrap(True)
        layout.addWidget(self.name)
        buttons = QHBoxLayout()
        self.actions = []
        for title, callback in [('新規作成', self.create), ('開く', self.choose),
                                ('選択を解除', self.clear), ('原本フォルダー', self.open_documents),
                                ('面接設定を開く', self.open_config),
                                ('引用レコードを開く', self.open_records), ('資料を準備', self.prepare)]:
            button = QPushButton(title)
            button.clicked.connect(callback)
            buttons.addWidget(button)
            self.actions.append(button)
        layout.addLayout(buttons)
        self.notice = QLabel()
        for label in (self.name, self.notice):
            label.setTextFormat(Qt.TextFormat.PlainText)
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        self.conversations = ConversationView()
        layout.addWidget(self.conversations, 1)
        configured = path if path is not None else settings.storage.value('interview/workspace', '')
        if configured:
            # Keep invalid saved paths selected: do not silently start using legacy documents.
            self.select(Workspace(configured), persist=False)

    def select(self, ws, *, persist=True):
        self.workspace = ws
        if persist:
            self.settings.storage.setValue('interview/workspace', str(ws.root) if ws else '')
        self.notice.clear()
        self.conversations.set_workspace(ws)
        if ws is None:
            self.name.setText('ワークスペース未選択')
            return
        try:
            self.name.setText(f'{ws.config().name}\n{ws.root}')
        except (ValueError, OSError):
            self.name.setText(str(ws.root))
            self.notice.setText('workspace.json を読み込めません。')

    def clear(self):
        self.select(None)

    def create(self):
        name, accepted = QInputDialog.getText(self, 'ワークスペースを作成', '表示名')
        if not accepted or not name.strip():
            return
        config = WorkspaceConfig(name=name.strip(), target_id=self.settings.target.text().strip(),
                                 situation=self.settings.situation.text(), answer_policy=self.settings.policy.text())
        try:
            self.select(Workspace.create(workspace_root() / uuid4().hex[:12], config))
            self.open_documents()
        except (ValueError, OSError) as exc:
            self.notice.setText(str(exc))

    def choose(self):
        file, _ = QFileDialog.getOpenFileName(self, 'ワークスペースを開く', str(workspace_root()), 'workspace.json (workspace.json)')
        if file:
            self.select(Workspace(Path(file).parent))

    def open_documents(self):
        if self.workspace:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.workspace.documents)))

    def open_config(self):
        if self.workspace:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.workspace.config_path)))

    def open_records(self):
        if self.workspace and self.workspace.record_path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.workspace.record_path)))

    def prepare(self):
        if self.workspace is None or self.job is not None:
            return
        if QMessageBox.question(self, '資料を準備', 'documents/ の全テキストと面接設定を、指定した LLM API に送信します。続けますか？') != QMessageBox.StandardButton.Yes:
            return
        try:
            backend = OpenAIPreparation(self.settings.llm_config())
        except ValueError as exc:
            self.notice.setText(str(exc))
            return
        self.notice.setText('資料を準備しています…')
        for button in self.actions:
            button.setEnabled(False)
        self.job = PreparationJob(self.workspace, backend, self)
        self.job.result.connect(self.notice.setText)
        self.job.finished.connect(self._finished)
        self.job.start()

    def _finished(self):
        job, self.job = self.job, None
        job.deleteLater()
        for button in self.actions:
            button.setEnabled(True)
