"""Choose, inspect, and import saved text conversations in a workspace."""

from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QInputDialog, QLabel,
                               QPlainTextEdit, QPushButton, QVBoxLayout, QWidget)

from .conversations import ConversationStore, SessionInfo, read_turns


class ConversationView(QWidget):
    def __init__(self):
        super().__init__()
        self.store = None
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('保存済みの会話'))
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.choices = QComboBox()
        self.choices.currentIndexChanged.connect(self.show_selected)
        controls.addWidget(self.choices, 1)
        for title, callback in [('更新', self.refresh), ('会話を取り込む…', self.import_file)]:
            button = QPushButton(title)
            button.clicked.connect(callback)
            controls.addWidget(button)
        self.replay_button = QPushButton('リプレイで開く')
        self.replay_button.hide()
        self.replay_button.setEnabled(False)
        controls.addWidget(self.replay_button)
        self.info = QLabel()
        self.info.setTextFormat(Qt.TextFormat.PlainText)
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.preview = QPlainTextEdit(readOnly=True)
        layout.addWidget(self.preview)
        self.set_workspace(None)

    def set_workspace(self, workspace):
        self.store = ConversationStore(workspace.root) if workspace else None
        self.setEnabled(self.store is not None)
        self.refresh()

    def refresh(self, selected=None):
        selected = selected or self.choices.currentData()
        self.choices.blockSignals(True)
        self.choices.clear()
        self.info.clear()
        self.preview.clear()
        self.replay_button.setEnabled(False)
        try:
            for session_id in self.store.list_ids() if self.store else ():
                self.choices.addItem(session_id, session_id)
        except (ValueError, OSError) as exc:
            self.info.setText(str(exc))
            return
        finally:
            self.choices.blockSignals(False)
        if self.choices.count():
            self.choices.setCurrentIndex(max(0, self.choices.findData(selected)))
            self.show_selected()

    def show_selected(self, _index=None):
        self.replay_button.setEnabled(False)
        session_id = self.choices.currentData()
        if self.store is None or not session_id:
            return
        try:
            saved = self.store.load(session_id)
        except (ValueError, OSError):
            self.info.setText('セッションを読み込めません。session.json と conversation.jsonl を確認してください。')
            self.preview.clear()
            return
        self.replay_button.setEnabled(True)
        self.info.setText(f'{saved.info.name} · {saved.info.started_at.astimezone():%Y-%m-%d %H:%M:%S %Z}')
        self.preview.setPlainText('\n\n'.join(f'{turn.id}　{"面接官" if turn.speaker == "i" else "本人"}\n{turn.text}'
                                             for turn in saved.turns))

    def import_file(self):
        if self.store is None:
            return
        path, _ = QFileDialog.getOpenFileName(self, '会話を取り込む', '', 'JSON Lines (*.jsonl)')
        if not path:
            return
        name, accepted = QInputDialog.getText(self, '会話を取り込む', '表示名', text=Path(path).stem)
        if not accepted or not name.strip():
            return
        try:
            saved = self.store.create(SessionInfo(name=name.strip(), started_at=datetime.now(timezone.utc)),
                                      read_turns(Path(path)))
        except (ValueError, OSError) as exc:
            self.info.setText(str(exc))
            return
        self.refresh(saved.id)
