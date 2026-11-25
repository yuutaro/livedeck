"""Developer-mode side-by-side mid-stage dialogue analyzer evaluation view.

Left pane : Analyzer-predicted two-layer transcript (topic_chat_a) with mismatch highlights.
Right pane: Ground-truth two-layer transcript (dialogue_checkpoints.json, topic_chat_a).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .conversations import ConversationStore
from .dialogue import DEFAULT_ANALYZER, get_analyzer_spec, list_analyzers
from .dialogue_eval import (
    DialogueEvalReport,
    DialogueTurnResult,
    evaluate_dialogue_session,
    load_dialogue_report,
    save_dialogue_report,
)
from .replay import replay_turns
from .transcript_layout import Fragment
from .transcript_topics import load_session_topic_map, topic_map_from_dialogue_state
from .transcript_view import TimelineLegend, TranscriptView


class DialogueEvalWorker(QThread):
    progress = Signal(int, int, object, object)
    completed = Signal(object, str)

    def __init__(
        self,
        workspace_dir: Path,
        checkpoints_path: Path,
        analyzer_id: str,
        llm_config,
        parent=None,
    ):
        super().__init__(parent)
        self.workspace_dir = workspace_dir
        self.checkpoints_path = checkpoints_path
        self.analyzer_id = analyzer_id
        self.llm_config = llm_config
        self._loop = None
        self._task = None

    def cancel(self):
        self.requestInterruption()
        loop, task = self._loop, self._task
        if loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass

    async def _run(self):
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.current_task()
        if self.isInterruptionRequested():
            return
        try:
            def on_progress(done, total, row, state):
                if not self.isInterruptionRequested():
                    self.progress.emit(done, total, row, state.clone())

            report = await evaluate_dialogue_session(
                self.workspace_dir,
                self.checkpoints_path,
                analyzer_id=self.analyzer_id,
                llm_config=self.llm_config,
                on_progress=on_progress,
            )
            self.completed.emit(report, '')
        except asyncio.CancelledError:
            self.completed.emit(None, '解析を中断しました。')
        except Exception as exc:
            self.completed.emit(None, str(exc) or '中段アナライザの評価に失敗しました。')

    def run(self):
        try:
            asyncio.run(self._run())
        finally:
            self._task = self._loop = None


class DialogueEvalPage(QWidget):
    busy_changed = Signal()
    analyzer_changed = Signal(str)

    def __init__(self, llm_config_getter, *, repo_root: Path, parent=None):
        super().__init__(parent)
        self.llm_config_getter = llm_config_getter
        self.repo_root = repo_root
        self.workspace = None
        self.checkpoints_path: Path | None = None
        self.conversation = None
        self.report: DialogueEvalReport | None = None
        self.worker: DialogueEvalWorker | None = None
        self._turn_results: dict[int, DialogueTurnResult] = {}
        self._mismatch_indices: tuple[int, ...] = ()
        self._selected_turn: int | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.session_label = QLabel('ワークスペース未選択')
        self.session_label.setTextFormat(Qt.TextFormat.PlainText)
        self.analyzer_combo = QComboBox()
        self.analyzer_combo.setAccessibleName('中段アナライザ')
        self.analyzer_combo.currentIndexChanged.connect(self._on_analyzer_changed)
        self.refresh_analyzers(selected=DEFAULT_ANALYZER)
        self.run_button = QPushButton('解析を実行')
        self.run_button.setProperty('primary', True)
        self.run_button.clicked.connect(self.start_run)
        self.stop_button = QPushButton('中断')
        self.stop_button.clicked.connect(self.stop_worker)
        self.open_btn = QPushButton('結果JSONを開く')
        self.open_btn.clicked.connect(self._open_report_dialog)
        self.save_btn = QPushButton('結果JSONを保存')
        self.save_btn.clicked.connect(self._save_report_dialog)
        self.prev_diff_btn = QPushButton('前の差分')
        self.prev_diff_btn.clicked.connect(lambda: self._jump_mismatch(-1))
        self.next_diff_btn = QPushButton('次の差分')
        self.next_diff_btn.clicked.connect(lambda: self._jump_mismatch(1))

        for w in (
            self.session_label,
            self.analyzer_combo,
            self.run_button,
            self.stop_button,
            self.open_btn,
            self.save_btn,
            self.prev_diff_btn,
            self.next_diff_btn,
        ):
            top.addWidget(w)
        top.addStretch()
        root.addLayout(top)

        self.status = QLabel('dialogue_checkpoints.json があるワークスペースを選択して解析を実行してください。')
        self.status.setObjectName('status')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        root.addWidget(self.status)

        self.summary_bar = QLabel('')
        self.summary_bar.setTextFormat(Qt.TextFormat.PlainText)
        self.summary_bar.setWordWrap(True)
        root.addWidget(self.summary_bar)

        # Side-by-side two-layer conversation panes: Left = Analyzer Output, Right = Ground Truth.
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(10)

        left_box = QGroupBox()
        left_box.setObjectName('conversationPanel')
        left_layout = QVBoxLayout(left_box)
        left_layout.setContentsMargins(12, 10, 12, 10)
        left_header = QHBoxLayout()
        left_title = QLabel('アナライザ生成結果（予測）')
        left_title.setProperty('section', True)
        left_header.addWidget(left_title)
        left_header.addStretch()
        left_header.addWidget(TimelineLegend())
        left_layout.addLayout(left_header)
        self.predicted_view = TranscriptView(turn_numbers=True)
        self.predicted_view.turn_clicked.connect(lambda key: self._select_turn(key, source='left'))
        left_layout.addWidget(self.predicted_view, 1)

        right_box = QGroupBox()
        right_box.setObjectName('conversationPanel')
        right_layout = QVBoxLayout(right_box)
        right_layout.setContentsMargins(12, 10, 12, 10)
        right_header = QHBoxLayout()
        right_title = QLabel('テストデータ（正解）')
        right_title.setProperty('section', True)
        right_header.addWidget(right_title)
        right_header.addStretch()
        right_header.addWidget(TimelineLegend())
        right_layout.addLayout(right_header)
        self.gold_view = TranscriptView(turn_numbers=True)
        self.gold_view.turn_clicked.connect(lambda key: self._select_turn(key, source='right'))
        right_layout.addWidget(self.gold_view, 1)

        splitter.addWidget(left_box)
        splitter.addWidget(right_box)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, 1)

        self.detail_view = QPlainTextEdit()
        self.detail_view.setReadOnly(True)
        self.detail_view.setFixedHeight(112)
        self.detail_view.setPlaceholderText('左右どちらかのターンをクリックすると、正解と予測の詳細比較を表示します。')
        root.addWidget(self.detail_view)

        self._update_controls()

    def refresh_analyzers(self, selected: str | None = None) -> None:
        target = selected or self.analyzer_combo.currentData() or DEFAULT_ANALYZER
        self.analyzer_combo.blockSignals(True)
        try:
            self.analyzer_combo.clear()
            for spec in list_analyzers():
                self.analyzer_combo.addItem(spec.label, spec.id)
                self.analyzer_combo.setItemData(self.analyzer_combo.count() - 1, spec.description, Qt.ItemDataRole.ToolTipRole)
            idx = self.analyzer_combo.findData(target)
            self.analyzer_combo.setCurrentIndex(max(0, idx))
        finally:
            self.analyzer_combo.blockSignals(False)

    def set_analyzer(self, name: str) -> None:
        idx = self.analyzer_combo.findData(name)
        if idx < 0:
            self.refresh_analyzers(selected=name)
            return
        if self.analyzer_combo.currentIndex() != idx:
            self.analyzer_combo.blockSignals(True)
            try:
                self.analyzer_combo.setCurrentIndex(idx)
            finally:
                self.analyzer_combo.blockSignals(False)

    def _on_analyzer_changed(self) -> None:
        name = self.analyzer_combo.currentData()
        if name:
            self.analyzer_changed.emit(name)

    def set_workspace(self, workspace) -> None:
        if self.worker is not None:
            return
        self.workspace = workspace
        self.checkpoints_path = None
        self.conversation = None
        self.report = None
        self._turn_results.clear()
        self._mismatch_indices = ()
        self._selected_turn = None
        self.summary_bar.setText('')
        self.detail_view.clear()
        self.predicted_view.set_mismatch_keys(())
        self.gold_view.set_mismatch_keys(())

        if workspace is None:
            self.session_label.setText('ワークスペース未選択')
            self.predicted_view.set_topic_map({})
            self.predicted_view.set_turns(())
            self.gold_view.set_topic_map({})
            self.gold_view.set_turns(())
            self._update_controls()
            return

        dc_path = workspace.root / 'dialogue_checkpoints.json'
        if not dc_path.is_file():
            self.session_label.setText(f'{workspace.root.name}（dialogue_checkpoints.json なし）')
            self.predicted_view.set_topic_map({})
            self.predicted_view.set_turns(())
            self.gold_view.set_topic_map({})
            self.gold_view.set_turns(())
            self.status.setText('このワークスペースには dialogue_checkpoints.json がありません。')
            self._update_controls()
            return

        try:
            import json
            doc = json.loads(dc_path.read_text(encoding='utf-8'))
            session_id = doc['session_id']
            conv = ConversationStore(workspace.root).load(session_id)
        except (OSError, ValueError, KeyError) as exc:
            self.session_label.setText('読み込みエラー')
            self.status.setText(f'対話チェックポイントを読み込めません: {exc}')
            self._update_controls()
            return

        self.checkpoints_path = dc_path
        self.conversation = conv
        self.session_label.setText(f'{workspace.root.name} · {session_id} ({len(conv.turns)}発話)')
        turns = replay_turns(conv)
        frags = tuple(Fragment(t.speaker, t.start_ns, t.end_ns, t.text) for t in turns)
        gold_map = load_session_topic_map(workspace.root, conv)
        self.gold_view.set_topic_map(gold_map)
        self.gold_view.set_turns(frags)
        self.predicted_view.set_topic_map({})
        self.predicted_view.set_turns(frags)
        self.status.setText('「解析を実行」または「結果JSONを開く」で左ペインにアナライザ生成結果を表示します。')
        self._update_controls()

    def _update_controls(self) -> None:
        running = self.worker is not None
        ready = self.workspace is not None and self.checkpoints_path is not None and self.conversation is not None
        self.analyzer_combo.setEnabled(not running)
        self.run_button.setEnabled(ready and not running)
        self.stop_button.setEnabled(running)
        self.open_btn.setEnabled(ready and not running)
        self.save_btn.setEnabled(self.report is not None and not running)
        has_diff = bool(self._mismatch_indices)
        self.prev_diff_btn.setEnabled(has_diff and not running)
        self.next_diff_btn.setEnabled(has_diff and not running)

    def start_run(self) -> None:
        if self.worker is not None or self.workspace is None or self.checkpoints_path is None:
            return
        analyzer_id = self.analyzer_combo.currentData() or DEFAULT_ANALYZER
        spec = get_analyzer_spec(analyzer_id)
        llm_config = None
        if spec.requires_llm:
            try:
                llm_config = self.llm_config_getter()
            except ValueError as exc:
                self.status.setText(str(exc))
                return

        self._turn_results.clear()
        self._mismatch_indices = ()
        self.predicted_view.set_mismatch_keys(())
        self.gold_view.set_mismatch_keys(())
        self.summary_bar.setText('')
        self.detail_view.clear()

        self.worker = DialogueEvalWorker(
            self.workspace.root,
            self.checkpoints_path,
            analyzer_id,
            llm_config,
            self,
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.completed.connect(self._on_completed)
        self.worker.finished.connect(self._on_finished)
        self.status.setText(f'中段アナライザ ({analyzer_id}) を実行中…')
        self._update_controls()
        self.busy_changed.emit()
        self.worker.start()

    def stop_worker(self) -> None:
        if self.worker is not None:
            self.worker.cancel()
            self.worker.wait()

    def _on_progress(self, done: int, total: int, row: DialogueTurnResult, state) -> None:
        self._turn_results[row.turn_index] = row
        self.status.setText(f'解析中：{done} / {total}（{row.turn_id}: {row.predicted_action}）')
        self.predicted_view.set_topic_map(topic_map_from_dialogue_state(state))
        mismatches = tuple(idx for idx, r in sorted(self._turn_results.items()) if r.is_mismatch)
        self.predicted_view.set_mismatch_keys(mismatches)
        self.gold_view.set_mismatch_keys(mismatches)

    def _on_completed(self, report: DialogueEvalReport | None, error: str) -> None:
        if error or report is None:
            self.status.setText(error or '解析に失敗しました。')
            return
        self.apply_report(report)
        self.status.setText(f'解析完了：{report.analyzer}（{report.summary.total_turns_evaluated}ターン評価）')

    def _on_finished(self) -> None:
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.deleteLater()
        self._update_controls()
        self.busy_changed.emit()

    def apply_report(self, report: DialogueEvalReport) -> None:
        self.report = report
        self._turn_results = {row.turn_index: row for row in report.turns}
        self._mismatch_indices = report.mismatch_turn_indices()
        if self.conversation is not None:
            pred_map = report.to_topic_map(self.conversation)
            self.predicted_view.set_topic_map(pred_map)
        self.predicted_view.set_mismatch_keys(self._mismatch_indices)
        self.gold_view.set_mismatch_keys(self._mismatch_indices)
        s = report.summary
        self.summary_bar.setText(
            f'Action一致 {s.action_exact_match * 100:.1f}%   '
            f'Trigger P/R/F1 {s.trigger_precision * 100:.1f}% / {s.trigger_recall * 100:.1f}% / {s.trigger_f1 * 100:.1f}% '
            f'(TP={s.trigger_tp} FP={s.trigger_fp} FN={s.trigger_fn})   '
            f'意図一致 {s.intent_exact_match_on_triggers * 100:.1f}%   '
            f'Live Recall@3 {s.live_recall_at_3 * 100:.1f}%   '
            f'話題数 {s.topics_created}   差分 {len(self._mismatch_indices)}件   '
            f'p50/p95 {s.latency_p50_ms}/{s.latency_p95_ms} ms'
        )
        if self._mismatch_indices:
            target = self._mismatch_indices[0]
            self._select_turn(target, source='jump')
            QTimer.singleShot(0, lambda t=target: self._scroll_both(t))
        elif report.turns:
            target = report.turns[0].turn_index
            self._select_turn(target, source='jump')
            QTimer.singleShot(0, lambda t=target: self._scroll_both(t))
        self._update_controls()

    def _scroll_both(self, turn_index: int) -> None:
        self.predicted_view.scroll_to_turn(turn_index)
        self.gold_view.scroll_to_turn(turn_index)

    def _select_turn(self, turn_index: int, *, source: str) -> None:
        self._selected_turn = turn_index
        self.predicted_view.set_selected_turn(turn_index, scroll=(source != 'left'))
        self.gold_view.set_selected_turn(turn_index, scroll=(source != 'right'))
        row = self._turn_results.get(turn_index)
        if row is None:
            if self.conversation is not None and 1 <= turn_index <= len(self.conversation.turns):
                t = self.conversation.turns[turn_index - 1]
                self.detail_view.setPlainText(f'#{turn_index:02d} ({t.id}) 話者={t.speaker}\n{t.text}\n（評価チェックポイント対象外の発話）')
            return
        status_tag = '差分あり' if row.is_mismatch else '一致'
        recall_txt = '—' if row.recall_at_3 is None else f'{row.recall_at_3 * 100:.1f}%'
        lines = [
            f'#{row.turn_index:02d} ({row.turn_id}) [{status_tag}]  レイテンシ: {row.latency_ms} ms',
            f'Action   : 正解={row.expected_action} ／ 予測={row.predicted_action}   '
            f'意図: 正解={row.expected_intents} ／ 予測={row.predicted_intents}',
            f'話題     : 正解グループ={row.expected_topic_group} ／ 予測={row.topic_id} ({row.topic_label})',
            f'統合質問 : {row.resolved_question or "（wait / なし）"}',
            f'検索     : Recall@3={recall_txt}  正解={row.gold_record_ids} ／ 予測={row.ranked_record_ids}',
        ]
        if row.notes:
            lines.append(f'メモ     : {row.notes}')
        self.detail_view.setPlainText('\n'.join(lines))

    def _jump_mismatch(self, step: int) -> None:
        if not self._mismatch_indices:
            return
        if self._selected_turn in self._mismatch_indices:
            idx = (self._mismatch_indices.index(self._selected_turn) + step) % len(self._mismatch_indices)
        else:
            idx = 0 if step > 0 else len(self._mismatch_indices) - 1
        self._select_turn(self._mismatch_indices[idx], source='jump')

    def _open_report_dialog(self) -> None:
        start_dir = self.repo_root / 'artifacts' / 'eval' / 'dialogue'
        path, _ = QFileDialog.getOpenFileName(
            self,
            '中段アナライザ評価結果 JSON を開く',
            str(start_dir if start_dir.is_dir() else self.repo_root),
            'JSON (*.json)',
        )
        if not path:
            return
        try:
            report = load_dialogue_report(Path(path))
        except (OSError, ValueError) as exc:
            self.status.setText(f'結果 JSON を読み込めません: {exc}')
            return
        self.apply_report(report)
        self.status.setText(f'結果 JSON を読み込みました: {Path(path).name}')

    def _save_report_dialog(self) -> None:
        if self.report is None:
            return
        default_dir = self.repo_root / 'artifacts' / 'eval' / 'dialogue'
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
        default_path = default_dir / f'{self.report.analyzer}-{stamp}.json'
        path, _ = QFileDialog.getSaveFileName(
            self,
            '中段アナライザ評価結果 JSON を保存',
            str(default_path),
            'JSON (*.json)',
        )
        if not path:
            return
        try:
            save_dialogue_report(Path(path), self.report)
        except OSError as exc:
            self.status.setText(f'保存できませんでした: {exc}')
            return
        self.status.setText(f'保存しました: {Path(path).name}')
