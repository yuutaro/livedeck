"""Developer-mode mid-stage dialogue analyzer evaluation view (2-tab layout: Side-by-Side Comparison & Matplotlib Report)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .conversations import ConversationStore
from .dialogue import DEFAULT_ANALYZER, get_analyzer_spec, list_analyzers
from .dialogue_charts import DialogueChartCanvas, filter_dialogue_records
from .dialogue_eval import (
    DialogueEvalReport,
    DialogueTurnResult,
    evaluate_dialogue_session,
    load_dialogue_report,
    save_dialogue_report,
)
from .dialogue_results import (
    DialogueLeaderboardRow,
    DialogueScoreRecord,
    default_dialogue_results_dir,
    format_dialogue_leaderboard_markdown,
    load_all_dialogue_scores,
    upsert_dialogue_score,
)
from .replay import replay_turns
from .single_turn_intent_view import SingleTurnIntentTestPage
from .title_similarity import (
    DEFAULT_TITLE_SIMILARITY_EVALUATORS,
    primary_title_similarity_score,
)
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
        *,
        repo_root: Path,
        title_evaluators: tuple[str, ...] = DEFAULT_TITLE_SIMILARITY_EVALUATORS,
        parent=None,
    ):
        super().__init__(parent)
        self.workspace_dir = workspace_dir
        self.checkpoints_path = checkpoints_path
        self.analyzer_id = analyzer_id
        self.llm_config = llm_config
        self.repo_root = repo_root
        self.title_evaluators = title_evaluators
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
                title_evaluators=self.title_evaluators,
                repo_root=self.repo_root,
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

    def __init__(
        self,
        llm_config_getter,
        *,
        repo_root: Path,
        results_dir: Path | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.llm_config_getter = llm_config_getter
        self.repo_root = repo_root
        self.results_dir = results_dir or default_dialogue_results_dir(repo_root)
        self.workspace = None
        self.checkpoints_path: Path | None = None
        self.conversation = None
        self.report: DialogueEvalReport | None = None
        self.worker: DialogueEvalWorker | None = None
        self._turn_results: dict[int, DialogueTurnResult] = {}
        self._mismatch_indices: tuple[int, ...] = ()
        self._selected_turn: int | None = None
        self._score_records: list[DialogueScoreRecord] = []
        self._leaderboard_rows: list[DialogueLeaderboardRow] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)

        # Top control bar
        top = QHBoxLayout()
        top.setSpacing(8)
        self.session_label = QLabel('ワークスペース未選択')
        self.session_label.setTextFormat(Qt.TextFormat.PlainText)
        self.analyzer_combo = QComboBox()
        self.analyzer_combo.setAccessibleName('中段アナライザ')
        self.analyzer_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.analyzer_combo.setMinimumContentsLength(14)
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

        # Main 2-tab layout: Tab 1 = Side-by-Side Comparison, Tab 2 = Matplotlib Report Dashboard
        self.main_tabs = QTabWidget()
        self.main_tabs.setStyleSheet('QTabBar::tab { padding: 6px 20px; }')
        self.main_tabs.currentChanged.connect(self._on_tab_changed)

        # --- Tab 1: Side-by-side two-layer conversation panes + Detail Inspector ---
        compare_tab = QWidget()
        cmp_root = QVBoxLayout(compare_tab)
        cmp_root.setContentsMargins(0, 8, 0, 0)
        cmp_root.setSpacing(8)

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
        cmp_root.addWidget(splitter, 1)

        self.detail_view = QPlainTextEdit()
        self.detail_view.setReadOnly(True)
        self.detail_view.setFixedHeight(128)
        self.detail_view.setPlaceholderText('左右どちらかのターンをクリックすると、正解と予測の詳細比較（話題帰属・タイトル類似度含む）を表示します。')
        cmp_root.addWidget(self.detail_view)

        self.main_tabs.addTab(compare_tab, '会話比較')

        # --- Tab 2: Report Dashboard (Auto-loaded JSON -> Matplotlib Charts + Table) ---
        report_tab = QWidget()
        rep_root = QVBoxLayout(report_tab)
        rep_root.setContentsMargins(0, 8, 0, 0)
        rep_root.setSpacing(8)

        rep_bar = QHBoxLayout()
        rep_bar.setSpacing(8)
        self.session_filter_combo = QComboBox()
        self.session_filter_combo.setAccessibleName('セッション絞り込み')
        self.session_filter_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.session_filter_combo.setMinimumContentsLength(8)
        self.session_filter_combo.addItem('全セッション', '')
        self.session_filter_combo.currentIndexChanged.connect(self._render_report_widgets)

        self.situation_filter_combo = QComboBox()
        self.situation_filter_combo.setAccessibleName('シチュエーション絞り込み')
        self.situation_filter_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.situation_filter_combo.setMinimumContentsLength(8)
        self.situation_filter_combo.addItem('全シチュエーション', '')
        self.situation_filter_combo.currentIndexChanged.connect(self._render_report_widgets)

        self.title_metric_combo = QComboBox()
        self.title_metric_combo.setAccessibleName('タイトル類似度指標')
        self.title_metric_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.title_metric_combo.setMinimumContentsLength(8)
        self.title_metric_combo.addItem('自動 (Embedding優先)', '')
        self.title_metric_combo.currentIndexChanged.connect(self._render_report_widgets)

        self.common_only_check = QCheckBox('共通セッションのみ')
        self.common_only_check.toggled.connect(self._render_report_widgets)

        self.reload_report_btn = QPushButton('JSON 再読込')
        self.reload_report_btn.clicked.connect(self.refresh_report_dashboard)

        self.save_chart_btn = QPushButton('グラフを PNG 保存')
        self.save_chart_btn.clicked.connect(self._save_chart_png)

        self.copy_md_btn = QPushButton('Markdown コピー')
        self.copy_md_btn.clicked.connect(self._copy_report_markdown)

        for w in (
            QLabel('セッション'), self.session_filter_combo,
            QLabel('状況'), self.situation_filter_combo,
            QLabel('タイトル指標'), self.title_metric_combo,
            self.common_only_check,
            self.reload_report_btn,
            self.save_chart_btn,
            self.copy_md_btn,
        ):
            rep_bar.addWidget(w)
        rep_bar.addStretch()
        rep_root.addLayout(rep_bar)

        rep_splitter = QSplitter(Qt.Orientation.Vertical)
        self.chart_canvas = DialogueChartCanvas()
        rep_splitter.addWidget(self.chart_canvas)

        self.leaderboard_table = QTableWidget(0, 12)
        self.leaderboard_table.setHorizontalHeaderLabels([
            '#', 'アナライザ', 'モデル', 'セッション', 'Action ↑',
            'Trig F1 ↑', '意図 ↑', 'R@3 ↑', 'B-cubed ↑', '境界 F1 ↑', '誤帰属 ↓', 'タイトル類似 ↑',
        ])
        self.leaderboard_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.leaderboard_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.leaderboard_table.verticalHeader().setVisible(False)
        header = self.leaderboard_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        rep_splitter.addWidget(self.leaderboard_table)
        rep_splitter.setSizes([520, 200])
        rep_root.addWidget(rep_splitter, 1)

        self.single_turn_intent_page = SingleTurnIntentTestPage(
            self.llm_config_getter,
            lambda: self.analyzer_combo.currentData() or DEFAULT_ANALYZER,
            repo_root=self.repo_root,
            parent=self,
        )
        self.single_turn_intent_page.busy_changed.connect(self.busy_changed.emit)
        self.main_tabs.addTab(self.single_turn_intent_page, '単発テスト')
        self.main_tabs.addTab(report_tab, 'レポート')
        root.addWidget(self.main_tabs, 1)

        self.refresh_report_dashboard()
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

    def _on_tab_changed(self, index: int) -> None:
        if index == 2:
            self.refresh_report_dashboard()

    def set_workspace(self, workspace) -> None:
        if self.worker is not None:
            return
        self.workspace = workspace
        self.single_turn_intent_page.set_workspace(workspace)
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
        self.refresh_report_dashboard()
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
        self.save_chart_btn.setEnabled(bool(self._leaderboard_rows))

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
            repo_root=self.repo_root,
            parent=self,
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.completed.connect(self._on_completed)
        self.worker.finished.connect(self._on_finished)
        self.status.setText(f'中段アナライザ ({analyzer_id}) を実行中…')
        self._update_controls()
        self.busy_changed.emit()
        self.worker.start()

    def stop_worker(self) -> None:
        self.single_turn_intent_page.stop_worker()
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
        notes: list[str] = []
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        out_path = self.repo_root / 'artifacts' / 'eval' / 'dialogue' / f'{stamp}-{report.analyzer}.json'
        try:
            save_dialogue_report(out_path, report)
            notes.append(f'詳細: {out_path.name}')
        except OSError:
            notes.append('詳細保存失敗')
        try:
            ws_id = self.workspace.root.name if self.workspace is not None else report.workspace_name
            record, _ = upsert_dialogue_score(report, self.results_dir, repo_root=self.repo_root, workspace_id=ws_id)
            notes.append(f'スコア記録: {record.record_id}.json')
        except OSError:
            notes.append('スコア記録失敗')

        self.apply_report(report)
        self.refresh_report_dashboard()
        saved_msg = f'（{" / ".join(notes)}）' if notes else ''
        self.status.setText(f'解析完了：{report.analyzer}（{report.summary.total_turns_evaluated}ターン評価）{saved_msg}')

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
        primary_title = primary_title_similarity_score(s.title_similarity)
        title_txt = f'タイトル類似({primary_title[0]}) {primary_title[1] * 100:.1f}%' if primary_title else 'タイトル類似 —'
        self.summary_bar.setText(
            f'Action一致 {s.action_exact_match * 100:.1f}%   |   '
            f'Trigger F1 {s.trigger_f1 * 100:.1f}% (FP={s.trigger_fp}, FN={s.trigger_fn})   |   '
            f'意図一致 {s.intent_exact_match_on_triggers * 100:.1f}%   |   '
            f'R@3 {s.live_recall_at_3 * 100:.1f}%   |   '
            f'話題 B-cubed {s.topic_bcubed_f1 * 100:.1f}% / 境界 {s.topic_boundary_f1 * 100:.1f}% / 誤帰属 {s.topic_leak_count}件   |   '
            f'{title_txt}   |   '
            f'差分 {len(self._mismatch_indices)}件   |   '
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

    def _title_scores_for_group(self, topic_group: str) -> str:
        if self.report is None or not topic_group:
            return ''
        chunks: list[str] = []
        for eid, ev in self.report.title_evaluations.items():
            for ps in ev.pair_scores:
                if ps.topic_group == topic_group:
                    chunks.append(f'{eid}={ps.score:.3f}')
                    break
        return ', '.join(chunks)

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
        flags: list[str] = []
        if not row.action_match:
            flags.append('Action差分')
        if row.intent_match is False:
            flags.append('意図差分')
        if row.topic_leaked:
            flags.append('感想誤帰属(Leak)')
        if row.recall_at_3 is not None and row.recall_at_3 < 1.0:
            flags.append('検索漏れ')
        status_tag = ' / '.join(flags) if flags else '一致'
        recall_txt = '—' if row.recall_at_3 is None else f'{row.recall_at_3 * 100:.1f}%'
        title_sim_txt = self._title_scores_for_group(row.expected_topic_group)
        exp_title = row.expected_topic_label or row.expected_topic_group
        lines = [
            f'#{row.turn_index:02d} ({row.turn_id}) [{status_tag}]  レイテンシ: {row.latency_ms} ms',
            f'Action   : 正解={row.expected_action} ／ 予測={row.predicted_action}   '
            f'意図: 正解={row.expected_intents} ／ 予測={row.predicted_intents}',
            f'話題     : 正解={row.expected_topic_group} ({exp_title}) ／ 予測={row.topic_id} ({row.topic_label})'
            + (f'   [タイトル類似: {title_sim_txt}]' if title_sim_txt else ''),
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
            self.status.setText(f'評価結果を読み込めません: {exc}')
            return
        self.apply_report(report)
        self.status.setText(f'評価結果を読み込みました：{Path(path).name}')

    def _save_report_dialog(self) -> None:
        if self.report is None:
            return
        default_dir = self.repo_root / 'artifacts' / 'eval' / 'dialogue'
        default_dir.mkdir(parents=True, exist_ok=True)
        default_name = f'{self.report.analyzer}-{datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")}.json'
        path, _ = QFileDialog.getSaveFileName(
            self,
            '中段アナライザ評価結果を保存',
            str(default_dir / default_name),
            'JSON (*.json)',
        )
        if not path:
            return
        try:
            save_dialogue_report(Path(path), self.report)
        except OSError as exc:
            self.status.setText(f'保存に失敗しました: {exc}')
            return
        self.status.setText(f'保存しました：{Path(path).name}')

    # --- Report dashboard (JSON auto-load + matplotlib charts + table) ---

    def refresh_report_dashboard(self) -> None:
        try:
            self._score_records = load_all_dialogue_scores(self.results_dir)
        except (ValueError, OSError):
            self._score_records = []

        prev_sess = self.session_filter_combo.currentData() or ''
        prev_sit = self.situation_filter_combo.currentData() or ''
        prev_metric = self.title_metric_combo.currentData() or ''

        sessions = sorted({
            f'{r.dataset.workspace}/{r.dataset.session_id}' if r.dataset.workspace else r.dataset.session_id
            for r in self._score_records
        })
        situations = sorted({r.dataset.situation or 'unspecified' for r in self._score_records})
        title_metrics = sorted({eid for r in self._score_records for eid in r.summary.title_similarity})

        self.session_filter_combo.blockSignals(True)
        self.session_filter_combo.clear()
        self.session_filter_combo.addItem('全セッション', '')
        for sess in sessions:
            self.session_filter_combo.addItem(sess, sess)
        self.session_filter_combo.setCurrentIndex(max(0, self.session_filter_combo.findData(prev_sess)))
        self.session_filter_combo.blockSignals(False)

        self.situation_filter_combo.blockSignals(True)
        self.situation_filter_combo.clear()
        self.situation_filter_combo.addItem('全シチュエーション', '')
        for sit in situations:
            self.situation_filter_combo.addItem(sit, sit)
        self.situation_filter_combo.setCurrentIndex(max(0, self.situation_filter_combo.findData(prev_sit)))
        self.situation_filter_combo.blockSignals(False)

        self.title_metric_combo.blockSignals(True)
        self.title_metric_combo.clear()
        self.title_metric_combo.addItem('自動 (Embedding優先)', '')
        for mid in title_metrics:
            self.title_metric_combo.addItem(mid, mid)
        self.title_metric_combo.setCurrentIndex(max(0, self.title_metric_combo.findData(prev_metric)))
        self.title_metric_combo.blockSignals(False)

        self._render_report_widgets()

    def _render_report_widgets(self) -> None:
        sess = self.session_filter_combo.currentData() or ''
        sit = self.situation_filter_combo.currentData() or ''
        metric = self.title_metric_combo.currentData() or ''
        common_only = self.common_only_check.isChecked()
        self._leaderboard_rows = self.chart_canvas.update_records(
            self._score_records,
            session_filter=sess,
            situation_filter=sit,
            common_sessions_only=common_only,
            title_metric=metric,
        )
        self._populate_leaderboard_table(self._leaderboard_rows, title_metric=metric)
        self._update_controls()

    def _populate_leaderboard_table(self, rows: list[DialogueLeaderboardRow], *, title_metric: str = '') -> None:
        self.leaderboard_table.setRowCount(len(rows))
        for idx, row in enumerate(rows):
            if title_metric:
                val = row.avg_title_similarity.get(title_metric)
                title_str = '—' if val is None else f'{val:.1%}'
            else:
                primary = primary_title_similarity_score(row.avg_title_similarity)
                title_str = '—' if primary is None else f'{primary[1]:.1%} ({primary[0]})'
            values = [
                str(idx + 1),
                row.system.analyzer,
                row.system.model or '—',
                f'{row.session_count}/{row.total_sessions}',
                f'{row.avg_action_exact_match:.1%}',
                f'{row.avg_trigger_f1:.1%}',
                f'{row.avg_intent_exact_match:.1%}',
                f'{row.avg_live_recall_at_3:.1%}',
                f'{row.avg_topic_bcubed_f1:.1%}',
                f'{row.avg_topic_boundary_f1:.1%}',
                str(row.total_topic_leak_count),
                title_str,
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                if col >= 3:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.leaderboard_table.setItem(idx, col, item)

    def _save_chart_png(self) -> None:
        default_dir = self.repo_root / 'artifacts' / 'eval' / 'dialogue'
        default_dir.mkdir(parents=True, exist_ok=True)
        selected, _ = QFileDialog.getSaveFileName(
            self,
            '中段アナライザ比較グラフを PNG 保存',
            str(default_dir / 'dialogue_leaderboard.png'),
            'PNG (*.png)',
        )
        if not selected:
            return
        try:
            saved = self.chart_canvas.export_png(Path(selected))
            self.status.setText(f'グラフを保存しました: {saved.name}')
        except OSError as exc:
            self.status.setText(f'グラフ保存に失敗しました: {exc}')

    def _copy_report_markdown(self) -> None:
        sess = self.session_filter_combo.currentData() or ''
        sit = self.situation_filter_combo.currentData() or ''
        filtered = filter_dialogue_records(self._score_records, session_filter=sess, situation_filter=sit)
        md = format_dialogue_leaderboard_markdown(filtered, common_sessions_only=self.common_only_check.isChecked())
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(md)
        self.status.setText('中段アナライザ リーダーボードの Markdown をコピーしました。')
