"""GUI benchmark runner and RunReport viewer/comparator sharing the headless eval engine."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .analyzers import DEFAULT_ANALYZER, get_analyzer_spec, list_analyzers
from .answer_charts import AnswerChartCanvas, save_answer_leaderboard_chart
from .answer_results import (
    DEFAULT_ANSWER_RESULTS_DIR,
    AnswerLeaderboardRow,
    build_answer_leaderboard,
    format_answer_leaderboard_markdown,
    load_all_answer_scores,
    upsert_answer_score,
)
from .answer_view import AnswerViewHost
from .core import Cutoff, Proposal, Speaker, Utterance
from .eval_engine import (
    CaseResult,
    DiffReport,
    RunReport,
    compare_reports,
    format_markdown,
    load_report,
    load_suite,
    run_suite,
    save_report,
)
from .generation import routed_model
from .responders import DEFAULT_RESPONDER


class EvalWorker(QThread):
    progress = Signal(int, int, str)
    completed = Signal(object, str)

    def __init__(self, suite_path: Path, stage: str, repo_root: Path, llm_config,
                 groups: set[str] | None, analyzer_name: str, responder_name: str, model_factory, parent=None, *,
                 avoid_repetition: bool = True):
        super().__init__(parent)
        self.suite_path = suite_path
        self.stage = stage
        self.repo_root = repo_root
        self.llm_config = llm_config
        self.groups = groups
        self.analyzer_name = analyzer_name
        self.responder_name = responder_name
        self.model_factory = model_factory
        self.avoid_repetition = avoid_repetition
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
            report = await run_suite(
                self.suite_path,
                stage=self.stage,
                repo_root=self.repo_root,
                llm_config=self.llm_config,
                groups=self.groups,
                analyzer_name=self.analyzer_name,
                responder_name=self.responder_name,
                avoid_repetition=self.avoid_repetition,
                model_factory=self.model_factory,
                on_progress=lambda done, total, res: self.progress.emit(done, total, res.case_id),
            )
            self.completed.emit(report, '')
        except asyncio.CancelledError:
            self.completed.emit(None, '評価を中断しました。')
        except Exception as exc:
            self.completed.emit(None, str(exc) or '評価の実行に失敗しました。')

    def run(self):
        try:
            asyncio.run(self._run())
        finally:
            self._task = self._loop = None


class EvalBenchmarkPage(QWidget):
    busy_changed = Signal()
    analyzer_changed = Signal(str)

    def __init__(
        self,
        llm_config,
        *,
        repo_root: Path,
        model_factory=routed_model,
        results_dir: Path | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.llm_config = llm_config
        self.repo_root = repo_root
        self.model_factory = model_factory
        self.results_dir = results_dir if results_dir is not None else (repo_root / DEFAULT_ANSWER_RESULTS_DIR)
        self.worker: EvalWorker | None = None
        self.suite_path = repo_root / 'eval' / 'suites' / 'default.json'
        self.report: RunReport | None = None
        self.baseline: RunReport | None = None
        self.diff: DiffReport | None = None
        self._case_map: dict[str, CaseResult] = {}
        self._base_map: dict[str, CaseResult] = {}
        self._leaderboard_rows: list[AnswerLeaderboardRow] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)

        self.main_tabs = QTabWidget()
        root.addWidget(self.main_tabs, 1)

        # --- Tab 1: Case evaluation & cue_card inspection ---
        eval_tab = QWidget()
        eval_layout = QVBoxLayout(eval_tab)
        eval_layout.setContentsMargins(6, 8, 6, 6)
        eval_layout.setSpacing(10)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.suite_label = QLabel()
        self.suite_label.setTextFormat(Qt.TextFormat.PlainText)
        self.pick_suite = QPushButton('スイート選択')
        self.pick_suite.clicked.connect(self._choose_suite)
        self.group_combo = QComboBox()
        self.group_combo.setAccessibleName('評価グループ')
        self.stage_combo = QComboBox()
        self.stage_combo.setAccessibleName('評価ステージ')
        self.stage_combo.addItem('検索のみ (LLMなし)', 'retrieval')
        self.stage_combo.addItem('種別判定のみ (高速)', 'intent')
        self.stage_combo.addItem('回答案のみ (Stage 4 単体)', 'answer')
        self.stage_combo.addItem('通し E2E (回答生成)', 'e2e')
        self.analyzer_combo = QComboBox()
        self.analyzer_combo.setAccessibleName('中段アナライザ')
        self.analyzer_combo.currentIndexChanged.connect(self._on_analyzer_changed)
        self.avoid_repetition = QCheckBox('既出重複防止')
        self.avoid_repetition.setChecked(True)
        self.avoid_repetition.setToolTip('answer/E2E 実行時に既出の spoken_points を回答生成プロンプトへ渡して重複を抑えます')
        self.run_button = QPushButton('評価を実行')
        self.run_button.setProperty('primary', True)
        self.run_button.clicked.connect(self.start_run)
        self.stop_button = QPushButton('中断')
        self.stop_button.clicked.connect(self.stop_worker)
        self.open_report_btn = QPushButton('結果JSONを開く')
        self.open_report_btn.clicked.connect(self._open_report_dialog)
        self.compare_btn = QPushButton('ベースラインと比較')
        self.compare_btn.clicked.connect(self._open_baseline_dialog)
        self.clear_compare_btn = QPushButton('比較解除')
        self.clear_compare_btn.clicked.connect(self.clear_baseline)

        for widget in (self.suite_label, self.pick_suite, self.group_combo, self.stage_combo,
                       self.analyzer_combo, self.avoid_repetition,
                       self.run_button, self.stop_button,
                       self.open_report_btn, self.compare_btn, self.clear_compare_btn):
            top.addWidget(widget)
        top.addStretch()
        eval_layout.addLayout(top)

        status_row = QHBoxLayout()
        self.status = QLabel('スイートを選んで評価を実行するか、CLI の結果 JSON を開いてください。')
        self.status.setObjectName('status')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.filter_combo = QComboBox()
        self.filter_combo.setAccessibleName('ケース絞り込み')
        self.filter_combo.addItem('すべて表示', 'all')
        self.filter_combo.addItem('不一致・失敗・品質警告のみ', 'mismatch')
        self.filter_combo.addItem('比較で変化ありのみ', 'diff')
        self.filter_combo.currentIndexChanged.connect(self._refresh_list)
        status_row.addWidget(self.status, 1)
        status_row.addWidget(self.filter_combo)
        eval_layout.addLayout(status_row)

        self.summary_bar = QLabel('')
        self.summary_bar.setTextFormat(Qt.TextFormat.PlainText)
        self.summary_bar.setWordWrap(True)
        eval_layout.addWidget(self.summary_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.case_list = QListWidget()
        self.case_list.currentRowChanged.connect(self._show_selected_case)
        splitter.addWidget(self.case_list)

        right_tabs = QTabWidget()
        detail_tab = QWidget()
        detail_layout = QVBoxLayout(detail_tab)
        detail_layout.setContentsMargins(8, 8, 8, 8)
        self.case_meta = QPlainTextEdit()
        self.case_meta.setReadOnly(True)
        self.case_meta.setMaximumHeight(220)
        detail_layout.addWidget(self.case_meta)

        answers_split = QSplitter(Qt.Orientation.Horizontal)
        cur_box = QGroupBox()
        cur_layout = QVBoxLayout(cur_box)
        cur_layout.setContentsMargins(10, 8, 10, 8)
        cur_layout.setSpacing(6)
        cur_head = QLabel('現在の回答案')
        cur_head.setTextFormat(Qt.TextFormat.PlainText)
        cur_head.setStyleSheet('font-weight: bold; color: #c5ccd6;')
        cur_layout.addWidget(cur_head)
        self.answer_view = AnswerViewHost()
        cur_layout.addWidget(self.answer_view, 1)
        answers_split.addWidget(cur_box)

        self.base_box = QGroupBox()
        base_layout = QVBoxLayout(self.base_box)
        base_layout.setContentsMargins(10, 8, 10, 8)
        base_layout.setSpacing(6)
        base_head = QLabel('ベースラインの回答案')
        base_head.setTextFormat(Qt.TextFormat.PlainText)
        base_head.setStyleSheet('font-weight: bold; color: #c5ccd6;')
        base_layout.addWidget(base_head)
        self.base_answer_view = AnswerViewHost()
        base_layout.addWidget(self.base_answer_view, 1)
        answers_split.addWidget(self.base_box)
        self.base_box.hide()
        detail_layout.addWidget(answers_split, 1)

        right_tabs.addTab(detail_tab, 'ケース詳細・目視レビュー')

        self.report_md = QPlainTextEdit()
        self.report_md.setReadOnly(True)
        right_tabs.addTab(self.report_md, '集計・F1・混同行列')

        splitter.addWidget(right_tabs)
        splitter.setSizes([420, 760])
        eval_layout.addWidget(splitter, 1)

        self.main_tabs.addTab(eval_tab, 'ケース評価・カンペ確認')

        # --- Tab 2: Stage 4 Leaderboard Report (auto-loaded from eval/results/answer/*.json) ---
        report_tab = QWidget()
        rep_layout = QVBoxLayout(report_tab)
        rep_layout.setContentsMargins(6, 8, 6, 6)
        rep_layout.setSpacing(8)

        rep_bar = QHBoxLayout()
        rep_bar.setSpacing(8)
        self.report_stage_filter = QComboBox()
        self.report_stage_filter.addItem('ステージ: すべて', None)
        self.report_stage_filter.addItem('Stage 4 単体 (answer)', 'answer')
        self.report_stage_filter.addItem('通し E2E (e2e)', 'e2e')
        self.report_stage_filter.currentIndexChanged.connect(self.refresh_report_tab)
        self.report_reload_btn = QPushButton('再読込')
        self.report_reload_btn.clicked.connect(self.refresh_report_tab)
        self.report_save_png_btn = QPushButton('PNG保存')
        self.report_save_png_btn.clicked.connect(self._save_report_png)
        self.report_copy_md_btn = QPushButton('Markdownコピー')
        self.report_copy_md_btn.clicked.connect(self._copy_report_md)
        self.report_status = QLabel('')
        self.report_status.setTextFormat(Qt.TextFormat.PlainText)
        self.report_status.setStyleSheet('color: #95a2b3; font-size: 12px;')
        for w in (self.report_stage_filter, self.report_reload_btn, self.report_save_png_btn, self.report_copy_md_btn):
            rep_bar.addWidget(w)
        rep_bar.addWidget(self.report_status, 1)
        rep_layout.addLayout(rep_bar)

        rep_split = QSplitter(Qt.Orientation.Vertical)
        self.chart_canvas = AnswerChartCanvas()
        rep_split.addWidget(self.chart_canvas)

        self.report_table = QTableWidget(0, 11)
        self.report_table.setStyleSheet(
            'QTableWidget { background: #151a21; color: #e6ebf2; gridline-color: #2c3543; border: 1px solid #2c3543; border-radius: 6px; }'
            'QTableWidget::item:selected { background: #31316b; color: #ffffff; }'
            'QHeaderView::section { background: #1d242e; color: #c5ccd6; padding: 6px; border: 0; border-bottom: 1px solid #343f50; font-weight: bold; }'
        )
        self.report_table.setHorizontalHeaderLabels([
            '#', 'システム', 'Stage', '件数', '構造', '一瞥', '注意', 'ID清潔', '根拠外', '警告', '初速p50 / 完了p50',
        ])
        self.report_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.report_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.report_table.verticalHeader().setVisible(False)
        hdr = self.report_table.horizontalHeader()
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col in (0, 2, 3, 4, 5, 6, 7, 8, 9, 10):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        rep_split.addWidget(self.report_table)
        rep_split.setSizes([460, 220])
        rep_layout.addWidget(rep_split, 1)

        self.main_tabs.addTab(report_tab, 'レポート')

        self._load_suite_metadata(self.suite_path)
        self.refresh_analyzers()
        self.refresh_report_tab()
        self._update_controls()

    def refresh_analyzers(self, selected: str | None = None):
        current = selected or self.analyzer_combo.currentData() or DEFAULT_ANALYZER
        self.analyzer_combo.blockSignals(True)
        try:
            self.analyzer_combo.clear()
            for spec in list_analyzers():
                self.analyzer_combo.addItem(spec.label, spec.id)
                self.analyzer_combo.setItemData(
                    self.analyzer_combo.count() - 1,
                    spec.description,
                    Qt.ItemDataRole.ToolTipRole,
                )
            idx = self.analyzer_combo.findData(current)
            self.analyzer_combo.setCurrentIndex(max(0, idx))
        finally:
            self.analyzer_combo.blockSignals(False)

    def set_analyzer(self, name: str):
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

    def _on_analyzer_changed(self):
        name = self.analyzer_combo.currentData()
        if name:
            self.analyzer_changed.emit(name)

    def _load_suite_metadata(self, path: Path):
        self.suite_path = path
        self.group_combo.clear()
        self.group_combo.addItem('全グループ', None)
        if not path.is_file():
            self.suite_label.setText(f'スイート未検出: {path.name}')
            return
        try:
            suite = load_suite(path)
        except (ValueError, OSError) as exc:
            self.suite_label.setText(f'スイート読込エラー: {path.name}')
            self.status.setText(str(exc))
            return
        self.suite_label.setText(f'スイート: {suite.name}')
        for entry in suite.workspaces:
            self.group_combo.addItem(f'{entry.id} (通し面接)', entry.id)
        for entry in suite.single_turn:
            self.group_combo.addItem(f'{entry.id} (単発)', entry.id)

    def _choose_suite(self):
        start_dir = str(self.repo_root / 'eval' / 'suites')
        selected, _ = QFileDialog.getOpenFileName(self, '評価スイートを選択', start_dir, 'JSON (*.json)')
        if selected:
            self._load_suite_metadata(Path(selected))

    def _update_controls(self):
        running = self.worker is not None
        self.run_button.setEnabled(not running and self.suite_path.is_file())
        self.stop_button.setEnabled(running)
        self.pick_suite.setEnabled(not running)
        self.group_combo.setEnabled(not running)
        self.stage_combo.setEnabled(not running)
        self.analyzer_combo.setEnabled(not running)
        self.avoid_repetition.setEnabled(not running)
        self.open_report_btn.setEnabled(not running)
        self.compare_btn.setEnabled(not running and self.report is not None)
        self.clear_compare_btn.setVisible(self.baseline is not None)
        self.clear_compare_btn.setEnabled(not running)

    def start_run(self):
        if self.worker is not None:
            return
        stage = self.stage_combo.currentData()
        group = self.group_combo.currentData()
        groups = {group} if group else None
        analyzer_name = self.analyzer_combo.currentData() or DEFAULT_ANALYZER
        responder_name = DEFAULT_RESPONDER
        config = None
        needs_llm = stage in ('answer', 'e2e')
        if stage == 'intent':
            try:
                needs_llm = get_analyzer_spec(analyzer_name).requires_llm
            except ValueError as exc:
                self.status.setText(str(exc))
                return
        if needs_llm:
            try:
                config = self.llm_config()
            except ValueError as exc:
                self.status.setText(str(exc))
                return
        self.worker = EvalWorker(
            self.suite_path, stage, self.repo_root, config, groups,
            analyzer_name, responder_name, self.model_factory, self,
            avoid_repetition=self.avoid_repetition.isChecked(),
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.completed.connect(self._on_completed)
        self.worker.finished.connect(self._on_finished)
        self.status.setText(f'評価を実行中 ({stage})…')
        self._update_controls()
        self.busy_changed.emit()
        self.worker.start()

    def stop_worker(self):
        if self.worker is not None:
            self.worker.cancel()
            self.worker.wait()

    def _on_progress(self, done: int, total: int, case_id: str):
        self.status.setText(f'実行中：{done} / {total}（{case_id}）')

    def _on_completed(self, report: RunReport | None, error: str):
        if error or report is None:
            self.status.setText(error or '評価に失敗しました。')
            return
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        tag = (report.model or 'offline').replace('/', '_').replace(':', '_')
        out_path = self.repo_root / 'artifacts' / 'eval' / 'runs' / f'{stamp}-{report.suite}-{report.stage}-{tag}.json'
        try:
            save_report(report, out_path)
            saved_msg = f'（保存: {out_path.name}）'
        except OSError:
            saved_msg = '（保存失敗）'
        if report.stage in ('answer', 'e2e'):
            try:
                upsert_answer_score(report, self.results_dir, runner='gui')
                self.refresh_report_tab()
            except (OSError, ValueError):
                pass
        self.load_run_report(report)
        self.status.setText(f'評価完了：{report.summary.total}件（失敗 {report.summary.failed}件）{saved_msg}')

    def _on_finished(self):
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.deleteLater()
        self._update_controls()
        self.busy_changed.emit()

    def _open_report_dialog(self):
        start_dir = str(self.repo_root / 'artifacts' / 'eval' / 'runs')
        selected, _ = QFileDialog.getOpenFileName(self, '評価結果 JSON を開く', start_dir, 'JSON (*.json)')
        if not selected:
            return
        try:
            report = load_report(Path(selected))
        except (ValueError, OSError) as exc:
            self.status.setText(f'結果ファイルを読み込めません: {exc}')
            return
        self.load_run_report(report)
        self.status.setText(f'読込完了: {Path(selected).name}')

    def _open_baseline_dialog(self):
        start_dir = str(self.repo_root / 'artifacts' / 'eval' / 'runs')
        selected, _ = QFileDialog.getOpenFileName(self, '比較用ベースライン JSON を選択', start_dir, 'JSON (*.json)')
        if not selected:
            return
        try:
            self.set_baseline(load_report(Path(selected)))
        except (ValueError, OSError) as exc:
            self.status.setText(f'ベースラインを読み込めません: {exc}')

    def load_run_report(self, report: RunReport):
        self.report = report
        self._case_map = {c.case_id: c for c in report.cases}
        self._recompute_diff()
        self._refresh_summary()
        self._refresh_list()
        self._update_controls()

    def set_baseline(self, baseline: RunReport):
        self.baseline = baseline
        self._base_map = {c.case_id: c for c in baseline.cases}
        self._recompute_diff()
        self._refresh_summary()
        self._refresh_list()
        self._update_controls()

    def clear_baseline(self):
        self.baseline = None
        self._base_map = {}
        self.diff = None
        self._refresh_summary()
        self._refresh_list()
        self._update_controls()

    def _recompute_diff(self):
        self.diff = compare_reports(self.baseline, self.report) if (self.baseline and self.report) else None

    @staticmethod
    def _pct(value: float | None) -> str:
        return '—' if value is None else f'{value:.1%}'

    def _refresh_summary(self):
        if self.report is None:
            self.summary_bar.setText('')
            self.report_md.clear()
            return
        s = self.report.summary
        parts = [
            f'ステージ: {self.report.stage}',
            f'アナライザ: {self.report.classifier or "—"}',
            f'種別一致: {self._pct(s.intent_exact_match)}',
            f'Recall@3: {self._pct(s.recall_at_3)}',
            f'不要検索: {s.unexpected_retrieval}/{s.no_retrieval_count}',
        ]
        if s.cue_card_count > 0:
            parts.extend([
                f'構造遵守: {self._pct(s.cue_card_structure_rate)}',
                f'一瞥合格: {self._pct(s.cue_card_glanceable_rate)}',
                f'注意カバー: {self._pct(s.caution_coverage_rate)}',
                f'ID清潔: {self._pct(s.citation_clean_rate)}',
                f'根拠外数値: {self._pct(s.ungrounded_number_rate)}',
            ])
        if s.first_sentence_p50_ms is not None:
            parts.append(f'初速p50: {s.first_sentence_p50_ms:.0f}ms')
        parts.append(f'失敗: {s.failed}/{s.total}')
        if self.diff is not None:
            parts.append(f'比較: 改善 {len(self.diff.improved)} / 悪化 {len(self.diff.regressed)} / 変化 {len(self.diff.changed)}')
        self.summary_bar.setText('   '.join(parts))
        self.report_md.setPlainText(format_markdown(self.report, diff=self.diff))

    def _case_diff_tag(self, case_id: str) -> str:
        if self.diff is None:
            return ''
        if any(d.case_id == case_id for d in self.diff.improved):
            return '[+改善]'
        if any(d.case_id == case_id for d in self.diff.regressed):
            return '[-悪化]'
        if any(d.case_id == case_id for d in self.diff.changed):
            return '[~変化]'
        return ''

    def _refresh_list(self):
        self.case_list.clear()
        if self.report is None:
            self._show_selected_case(-1)
            return
        mode = self.filter_combo.currentData()
        for row in self.report.cases:
            has_quality_warn = bool(row.cue_card is not None and row.cue_card.has_warning)
            is_mismatch = bool(
                row.error or row.intent_exact is False
                or (row.recall_at_3 is not None and row.recall_at_3 < 1.0)
                or row.unexpected_retrieval
                or has_quality_warn
            )
            diff_tag = self._case_diff_tag(row.case_id)
            if mode == 'mismatch' and not is_mismatch:
                continue
            if mode == 'diff' and not diff_tag:
                continue
            badge = '[ERR]' if row.error else ('[NG]' if (row.intent_exact is False or (row.recall_at_3 is not None and row.recall_at_3 < 1.0) or row.unexpected_retrieval) else ('[WARN]' if has_quality_warn else '[OK]'))
            prefix = f'{badge}{diff_tag} ' if diff_tag else f'{badge} '
            q_short = row.question[:42] + ('…' if len(row.question) > 42 else '')
            item = QListWidgetItem(f'{prefix}{row.case_id} | {q_short}')
            item.setData(Qt.ItemDataRole.UserRole, row.case_id)
            self.case_list.addItem(item)
        if self.case_list.count() > 0:
            self.case_list.setCurrentRow(0)
        else:
            self._show_selected_case(-1)

    @staticmethod
    def _fmt_records(ids: list[str] | None, titles: dict[str, str]) -> str:
        if ids is None:
            return '未計測'
        if not ids:
            return 'なし'
        return '、'.join(f'{titles[rid]} [{rid}]' if rid in titles else rid for rid in ids)

    def _show_selected_case(self, row_index: int):
        if row_index < 0 or self.report is None:
            self.case_meta.clear()
            self.answer_view.clear()
            self.base_answer_view.clear()
            self.base_box.hide()
            return
        item = self.case_list.item(row_index)
        case_id = item.data(Qt.ItemDataRole.UserRole)
        res = self._case_map[case_id]
        base = self._base_map.get(case_id)

        meta_lines = [
            f'ケース: {res.case_id}（{res.group}）',
            f'質問: {res.question}',
            f'正解意図: {res.gold_intents}  ／  予測意図: {res.predicted_intents or ["(未実行)"]}',
        ]
        if base is not None:
            meta_lines.append(f'比較元予測意図: {base.predicted_intents or ["(未実行)"]}')
        if res.gold_record_ids is not None or res.ranked_record_ids is not None:
            meta_lines.append(f'正解レコード: {self._fmt_records(res.gold_record_ids, res.record_titles)}')
            meta_lines.append(f'検索上位3件: {self._fmt_records(res.ranked_record_ids, res.record_titles)}')
            meta_lines.append(f'固定注入: {self._fmt_records(res.fixed_record_ids, res.record_titles)}')
            meta_lines.append(f'引用: {self._fmt_records(res.cited_record_ids, res.record_titles)}')
            meta_lines.append(
                f'Recall@3: {self._pct(res.recall_at_3)}  ／  Precision@3: {self._pct(res.precision_at_3)}'
                + (f'  ／  不要検索: {res.unexpected_retrieval}' if res.unexpected_retrieval is not None else '')
            )
        if res.cue_card is not None and res.cue_card.applicable:
            cc = res.cue_card
            overlap = '—' if cc.spoken_overlap_ratio is None else f'{cc.spoken_overlap_ratio:.0%}'
            meta_lines.append(
                f'カンペ品質: 構造={"OK" if cc.structure_ok else "NG"} / 一瞥={"OK" if cc.glanceable_ok else "NG"} / '
                f'一言={cc.hook_chars}字 / 順={cc.step_count}件(最大{cc.max_step_chars}字) / 全体={cc.total_chars}字 / '
                f'ID清潔={"OK" if cc.citation_clean else "NG"} / 既出重複={overlap}'
            )
            if cc.warnings:
                meta_lines.append('品質警告: ' + '； '.join(cc.warnings))
        if res.spoken_points:
            meta_lines.append('既出要点 (spoken_points): ' + ' ／ '.join(res.spoken_points))
        if res.latency_ms is not None:
            first = f' ／ 最初の一文: {res.first_sentence_ms} ms' if res.first_sentence_ms is not None else ''
            meta_lines.append(f'処理時間: {res.latency_ms} ms{first}')
        if res.notes:
            meta_lines.append(f'メモ: {res.notes}')
        if res.error:
            meta_lines.append(f'エラー: {res.error}')
        if res.history:
            meta_lines.append('--- 直前会話（最新4件）---')
            for turn in res.history[-4:]:
                who = '面接官' if turn.speaker == 'i' else '本人'
                meta_lines.append(f'[{who}] {turn.text}')

        self.case_meta.setPlainText('\n'.join(meta_lines))
        dummy_cutoff = Cutoff(1, (Utterance(Speaker.INTERVIEWER, 0, 1, res.question or ' '),), res.question or ' ')
        fmt = self.report.responder or DEFAULT_RESPONDER
        if res.answer:
            self.answer_view.set_proposal(Proposal(dummy_cutoff, res.answer, format_id=fmt))
        else:
            self.answer_view.setPlainText('（このステージでは回答生成なし）')
        if base is not None:
            self.base_box.show()
            base_fmt = self.baseline.responder if self.baseline and self.baseline.responder else fmt
            if base.answer:
                self.base_answer_view.set_proposal(Proposal(dummy_cutoff, base.answer, format_id=base_fmt))
            else:
                self.base_answer_view.setPlainText('（回答なし）')
        else:
            self.base_box.hide()
            self.base_answer_view.clear()

    def refresh_report_tab(self):
        records = load_all_answer_scores(self.results_dir)
        stage_filter = self.report_stage_filter.currentData()
        rows = build_answer_leaderboard(records, stage=stage_filter)
        self._leaderboard_rows = rows
        self.chart_canvas.set_rows(rows)
        self.report_table.setRowCount(len(rows))
        for idx, row in enumerate(rows):
            lat = (
                f'{row.avg_first_sentence_p50_ms:.0f} / {row.avg_latency_p50_ms:.0f} ms'
                if row.avg_first_sentence_p50_ms is not None and row.avg_latency_p50_ms is not None
                else (f'— / {row.avg_latency_p50_ms:.0f} ms' if row.avg_latency_p50_ms is not None else '—')
            )
            vals = [
                f'#{idx + 1}',
                row.label,
                row.stage,
                str(row.total_cases),
                self._pct(row.avg_structure_rate),
                self._pct(row.avg_glanceable_rate),
                self._pct(row.avg_caution_coverage),
                self._pct(row.avg_citation_clean),
                self._pct(row.avg_ungrounded_rate),
                str(row.total_warning_cases),
                lat,
            ]
            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                if col != 1:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.report_table.setItem(idx, col, item)
        self.report_status.setText(f'{len(rows)}システム / {len(records)}スコア読込 ({self.results_dir.name})')

    def _save_report_png(self):
        if not self._leaderboard_rows:
            return
        selected, _ = QFileDialog.getSaveFileName(self, 'レポートチャートをPNG保存', 'stage4_report.png', 'PNG (*.png)')
        if selected:
            save_answer_leaderboard_chart(self._leaderboard_rows, Path(selected))
            self.report_status.setText(f'PNG保存完了: {Path(selected).name}')

    def _copy_report_md(self):
        records = load_all_answer_scores(self.results_dir)
        md = format_answer_leaderboard_markdown(records, stage=self.report_stage_filter.currentData())
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(md)
        self.report_status.setText('リーダーボード Markdown をコピーしました')
