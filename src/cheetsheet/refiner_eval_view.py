"""Developer GUI tab for independent Stage 1.5 TranscriptRefiner evaluation (`文章整形評価`)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from .llm import LLMConfig
from .refiner_charts import RefinerChartsWidget
from .refiner_eval import (
    RefinerEvalReport, evaluate_refiner_on_stt_report, load_refiner_report,
    load_stt_report, save_refiner_report,
)
from .refiner_results import (
    aggregate_refiner_leaderboard, default_results_dir, load_refiner_score_records,
    record_from_report, save_refiner_score_record,
)
from .refiners import DEFAULT_REFINER, list_refiners


def _discover_stt_reports(repo_root: Path) -> list[Path]:
    stt_dir = repo_root / 'artifacts' / 'eval' / 'stt'
    if not stt_dir.is_dir():
        return []
    return sorted(stt_dir.glob('*.json'), key=lambda p: p.stat().st_mtime, reverse=True)


class _RefinerEvalWorker(QThread):
    progress = Signal(int, int, str)
    completed = Signal(object, str)  # (RefinerEvalReport | None, error)

    def __init__(
        self,
        stt_report_path: Path,
        refiner_id: str,
        llm_config: LLMConfig | None,
        workspace_dir: Path | None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.stt_report_path = stt_report_path
        self.refiner_id = refiner_id
        self.llm_config = llm_config
        self.workspace_dir = workspace_dir

    def run(self) -> None:
        try:
            stt_report = load_stt_report(self.stt_report_path)
            ws_dir = self.workspace_dir
            if ws_dir is None and stt_report.workspace_name:
                cand = self.stt_report_path.parents[3] / 'examples' / 'workspaces' / stt_report.workspace_name
                if cand.is_dir():
                    ws_dir = cand
            report = asyncio.run(evaluate_refiner_on_stt_report(
                stt_report,
                refiner_id=self.refiner_id,
                llm_config=self.llm_config,
                workspace_dir=ws_dir,
                on_progress=lambda cur, tot, msg: self.progress.emit(cur, tot, msg),
            ))
            self.completed.emit(report, '')
        except Exception as exc:
            self.completed.emit(None, str(exc) or '文章整形評価の実行に失敗しました。')


class RefinerEvalPage(QWidget):
    """Developer tab for evaluating Stage 1.5 TranscriptRefiners independently."""

    busy_changed = Signal()
    refiner_changed = Signal(str)

    def __init__(
        self,
        repo_root: Path,
        *,
        llm_config_provider: Callable[[], LLMConfig] | None = None,
        workspace_provider: Callable[[], Path | None] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.repo_root = repo_root
        self._llm_config_provider = llm_config_provider
        self._workspace_provider = workspace_provider
        self._worker: _RefinerEvalWorker | None = None
        self._report: RefinerEvalReport | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)

        self.subtabs = QTabWidget()
        root.addWidget(self.subtabs, 1)

        self._build_run_tab()
        self._build_report_tab()

        self.refresh_stt_reports()
        self.refresh_refiners()
        self.refresh_leaderboard()

    def _build_run_tab(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)
        ctrl.addWidget(QLabel('STT 入力:'))
        self.stt_combo = QComboBox()
        self.stt_combo.setMinimumWidth(240)
        ctrl.addWidget(self.stt_combo, 1)

        self.refresh_btn = QPushButton('更新')
        self.refresh_btn.clicked.connect(self.refresh_stt_reports)
        ctrl.addWidget(self.refresh_btn)

        ctrl.addWidget(QLabel('文章整形器:'))
        self.refiner_combo = QComboBox()
        self.refiner_combo.setMinimumWidth(180)
        self.refiner_combo.currentIndexChanged.connect(self._on_refiner_combo_changed)
        ctrl.addWidget(self.refiner_combo)

        self.run_button = QPushButton('文章整形評価を実行')
        self.run_button.setProperty('primary', True)
        self.run_button.clicked.connect(self.run_evaluation)
        ctrl.addWidget(self.run_button)

        self.open_btn = QPushButton('開く…')
        self.open_btn.clicked.connect(self._open_report)
        ctrl.addWidget(self.open_btn)

        self.save_btn = QPushButton('保存…')
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self._save_report)
        ctrl.addWidget(self.save_btn)
        layout.addLayout(ctrl)

        meta_row = QHBoxLayout()
        self.status_label = QLabel('STT 評価レポート（bench-*.json）と文章整形器を選んで実行してください。')
        self.status_label.setProperty('muted', True)
        meta_row.addWidget(self.status_label, 1)

        self.filter_combo = QComboBox()
        self.filter_combo.addItem('全ターン表示', 'all')
        self.filter_combo.addItem('整形・変化ありのみ', 'changed')
        self.filter_combo.addItem('問題フラグありのみ', 'issues')
        self.filter_combo.currentIndexChanged.connect(self._refresh_table)
        meta_row.addWidget(self.filter_combo)
        layout.addLayout(meta_row)

        self.kpi_label = QLabel('')
        self.kpi_label.setStyleSheet(
            'background: #191e24; border: 1px solid #343d48; border-radius: 6px; padding: 8px 12px;'
        )
        self.kpi_label.setWordWrap(True)
        self.kpi_label.setVisible(False)
        layout.addWidget(self.kpi_label)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels([
            'Turn', '話者', '生 STT チャンク', '整形後 SpeechUnit (吹き出し)', '正解データ (timeline)', 'CER (前→後)', '状態',
        ])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setWordWrap(True)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table, 1)

        self.subtabs.addTab(page, '実行・3カラム比較')

    def _build_report_tab(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        bar = QHBoxLayout()
        bar.addWidget(QLabel('eval/results/refiner/ リーダーボード & 2×2 比較グラフ'))
        bar.addStretch()
        reload_btn = QPushButton('スコア再読み込み')
        reload_btn.clicked.connect(self.refresh_leaderboard)
        bar.addWidget(reload_btn)
        layout.addLayout(bar)

        self.charts = RefinerChartsWidget()
        layout.addWidget(self.charts, 3)

        self.board_table = QTableWidget(0, 11)
        self.board_table.setHorizontalHeaderLabels([
            'Refiner', 'Model', 'Raw CER', 'Refined CER', 'ΔCER',
            '固有名詞 (前→後)', '分断率 (前→後)', 'Boundary F1', 'OverMerge', 'FabWarn', 'p50 / p95 ms',
        ])
        self.board_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.board_table.horizontalHeader().setStretchLastSection(True)
        self.board_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.board_table, 2)

        self.subtabs.addTab(page, 'レポート・グラフ')

    def refresh_stt_reports(self) -> None:
        current = self.stt_combo.currentData()
        self.stt_combo.clear()
        for path in _discover_stt_reports(self.repo_root):
            self.stt_combo.addItem(path.name, str(path))
        if current:
            idx = self.stt_combo.findData(current)
            if idx >= 0:
                self.stt_combo.setCurrentIndex(idx)

    def refresh_refiners(self, selected: str | None = None) -> None:
        target = selected or self.refiner_combo.currentData() or DEFAULT_REFINER
        self.refiner_combo.clear()
        for spec in list_refiners():
            self.refiner_combo.addItem(spec.id, spec.id)
            self.refiner_combo.setItemData(
                self.refiner_combo.count() - 1,
                spec.description,
                Qt.ItemDataRole.ToolTipRole,
            )
        idx = self.refiner_combo.findData(target)
        self.refiner_combo.setCurrentIndex(max(0, idx))

    @property
    def worker(self) -> _RefinerEvalWorker | None:
        return self._worker

    def stop_worker(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.requestInterruption()
            self._worker.wait(2000)

    def _on_refiner_combo_changed(self) -> None:
        rid = self.refiner_combo.currentData()
        if rid:
            self.refiner_changed.emit(rid)

    def set_refiner(self, refiner_id: str) -> None:
        idx = self.refiner_combo.findData(refiner_id)
        if idx >= 0 and self.refiner_combo.currentIndex() != idx:
            self.refiner_combo.blockSignals(True)
            try:
                self.refiner_combo.setCurrentIndex(idx)
            finally:
                self.refiner_combo.blockSignals(False)

    def run_evaluation(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        stt_path_str = self.stt_combo.currentData()
        if not stt_path_str:
            self.status_label.setText('STT 評価レポートが見つかりません。先に STT 評価を実行してください。')
            return
        refiner_id = self.refiner_combo.currentData() or DEFAULT_REFINER
        llm_cfg = self._llm_config_provider() if self._llm_config_provider is not None else None
        ws_dir = self._workspace_provider() if self._workspace_provider is not None else None

        self.run_button.setEnabled(False)
        self.status_label.setText(f'文章整形評価を実行中 ({refiner_id})…')
        self._worker = _RefinerEvalWorker(Path(stt_path_str), refiner_id, llm_cfg, ws_dir, self)
        self._worker.progress.connect(lambda cur, tot, msg: self.status_label.setText(f'実行中: {msg}'))
        self._worker.completed.connect(self._on_completed)
        self.busy_changed.emit()
        self._worker.start()

    def _on_completed(self, report: RefinerEvalReport | None, error: str) -> None:
        self.run_button.setEnabled(True)
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        self.busy_changed.emit()
        if report is None:
            self.status_label.setText(error or '文章整形評価に失敗しました。')
            return
        self.load_report(report)
        try:
            rec = record_from_report(report, repo_root=self.repo_root)
            saved = save_refiner_score_record(rec, default_results_dir(self.repo_root))
            self.refresh_leaderboard()
            self.status_label.setText(
                f'評価完了 ({report.refiner_id}): CER {report.summary.raw_cer:.1%} → {report.summary.refined_cer:.1%} '
                f'/ 固有名詞 {report.summary.raw_proper_noun_recall:.1%} → {report.summary.refined_proper_noun_recall:.1%} '
                f'（保存: {saved.name}）'
            )
        except OSError:
            self.status_label.setText(f'評価完了 ({report.refiner_id})')

    def load_report(self, report: RefinerEvalReport) -> None:
        self._report = report
        self.save_btn.setEnabled(True)
        s = report.summary
        self.kpi_label.setText(
            f'<b>{report.refiner_id}</b> ({report.model or "0ms"}) ｜ '
            f'CER: {s.raw_cer:.1%} → <b>{s.refined_cer:.1%}</b> ({s.cer_delta:+.1%}) ｜ '
            f'固有名詞: {s.raw_proper_noun_recall:.1%} → <b>{s.refined_proper_noun_recall:.1%}</b> ｜ '
            f'数値: {s.refined_numeric_recall:.1%} ｜ '
            f'分断率: {s.raw_fragmentation:.2f}x → <b>{s.refined_fragmentation:.2f}x</b> ｜ '
            f'Boundary F1: <b>{s.boundary_f1:.1%}</b> ｜ '
            f'OverMerge: {s.over_merge_count} / FabWarn: {s.fabrication_warning_count} ｜ '
            f'p50/p95: {s.latency_p50_ms:.0f} / {s.latency_p95_ms:.0f} ms'
        )
        self.kpi_label.setVisible(True)
        self._refresh_table()

    def _refresh_table(self) -> None:
        self.table.setRowCount(0)
        if self._report is None:
            return
        mode = self.filter_combo.currentData()
        rows = self._report.rows
        if mode == 'changed':
            rows = [r for r in rows if r.flags or r.raw_chunks != r.refined_units]
        elif mode == 'issues':
            rows = [r for r in rows if any(f in r.flags for f in ('over_merged', 'fabrication_warning', 'cer_worsened'))]

        self.table.setRowCount(len(rows))
        for row_idx, r in enumerate(rows):
            raw_txt = '\n---\n'.join(r.raw_chunks) if r.raw_chunks else '(なし)'
            ref_txt = '\n---\n'.join(r.refined_units) if r.refined_units else '(なし)'
            spk_label = '面接官' if r.speaker == 'i' else '応募者'
            cer_txt = f'{r.raw_cer:.1%} → {r.refined_cer:.1%}'
            flags_txt = ', '.join(r.flags) if r.flags else '—'

            items = [
                QTableWidgetItem(r.turn_id),
                QTableWidgetItem(spk_label),
                QTableWidgetItem(raw_txt),
                QTableWidgetItem(ref_txt),
                QTableWidgetItem(r.gold_text),
                QTableWidgetItem(cer_txt),
                QTableWidgetItem(flags_txt),
            ]
            bg: QColor | None = None
            if any(f in r.flags for f in ('fabrication_warning', 'over_merged', 'cer_worsened')):
                bg = QColor('#3a232b')
            elif any(f in r.flags for f in ('typo_fixed', 'merged')):
                bg = QColor('#1f332c')

            for col, item in enumerate(items):
                if bg is not None:
                    item.setBackground(bg)
                self.table.setItem(row_idx, col, item)
        self.table.resizeRowsToContents()

    def refresh_leaderboard(self) -> None:
        records = load_refiner_score_records(default_results_dir(self.repo_root))
        self.charts.set_records(records)
        rows = aggregate_refiner_leaderboard(records)
        self.board_table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            vals = [
                r.system.refiner_id,
                r.system.model or '—',
                f'{r.raw_cer:.1%}',
                f'{r.refined_cer:.1%}',
                f'{r.cer_delta:+.1%}',
                f'{r.raw_proper_noun_recall:.1%} → {r.refined_proper_noun_recall:.1%}',
                f'{r.raw_fragmentation:.2f} → {r.refined_fragmentation:.2f}',
                f'{r.boundary_f1:.1%}',
                f'{r.over_merge_count:g}',
                f'{r.fabrication_warning_count:g}',
                f'{r.latency_p50_ms:.0f} / {r.latency_p95_ms:.0f}',
            ]
            for j, v in enumerate(vals):
                self.board_table.setItem(i, j, QTableWidgetItem(v))

    def _open_report(self) -> None:
        start_dir = str(self.repo_root / 'artifacts' / 'eval' / 'refiner')
        selected, _ = QFileDialog.getOpenFileName(self, '文章整形評価結果 JSON を開く', start_dir, 'JSON (*.json)')
        if not selected:
            return
        try:
            self.load_report(load_refiner_report(Path(selected)))
            self.status_label.setText(f'読み込みました: {Path(selected).name}')
        except (OSError, ValueError) as exc:
            self.status_label.setText(f'読み込めませんでした: {exc}')

    def _save_report(self) -> None:
        if self._report is None:
            return
        default_dir = self.repo_root / 'artifacts' / 'eval' / 'refiner'
        default_dir.mkdir(parents=True, exist_ok=True)
        default_name = str(default_dir / f'refiner-{self._report.refiner_id}.json')
        selected, _ = QFileDialog.getSaveFileName(self, '文章整形評価結果を保存', default_name, 'JSON (*.json)')
        if not selected:
            return
        save_refiner_report(self._report, Path(selected))
        self.status_label.setText(f'保存しました: {Path(selected).name}')
