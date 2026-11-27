"""Stage 4 answer/cue_card leaderboard report widget (2x2 Matplotlib charts + table)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .answer_charts import AnswerChartCanvas, save_answer_leaderboard_chart
from .answer_results import (
    DEFAULT_ANSWER_RESULTS_DIR,
    AnswerLeaderboardRow,
    build_answer_leaderboard,
    format_answer_leaderboard_markdown,
    load_all_answer_scores,
)


class AnswerReportWidget(QWidget):
    """Auto-scanning report tab for Git-tracked `eval/results/answer/*.json` scores."""

    def __init__(self, *, repo_root: Path, results_dir: Path | None = None, parent=None):
        super().__init__(parent)
        self.repo_root = repo_root
        self.results_dir = results_dir if results_dir is not None else (repo_root / DEFAULT_ANSWER_RESULTS_DIR)
        self._rows: list[AnswerLeaderboardRow] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.stage_filter = QComboBox()
        self.stage_filter.addItem('ステージ: すべて', None)
        self.stage_filter.addItem('Stage 4 単体 (answer)', 'answer')
        self.stage_filter.addItem('通し E2E (e2e)', 'e2e')
        self.stage_filter.currentIndexChanged.connect(self.refresh)
        self.reload_btn = QPushButton('再読込')
        self.reload_btn.clicked.connect(self.refresh)
        self.save_png_btn = QPushButton('PNG保存')
        self.save_png_btn.clicked.connect(self._save_png)
        self.copy_md_btn = QPushButton('Markdownコピー')
        self.copy_md_btn.clicked.connect(self._copy_md)
        self.status = QLabel('')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setStyleSheet('color: #95a2b3; font-size: 12px;')
        for w in (self.stage_filter, self.reload_btn, self.save_png_btn, self.copy_md_btn):
            bar.addWidget(w)
        bar.addWidget(self.status, 1)
        layout.addLayout(bar)

        split = QSplitter(Qt.Orientation.Vertical)
        self.chart_canvas = AnswerChartCanvas()
        split.addWidget(self.chart_canvas)

        self.table = QTableWidget(0, 11)
        self.table.setStyleSheet(
            'QTableWidget { background: #151a21; color: #e6ebf2; gridline-color: #2c3543; border: 1px solid #2c3543; border-radius: 6px; }'
            'QTableWidget::item:selected { background: #31316b; color: #ffffff; }'
            'QHeaderView::section { background: #1d242e; color: #c5ccd6; padding: 6px; border: 0; border-bottom: 1px solid #343f50; font-weight: bold; }'
        )
        self.table.setHorizontalHeaderLabels([
            '#', 'システム', 'Stage', '件数', '構造', '一瞥', '注意', 'ID清潔', '根拠外', '警告', '初速p50 / 完了p50',
        ])
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col in (0, 2, 3, 4, 5, 6, 7, 8, 9, 10):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        split.addWidget(self.table)
        split.setSizes([460, 220])
        layout.addWidget(split, 1)

        self.refresh()

    @staticmethod
    def _pct(value: float | None) -> str:
        return '—' if value is None else f'{value:.1%}'

    def refresh(self) -> None:
        records = load_all_answer_scores(self.results_dir)
        rows = build_answer_leaderboard(records, stage=self.stage_filter.currentData())
        self._rows = rows
        self.chart_canvas.set_rows(rows)
        self.table.setRowCount(len(rows))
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
                self.table.setItem(idx, col, item)
        self.status.setText(f'{len(rows)}システム / {len(records)}スコア読込 ({self.results_dir.name})')

    def _save_png(self) -> None:
        if not self._rows:
            return
        selected, _ = QFileDialog.getSaveFileName(self, 'レポートチャートをPNG保存', 'stage4_report.png', 'PNG (*.png)')
        if selected:
            save_answer_leaderboard_chart(self._rows, Path(selected))
            self.status.setText(f'PNG保存完了: {Path(selected).name}')

    def _copy_md(self) -> None:
        records = load_all_answer_scores(self.results_dir)
        md = format_answer_leaderboard_markdown(records, stage=self.stage_filter.currentData())
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(md)
        self.status.setText('リーダーボード Markdown をコピーしました')
