"""Matplotlib dark-theme 2x2 chart renderer and Qt widget for Stage 1.5 Refiner evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QSizePolicy

from .refiner_results import RefinerLeaderboardRow, RefinerScoreRecord, aggregate_refiner_leaderboard
from .stt_charts import configure_matplotlib_fonts

_BG_FIG = '#171c24'
_BG_AX = '#1e2430'
_BORDER = '#343f50'
_GRID = '#2b3444'
_TEXT = '#e6ebf2'
_MUTED = '#9aa5b5'

_COLOR_BEFORE = '#7d8a9c'
_COLOR_AFTER = '#64d2b4'
_COLOR_ACCENT = '#7aa2ff'
_COLOR_WARN = '#f6b93b'
_COLOR_P95 = '#ff7b8a'


def _style_axis(ax, title: str, ylabel: str = '') -> None:
    ax.set_facecolor(_BG_AX)
    ax.set_title(title, color=_TEXT, fontsize=10.5, fontweight='bold', pad=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=_MUTED, fontsize=9)
    ax.tick_params(colors=_MUTED, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color(_BORDER)
    ax.grid(axis='y', color=_GRID, linestyle='--', linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def render_refiner_charts_png(
    records: Sequence[RefinerScoreRecord],
    *,
    width_px: int = 1040,
    height_px: int = 620,
    dpi: int = 110,
) -> bytes:
    """Render a 2x2 dark-theme comparison figure for Stage 1.5 Refiner score records."""
    configure_matplotlib_fonts()
    rows: list[RefinerLeaderboardRow] = aggregate_refiner_leaderboard(records)

    fig = Figure(figsize=(max(6.0, width_px / dpi), max(4.2, height_px / dpi)), dpi=dpi, facecolor=_BG_FIG)
    canvas = FigureCanvasAgg(fig)

    if not rows:
        ax = fig.add_subplot(111)
        ax.set_facecolor(_BG_AX)
        ax.text(
            0.5, 0.5,
            'eval/results/refiner/ にスコア JSON がまだありません\n文章整形評価を実行すると自動でグラフが表示されます',
            ha='center', va='center', color=_MUTED, fontsize=11, transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(_BORDER)
        buf = BytesIO()
        canvas.print_png(buf)
        return buf.getvalue()

    labels = [
        f'{r.system.refiner_id}\n({r.system.model or "0ms"})'
        for r in rows
    ]
    x = np.arange(len(rows))
    bar_w = 0.34

    # 1. CER Before / After (lower is better)
    ax1 = fig.add_subplot(221)
    _style_axis(ax1, '① CER 比較（低いほど良い）', '%')
    b1 = ax1.bar(x - bar_w / 2, [r.raw_cer * 100 for r in rows], width=bar_w, label='生 STT', color=_COLOR_BEFORE)
    a1 = ax1.bar(x + bar_w / 2, [r.refined_cer * 100 for r in rows], width=bar_w, label='整形後', color=_COLOR_AFTER)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.legend(facecolor=_BG_AX, edgecolor=_BORDER, labelcolor=_TEXT, fontsize=8)
    for bar in (*b1, *a1):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f'{h:.1f}%', ha='center', va='bottom', color=_TEXT, fontsize=7.5)

    # 2. Proper Noun Recall Before / After (higher is better)
    ax2 = fig.add_subplot(222)
    _style_axis(ax2, '② 固有名詞再現率（高いほど良い）', '%')
    b2 = ax2.bar(x - bar_w / 2, [r.raw_proper_noun_recall * 100 for r in rows], width=bar_w, label='生 STT', color=_COLOR_BEFORE)
    a2 = ax2.bar(x + bar_w / 2, [r.refined_proper_noun_recall * 100 for r in rows], width=bar_w, label='整形後', color=_COLOR_ACCENT)
    ax2.set_ylim(0, 112)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.legend(facecolor=_BG_AX, edgecolor=_BORDER, labelcolor=_TEXT, fontsize=8)
    for bar in (*b2, *a2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f'{h:.1f}%', ha='center', va='bottom', color=_TEXT, fontsize=7.5)

    # 3. Fragmentation Ratio (closer to 1.0 is better) & Boundary F1
    ax3 = fig.add_subplot(223)
    _style_axis(ax3, '③ 分断率 (1.0が理想) & Boundary F1', '倍率 / F1')
    f_bars = ax3.bar(x - bar_w / 2, [r.refined_fragmentation for r in rows], width=bar_w, label='分断率 (Unit/Gold)', color=_COLOR_WARN)
    b_bars = ax3.bar(x + bar_w / 2, [r.boundary_f1 for r in rows], width=bar_w, label='Boundary F1', color=_COLOR_AFTER)
    ax3.axhline(1.0, color=_MUTED, linestyle=':', linewidth=1.0)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels)
    ax3.legend(facecolor=_BG_AX, edgecolor=_BORDER, labelcolor=_TEXT, fontsize=8)
    for bar in f_bars:
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f'{h:.2f}x', ha='center', va='bottom', color=_TEXT, fontsize=7.5)
    for bar in b_bars:
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f'{h:.0%}', ha='center', va='bottom', color=_TEXT, fontsize=7.5)

    # 4. Latency p50 / p95 (ms)
    ax4 = fig.add_subplot(224)
    _style_axis(ax4, '④ 整形レイテンシ p50 / p95', 'ms')
    p50_bars = ax4.bar(x - bar_w / 2, [r.latency_p50_ms for r in rows], width=bar_w, label='p50 (ms)', color=_COLOR_ACCENT)
    p95_bars = ax4.bar(x + bar_w / 2, [r.latency_p95_ms for r in rows], width=bar_w, label='p95 (ms)', color=_COLOR_P95)
    ax4.set_xticks(x)
    ax4.set_xticklabels(labels)
    ax4.legend(facecolor=_BG_AX, edgecolor=_BORDER, labelcolor=_TEXT, fontsize=8)
    for bar in (*p50_bars, *p95_bars):
        h = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width() / 2, h + 2, f'{h:.0f}', ha='center', va='bottom', color=_TEXT, fontsize=7.5)

    fig.subplots_adjust(left=0.08, right=0.97, top=0.91, bottom=0.14, wspace=0.26, hspace=0.45)
    buf = BytesIO()
    canvas.print_png(buf)
    return buf.getvalue()


class RefinerChartsWidget(QLabel):
    """HiDPI-aware Qt widget displaying the 2x2 dark-theme Refiner benchmark chart."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(420)
        self._records: list[RefinerScoreRecord] = []

    def set_records(self, records: Sequence[RefinerScoreRecord]) -> None:
        self._records = list(records)
        self._rerender()

    def _rerender(self) -> None:
        dpr = 1.0
        app = QApplication.instance()
        if app is not None and app.primaryScreen() is not None:
            dpr = max(1.0, float(app.primaryScreen().devicePixelRatio()))
        w = max(720, self.width() or 1000)
        h = max(440, self.height() or 580)
        png = render_refiner_charts_png(
            self._records,
            width_px=int(w * dpr),
            height_px=int(h * dpr),
            dpi=int(105 * dpr),
        )
        pix = QPixmap()
        pix.loadFromData(png, 'PNG')
        pix.setDevicePixelRatio(dpr)
        self.setPixmap(pix)
