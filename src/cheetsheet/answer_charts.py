"""Dark-theme 2x2 Matplotlib charts for Stage 4 answer / cue_card leaderboards."""

from __future__ import annotations

from collections.abc import Sequence
import io
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QSizePolicy

from .answer_results import AnswerLeaderboardRow
from .stt_charts import configure_matplotlib_fonts

_BG_FIG = '#13171d'
_BG_AX = '#191f28'
_FG_TEXT = '#e6ebf2'
_FG_MUTED = '#95a2b3'
_GRID = '#2c3543'
_PALETTE = ('#605dff', '#3fd4b0', '#ffaa44', '#ff627d', '#5fd4e8', '#c9a7ff', '#c2db89', '#f5a97f')


def render_answer_leaderboard_figure(
    rows: Sequence[AnswerLeaderboardRow],
    *,
    figsize: tuple[float, float] = (11.5, 6.8),
    dpi: int = 120,
):
    """Build a 2x2 Matplotlib Figure comparing Stage 4 answer / cue_card systems."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure

    configure_matplotlib_fonts()
    fig = Figure(figsize=figsize, dpi=dpi, facecolor=_BG_FIG)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.11, wspace=0.28, hspace=0.38)
    fig.suptitle('Stage 4 回答案生成 (Cue Card) ベンチマーク比較', color=_FG_TEXT, fontsize=13, fontweight='bold')

    for ax in axes.flat:
        ax.set_facecolor(_BG_AX)
        ax.tick_params(colors=_FG_MUTED, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color(_GRID)
        ax.grid(True, color=_GRID, linestyle='--', linewidth=0.6, alpha=0.7)

    if not rows:
        for ax in axes.flat:
            ax.text(0.5, 0.5, 'スコアデータがありません', ha='center', va='center',
                    color=_FG_MUTED, fontsize=10, transform=ax.transAxes)
        return fig

    n = len(rows)
    ranks = [f'#{i}' for i in range(1, n + 1)]
    colors = [_PALETTE[i % len(_PALETTE)] for i in range(n)]

    # Panel 1: Glanceable Rate vs First-Sentence p50 Latency
    ax1 = axes[0, 0]
    ax1.set_title('一瞥合格率 vs 初速 p50 (右上ほど優秀)', color=_FG_TEXT, fontsize=10, fontweight='bold')
    for idx, row in enumerate(rows):
        x = row.avg_first_sentence_p50_ms if row.avg_first_sentence_p50_ms is not None else (row.avg_latency_p50_ms or 0.0)
        y = (row.avg_glanceable_rate or 0.0) * 100.0
        ax1.scatter(x, y, color=colors[idx], s=85, zorder=4, label=f'#{idx + 1} {row.label[:28]}')
        dy = 7 if idx % 2 == 0 else -13
        ax1.annotate(f'#{idx + 1}', (x, y), xytext=(5, dy), textcoords='offset points',
                     color=_FG_TEXT, fontsize=8.5, fontweight='bold')
    ax1.set_xlabel('初速 p50 (ms) ← 速い', color=_FG_MUTED, fontsize=8.5)
    ax1.set_ylabel('一瞥合格率 (%)', color=_FG_MUTED, fontsize=8.5)
    ax1.set_ylim(-5, 108)
    ax1.invert_xaxis()
    ax1.legend(loc='lower left', fontsize=7.5, frameon=True, facecolor=_BG_FIG, edgecolor=_GRID, labelcolor=_FG_TEXT)

    # Panel 2: Structure / Glanceable / Caution Coverage grouped bars
    ax2 = axes[0, 1]
    ax2.set_title('カンペ構造・一瞥性・注意カバー率 (%)', color=_FG_TEXT, fontsize=10, fontweight='bold')
    xs = list(range(n))
    w = 0.25
    struct_v = [(r.avg_structure_rate or 0.0) * 100.0 for r in rows]
    glance_v = [(r.avg_glanceable_rate or 0.0) * 100.0 for r in rows]
    caut_v = [(r.avg_caution_coverage or 0.0) * 100.0 for r in rows]
    ax2.bar([x - w for x in xs], struct_v, width=w, color='#605dff', label='構造遵守')
    ax2.bar(xs, glance_v, width=w, color='#3fd4b0', label='一瞥合格')
    ax2.bar([x + w for x in xs], caut_v, width=w, color='#ffaa44', label='注意カバー')
    ax2.set_xticks(xs)
    ax2.set_xticklabels(ranks, color=_FG_TEXT)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel('%', color=_FG_MUTED, fontsize=8.5)
    ax2.legend(loc='lower right', fontsize=7.5, frameon=True, facecolor=_BG_FIG, edgecolor=_GRID, labelcolor=_FG_TEXT)

    # Panel 3: Safety / Quality Issues (Ungrounded %, Warning count)
    ax3 = axes[1, 0]
    ax3.set_title('根拠外数値率 (%) ・ 警告件数 (低いほど優秀)', color=_FG_TEXT, fontsize=10, fontweight='bold')
    ungr_v = [(r.avg_ungrounded_rate or 0.0) * 100.0 for r in rows]
    warn_v = [r.total_warning_cases for r in rows]
    ax3.bar([x - 0.18 for x in xs], ungr_v, width=0.34, color='#ff627d', label='根拠外数値率 (%)')
    ax3.bar([x + 0.18 for x in xs], warn_v, width=0.34, color='#fcb700', label='警告ケース数')
    ax3.set_xticks(xs)
    ax3.set_xticklabels(ranks, color=_FG_TEXT)
    ax3.set_ylabel('値', color=_FG_MUTED, fontsize=8.5)
    ax3.legend(loc='upper right', fontsize=7.5, frameon=True, facecolor=_BG_FIG, edgecolor=_GRID, labelcolor=_FG_TEXT)

    # Panel 4: Latency (First Sentence p50 / Completion p50 / Completion p95)
    ax4 = axes[1, 1]
    ax4.set_title('レイテンシ比較 (ms · 低いほど優秀)', color=_FG_TEXT, fontsize=10, fontweight='bold')
    p50_first = [r.avg_first_sentence_p50_ms or 0.0 for r in rows]
    p50_done = [r.avg_latency_p50_ms or 0.0 for r in rows]
    p95_done = [r.avg_latency_p95_ms or 0.0 for r in rows]
    ax4.bar([x - w for x in xs], p50_first, width=w, color='#5fd4e8', label='初速 p50')
    ax4.bar(xs, p50_done, width=w, color='#605dff', label='完了 p50')
    ax4.bar([x + w for x in xs], p95_done, width=w, color='#c9a7ff', label='完了 p95')
    ax4.set_xticks(xs)
    ax4.set_xticklabels(ranks, color=_FG_TEXT)
    ax4.set_ylabel('ms', color=_FG_MUTED, fontsize=8.5)
    ax4.legend(loc='upper left', fontsize=7.5, frameon=True, facecolor=_BG_FIG, edgecolor=_GRID, labelcolor=_FG_TEXT)

    return fig


def save_answer_leaderboard_chart(
    rows: Sequence[AnswerLeaderboardRow],
    output_path: Path,
    *,
    dpi: int = 150,
) -> Path:
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = render_answer_leaderboard_figure(rows, dpi=dpi)
    FigureCanvasAgg(fig)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, facecolor=_BG_FIG)
    return output_path


class AnswerChartCanvas(QLabel):
    """QLabel rendering Matplotlib Figure via pure Agg PNG buffer (avoids Qt/Agg C++ teardown crashes)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(340)
        self.setStyleSheet('background: #13171d; border: 1px solid #2c3543; border-radius: 8px;')
        self._pixmap: QPixmap | None = None
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._release_pixmap)

    def _release_pixmap(self) -> None:
        self._pixmap = None
        self.clear()

    def set_rows(self, rows: Sequence[AnswerLeaderboardRow]) -> None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        fig = render_answer_leaderboard_figure(rows, dpi=120)
        canvas = FigureCanvasAgg(fig)
        buf = io.BytesIO()
        canvas.print_png(buf)
        pm = QPixmap()
        pm.loadFromData(buf.getvalue(), 'PNG')
        self._pixmap = pm
        self._apply_scaled_pixmap()

    def _apply_scaled_pixmap(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        w = max(400, self.width() - 8)
        h = max(260, self.height() - 8)
        self.setPixmap(self._pixmap.scaled(
            w, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
        ))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._apply_scaled_pixmap()
