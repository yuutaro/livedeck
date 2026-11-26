"""Matplotlib dark-theme chart renderer and Qt canvas widget for mid-stage dialogue analyzer scores."""

from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QSizePolicy

from .dialogue_results import (
    DialogueLeaderboardRow,
    DialogueScoreRecord,
    aggregate_dialogue_leaderboard,
)
from .stt_charts import configure_matplotlib_fonts
from .title_similarity import primary_title_similarity_score

_BG_FIG = '#171c24'
_BG_AX = '#1e2430'
_BORDER = '#343f50'
_GRID = '#2b3444'
_TEXT = '#e6ebf2'
_MUTED = '#9aa5b5'

_COLOR_ACTION = '#7aa2ff'
_COLOR_INTENT = '#64d2b4'
_COLOR_RECALL = '#c58af9'
_COLOR_TRIG = '#5ce1e6'
_COLOR_BCUBED = '#7aa2ff'
_COLOR_BOUNDARY = '#64d2b4'
_COLOR_TITLE = '#f6b93b'
_COLOR_FP = '#ff9f43'
_COLOR_FN = '#ff5277'
_COLOR_LEAK = '#c58af9'


def filter_dialogue_records(
    records: Sequence[DialogueScoreRecord],
    *,
    session_filter: str = '',
    situation_filter: str = '',
) -> list[DialogueScoreRecord]:
    out: list[DialogueScoreRecord] = []
    for rec in records:
        sess_key = f'{rec.dataset.workspace}/{rec.dataset.session_id}' if rec.dataset.workspace else rec.dataset.session_id
        if session_filter and sess_key != session_filter:
            continue
        if situation_filter and (rec.dataset.situation or 'unspecified') != situation_filter:
            continue
        out.append(rec)
    return out


def short_analyzer_label(row: DialogueLeaderboardRow) -> str:
    model = row.system.model.strip()
    if model and len(model) > 18:
        model = model[:16] + '…'
    return f'{row.system.analyzer}\n({model})' if model else row.system.analyzer


def _style_axis(ax, title: str, ylabel: str = '') -> None:
    ax.set_facecolor(_BG_AX)
    ax.set_title(title, color=_TEXT, fontsize=10.5, fontweight='bold', pad=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=_MUTED, fontsize=9)
    ax.tick_params(colors=_MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(_BORDER)
    ax.grid(axis='y', color=_GRID, linestyle='--', linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def _annotate_bars(ax, bars, fmt: str = '{:.1f}%', *, offset: float = 1.5, fontsize: float = 7.4) -> None:
    for bar in bars:
        h = bar.get_height()
        if np.isnan(h):
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + offset,
            fmt.format(h),
            ha='center',
            va='bottom',
            color=_TEXT,
            fontsize=fontsize,
        )


def _resolve_title_score(row: DialogueLeaderboardRow, title_metric: str) -> float | None:
    if title_metric and title_metric in row.avg_title_similarity:
        return row.avg_title_similarity[title_metric]
    if title_metric:
        return None
    primary = primary_title_similarity_score(row.avg_title_similarity)
    return primary[1] if primary is not None else None


def render_dialogue_leaderboard_figure(
    fig: Figure,
    records: Sequence[DialogueScoreRecord],
    *,
    session_filter: str = '',
    situation_filter: str = '',
    common_sessions_only: bool = False,
    title_metric: str = '',
) -> list[DialogueLeaderboardRow]:
    """Render 2x2 dark-theme dialogue analyzer comparison charts onto `fig`."""
    configure_matplotlib_fonts()
    fig.clear()
    fig.patch.set_facecolor(_BG_FIG)

    filtered = filter_dialogue_records(records, session_filter=session_filter, situation_filter=situation_filter)
    rows = aggregate_dialogue_leaderboard(filtered, common_sessions_only=common_sessions_only)

    if not rows:
        ax = fig.add_subplot(111)
        ax.set_facecolor(_BG_AX)
        for spine in ax.spines.values():
            spine.set_color(_BORDER)
        ax.set_xticks([])
        ax.set_yticks([])
        msg = (
            '条件に一致する中段アナライザ評価スコアがありません\n（絞り込み条件を確認してください）'
            if records
            else 'eval/results/dialogue/ にスコア JSON がまだありません\n解析を実行すると自動でグラフが表示されます'
        )
        ax.text(0.5, 0.5, msg, ha='center', va='center', color=_MUTED, fontsize=11, transform=ax.transAxes)
        fig.tight_layout(pad=1.6)
        return []

    labels = [short_analyzer_label(r) for r in rows]
    x = np.arange(len(rows))
    x_fontsize = 7.8 if len(rows) <= 5 else 6.8

    axes = fig.subplots(2, 2)
    ax_core, ax_topic = axes[0]
    ax_err, ax_lat = axes[1]

    # 1) Core classification & retrieval quality
    w3 = 0.25 if len(rows) <= 6 else 0.22
    act_vals = [r.avg_action_exact_match * 100.0 for r in rows]
    int_vals = [r.avg_intent_exact_match * 100.0 for r in rows]
    rec_vals = [r.avg_live_recall_at_3 * 100.0 for r in rows]
    b1 = ax_core.bar(x - w3, act_vals, w3, label='Action 一致 ↑', color=_COLOR_ACTION, alpha=0.92)
    b2 = ax_core.bar(x, int_vals, w3, label='意図一致 ↑', color=_COLOR_INTENT, alpha=0.92)
    b3 = ax_core.bar(x + w3, rec_vals, w3, label='Live Recall@3 ↑', color=_COLOR_RECALL, alpha=0.92)
    _style_axis(ax_core, '判定・検索精度（高いほど良い）', '%')
    ax_core.set_xticks(x)
    ax_core.set_xticklabels(labels, fontsize=x_fontsize)
    ax_core.set_ylim(0, 114.0)
    _annotate_bars(ax_core, b1, '{:.1f}%', offset=1.4)
    _annotate_bars(ax_core, b2, '{:.1f}%', offset=1.4)
    _annotate_bars(ax_core, b3, '{:.1f}%', offset=1.4)
    ax_core.legend(loc='lower right', fontsize=7.8, facecolor=_BG_FIG, edgecolor=_BORDER, labelcolor=_TEXT)

    # 2) Topic segmentation & title semantic similarity
    w4 = 0.19 if len(rows) <= 5 else 0.17
    trig_vals = [r.avg_trigger_f1 * 100.0 for r in rows]
    bc_vals = [r.avg_topic_bcubed_f1 * 100.0 for r in rows]
    bnd_vals = [r.avg_topic_boundary_f1 * 100.0 for r in rows]
    title_vals = [
        (val * 100.0) if (val := _resolve_title_score(r, title_metric)) is not None else np.nan
        for r in rows
    ]
    t_label = f'タイトル類似({title_metric}) ↑' if title_metric else 'タイトル意味類似 ↑'
    b4 = ax_topic.bar(x - 1.5 * w4, trig_vals, w4, label='Trigger F1 ↑', color=_COLOR_TRIG, alpha=0.92)
    b5 = ax_topic.bar(x - 0.5 * w4, bc_vals, w4, label='話題 B-cubed F1 ↑', color=_COLOR_BCUBED, alpha=0.92)
    b6 = ax_topic.bar(x + 0.5 * w4, bnd_vals, w4, label='話題境界 F1 ↑', color=_COLOR_BOUNDARY, alpha=0.92)
    b7 = ax_topic.bar(
        x + 1.5 * w4,
        [0.0 if np.isnan(v) else v for v in title_vals],
        w4,
        label=t_label,
        color=_COLOR_TITLE,
        alpha=0.92,
    )
    _style_axis(ax_topic, '話題分割・タイトル意味品質（高いほど良い）', '%')
    ax_topic.set_xticks(x)
    ax_topic.set_xticklabels(labels, fontsize=x_fontsize)
    ax_topic.set_ylim(0, 114.0)
    _annotate_bars(ax_topic, b4, '{:.0f}%', offset=1.4, fontsize=7.0)
    _annotate_bars(ax_topic, b5, '{:.0f}%', offset=1.4, fontsize=7.0)
    _annotate_bars(ax_topic, b6, '{:.0f}%', offset=1.4, fontsize=7.0)
    for idx, bar in enumerate(b7):
        if np.isnan(title_vals[idx]):
            ax_topic.text(bar.get_x() + bar.get_width() / 2.0, 2.0, 'N/A', ha='center', va='bottom', color=_MUTED, fontsize=6.8)
        else:
            ax_topic.text(bar.get_x() + bar.get_width() / 2.0, title_vals[idx] + 1.4, f'{title_vals[idx]:.0f}%', ha='center', va='bottom', color=_TEXT, fontsize=7.0)
    ax_topic.legend(loc='lower right', fontsize=7.4, facecolor=_BG_FIG, edgecolor=_BORDER, labelcolor=_TEXT)

    # 3) Error counts: Trigger FP, Trigger FN, Topic Leak (lower is better)
    fp_vals = [float(r.total_trigger_fp) for r in rows]
    fn_vals = [float(r.total_trigger_fn) for r in rows]
    leak_vals = [float(r.total_topic_leak_count) for r in rows]
    max_err = max([1.0] + fp_vals + fn_vals + leak_vals)
    b8 = ax_err.bar(x - w3, fp_vals, w3, label='誤発火 FP ↓', color=_COLOR_FP, alpha=0.92)
    b9 = ax_err.bar(x, fn_vals, w3, label='見逃し FN ↓', color=_COLOR_FN, alpha=0.92)
    b10 = ax_err.bar(x + w3, leak_vals, w3, label='感想誤帰属 Leak ↓', color=_COLOR_LEAK, alpha=0.92)
    _style_axis(ax_err, '誤発火・見逃し・感想誤帰属件数（低いほど良い）', '件数')
    ax_err.set_xticks(x)
    ax_err.set_xticklabels(labels, fontsize=x_fontsize)
    ax_err.set_ylim(0, max_err * 1.28 + 1.0)
    err_off = max(0.15, max_err * 0.03)
    _annotate_bars(ax_err, b8, '{:.0f}', offset=err_off, fontsize=7.6)
    _annotate_bars(ax_err, b9, '{:.0f}', offset=err_off, fontsize=7.6)
    _annotate_bars(ax_err, b10, '{:.0f}', offset=err_off, fontsize=7.6)
    ax_err.legend(loc='upper right', fontsize=7.8, facecolor=_BG_FIG, edgecolor=_BORDER, labelcolor=_TEXT)

    # 4) Latency p50 vs Topic B-cubed F1 scatter (top-left is ideal)
    _style_axis(ax_lat, '遅延 vs 話題クラスタ品質（左上が理想）', '話題 B-cubed F1 (%)')
    ax_lat.set_xlabel('推論遅延 p50 (ms)', color=_MUTED, fontsize=9)
    ax_lat.grid(axis='x', color=_GRID, linestyle='--', linewidth=0.7, alpha=0.8)
    palette = ['#7aa2ff', '#64d2b4', '#f6b93b', '#ff7b8a', '#c58af9', '#5ce1e6']
    offsets = [(7, 6), (7, -12), (-18, 7), (-18, -12)]
    xs = [float(r.avg_latency_p50_ms) for r in rows]
    ys = [r.avg_topic_bcubed_f1 * 100.0 for r in rows]
    for idx, row in enumerate(rows):
        rank = idx + 1
        lx = float(row.avg_latency_p50_ms)
        ly = row.avg_topic_bcubed_f1 * 100.0
        color = palette[idx % len(palette)]
        tag = f'#{rank} {row.system.analyzer}' + (f' ({row.system.model[:14]})' if row.system.model else '')
        ax_lat.scatter([lx], [ly], s=84, color=color, edgecolors=_TEXT, linewidths=0.9, label=tag, zorder=4)
        ox, oy = offsets[idx % len(offsets)]
        ax_lat.annotate(f'#{rank}', (lx, ly), xytext=(ox, oy), textcoords='offset points', color=_TEXT, fontsize=8.5, fontweight='bold')
    x_pad = max(120.0, (max(xs) - min(xs)) * 0.30)
    y_pad = max(6.0, (max(ys) - min(ys)) * 0.35)
    ax_lat.set_xlim(max(0.0, min(xs) - x_pad * 0.45), max(xs) + x_pad)
    ax_lat.set_ylim(max(0.0, min(ys) - y_pad * 0.45), min(106.0, max(ys) + y_pad))
    ax_lat.legend(loc='lower right', fontsize=7.6, facecolor=_BG_FIG, edgecolor=_BORDER, labelcolor=_TEXT)

    scope = '共通セッションのみ' if common_sessions_only else '全登録セッション横断'
    fig.suptitle(
        f'中段アナライザ ベンチマーク比較（{scope} · {rows[0].total_sessions} セッション / {len(rows)} 構成）',
        color=_TEXT,
        fontsize=11.5,
        fontweight='bold',
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955), h_pad=1.6, w_pad=1.4)
    return rows


def save_dialogue_leaderboard_chart(
    records: Sequence[DialogueScoreRecord],
    output_path: Path,
    *,
    session_filter: str = '',
    situation_filter: str = '',
    common_sessions_only: bool = False,
    title_metric: str = '',
    dpi: int = 150,
) -> Path:
    fig = Figure(figsize=(13.6, 7.2), dpi=dpi)
    render_dialogue_leaderboard_figure(
        fig,
        records,
        session_filter=session_filter,
        situation_filter=situation_filter,
        common_sessions_only=common_sessions_only,
        title_metric=title_metric,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(str(output_path), dpi=dpi, facecolor=fig.get_facecolor())
    return output_path


class DialogueChartCanvas(QLabel):
    """Qt widget displaying an in-memory matplotlib Agg figure for dialogue analyzer scores."""

    def __init__(self, parent=None):
        super().__init__(parent)
        configure_matplotlib_fonts()
        self.figure = Figure(figsize=(13.6, 5.6), dpi=130)
        self._pixmap = QPixmap()
        self._last_rows: list[DialogueLeaderboardRow] = []
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(340)
        self.setStyleSheet('QLabel { background: #171c24; border: 1px solid #343f50; border-radius: 8px; }')
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._release_pixmap)

    def _release_pixmap(self) -> None:
        self._pixmap = QPixmap()
        self.clear()

    def update_records(
        self,
        records: Sequence[DialogueScoreRecord],
        *,
        session_filter: str = '',
        situation_filter: str = '',
        common_sessions_only: bool = False,
        title_metric: str = '',
    ) -> list[DialogueLeaderboardRow]:
        self._last_rows = render_dialogue_leaderboard_figure(
            self.figure,
            records,
            session_filter=session_filter,
            situation_filter=situation_filter,
            common_sessions_only=common_sessions_only,
            title_metric=title_metric,
        )
        canvas = FigureCanvasAgg(self.figure)
        buf = BytesIO()
        canvas.print_png(buf)
        pix = QPixmap()
        pix.loadFromData(buf.getvalue(), 'PNG')
        self._pixmap = pix
        self._apply_scaled_pixmap()
        return self._last_rows

    def _apply_scaled_pixmap(self) -> None:
        if self._pixmap.isNull():
            self.clear()
            return
        w = max(200, self.width() - 4)
        h = max(200, self.height() - 4)
        self.setPixmap(
            self._pixmap.scaled(
                w,
                h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_scaled_pixmap()

    def export_png(self, output_path: Path, *, dpi: int = 150) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        FigureCanvasAgg(self.figure)
        self.figure.savefig(str(output_path), dpi=dpi, facecolor=self.figure.get_facecolor())
        return output_path
