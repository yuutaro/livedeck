"""Matplotlib dark-theme chart renderer and Qt canvas widget for STT evaluation score records."""

from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

import matplotlib
from matplotlib import font_manager as fm
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QSizePolicy

from .stt_results import STTLeaderboardRow, STTScoreRecord, aggregate_stt_leaderboard

_FONT_CONFIGURED = False

_BG_FIG = '#171c24'
_BG_AX = '#1e2430'
_BORDER = '#343f50'
_GRID = '#2b3444'
_TEXT = '#e6ebf2'
_MUTED = '#9aa5b5'

_COLOR_CER = '#ff7b8a'
_COLOR_TERM = '#64d2b4'
_COLOR_TRIG = '#7aa2ff'
_COLOR_MIDCUT = '#f6b93b'
_COLOR_CAP = '#ff9f43'
_COLOR_SPURIOUS = '#c58af9'
_COLOR_HALLUC = '#ff5277'


def configure_matplotlib_fonts() -> None:
    """Register Japanese sans-serif fonts when available so chart titles/labels never garble."""
    global _FONT_CONFIGURED
    if _FONT_CONFIGURED:
        return
    _FONT_CONFIGURED = True

    candidates = (
        Path('/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc'),
        Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),
        Path('/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc'),
        Path('/usr/share/fonts/OTF/NotoSansCJK-Regular.ttc'),
        Path('/usr/share/fonts/truetype/fonts-japanese-gothic.ttf'),
    )
    for font_path in candidates:
        if font_path.is_file():
            try:
                fm.fontManager.addfont(str(font_path))
                break
            except Exception:
                pass

    matplotlib.rcParams['font.family'] = 'sans-serif'
    matplotlib.rcParams['font.sans-serif'] = [
        'Noto Sans CJK JP',
        'Noto Sans Mono CJK JP',
        'IPAexGothic',
        'IPAGothic',
        'Yu Gothic',
        'Meiryo',
        'DejaVu Sans',
    ]
    matplotlib.rcParams['axes.unicode_minus'] = False


def filter_stt_records(
    records: Sequence[STTScoreRecord],
    *,
    session_filter: str = '',
    situation_filter: str = '',
) -> list[STTScoreRecord]:
    out: list[STTScoreRecord] = []
    for rec in records:
        sess_key = f'{rec.dataset.workspace}/{rec.dataset.session_id}' if rec.dataset.workspace else rec.dataset.session_id
        if session_filter and sess_key != session_filter:
            continue
        if situation_filter and (rec.dataset.situation or 'unspecified') != situation_filter:
            continue
        out.append(rec)
    return out


def short_system_label(row: STTLeaderboardRow) -> str:
    s = row.system
    prompt = '' if s.prompt_strategy in ('', 'none') else f'/{s.prompt_strategy}'
    return f'{s.backend}\n{s.segmenter}\n({s.device}/{s.vad}/{s.cap_sec:g}s{prompt})'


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


def _annotate_bars(ax, bars, fmt: str = '{:.1f}%', *, offset: float = 1.5, fontsize: float = 7.8) -> None:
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


def render_stt_leaderboard_figure(
    fig: Figure,
    records: Sequence[STTScoreRecord],
    *,
    session_filter: str = '',
    situation_filter: str = '',
    common_sessions_only: bool = False,
) -> list[STTLeaderboardRow]:
    """Render 2x2 dark-theme STT comparison charts onto `fig` and return aggregated leaderboard rows."""
    configure_matplotlib_fonts()
    fig.clear()
    fig.patch.set_facecolor(_BG_FIG)

    filtered = filter_stt_records(records, session_filter=session_filter, situation_filter=situation_filter)
    rows = aggregate_stt_leaderboard(filtered, common_sessions_only=common_sessions_only)

    if not rows:
        ax = fig.add_subplot(111)
        ax.set_facecolor(_BG_AX)
        for spine in ax.spines.values():
            spine.set_color(_BORDER)
        ax.set_xticks([])
        ax.set_yticks([])
        msg = (
            '条件に一致する STT スコアがありません\n（共通セッションフィルタや絞り込みを確認してください）'
            if records
            else 'eval/results/stt/ にスコア JSON がまだありません\nSTT 評価を実行すると自動でグラフが表示されます'
        )
        ax.text(0.5, 0.5, msg, ha='center', va='center', color=_MUTED, fontsize=11, transform=ax.transAxes)
        fig.tight_layout(pad=1.6)
        return []

    labels = [short_system_label(r) for r in rows]
    x = np.arange(len(rows))
    width = 0.34 if len(rows) <= 6 else 0.30
    x_fontsize = 7.8 if len(rows) <= 5 else 6.8

    axes = fig.subplots(2, 2)
    ax_acc, ax_seg = axes[0]
    ax_cnt, ax_lat = axes[1]

    # 1) Accuracy: CER (lower is better) vs Term Recall (higher is better)
    cer_vals = [r.avg_cer * 100.0 for r in rows]
    term_vals = [(r.avg_term_recall * 100.0) if r.avg_term_recall is not None else np.nan for r in rows]
    b1 = ax_acc.bar(x - width / 2, cer_vals, width, label='CER ↓ (%)', color=_COLOR_CER, alpha=0.92)
    b2 = ax_acc.bar(
        x + width / 2,
        [0.0 if np.isnan(v) else v for v in term_vals],
        width,
        label='重要語再現率 ↑ (%)',
        color=_COLOR_TERM,
        alpha=0.92,
    )
    _style_axis(ax_acc, '認識精度（CER ↓ / 重要語再現率 ↑）', '%')
    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels(labels, fontsize=x_fontsize)
    ax_acc.set_ylim(0, max(108.0, max(cer_vals + [0.0]) + 15.0))
    _annotate_bars(ax_acc, b1, '{:.1f}%', offset=1.5)
    for idx, bar in enumerate(b2):
        if np.isnan(term_vals[idx]):
            ax_acc.text(bar.get_x() + bar.get_width() / 2.0, 2.0, 'N/A', ha='center', va='bottom', color=_MUTED, fontsize=7.5)
        else:
            ax_acc.text(bar.get_x() + bar.get_width() / 2.0, term_vals[idx] + 1.5, f'{term_vals[idx]:.1f}%', ha='center', va='bottom', color=_TEXT, fontsize=7.8)
    ax_acc.legend(loc='upper right', fontsize=8, facecolor=_BG_FIG, edgecolor=_BORDER, labelcolor=_TEXT)

    # 2) Trigger Recall (higher is better) vs Mid-Utterance Cut Rate (lower is better)
    trig_vals = [(r.avg_trigger_recall * 100.0) if r.avg_trigger_recall is not None else np.nan for r in rows]
    mid_vals = [r.avg_mid_utterance_cut_rate * 100.0 for r in rows]
    b3 = ax_seg.bar(
        x - width / 2,
        [0.0 if np.isnan(v) else v for v in trig_vals],
        width,
        label='トリガー再現率 ↑ (%)',
        color=_COLOR_TRIG,
        alpha=0.92,
    )
    b4 = ax_seg.bar(x + width / 2, mid_vals, width, label='文途中分割率 ↓ (%)', color=_COLOR_MIDCUT, alpha=0.92)
    _style_axis(ax_seg, '区切り・トリガー品質（再現率 ↑ / 途中分割率 ↓）', '%')
    ax_seg.set_xticks(x)
    ax_seg.set_xticklabels(labels, fontsize=x_fontsize)
    ax_seg.set_ylim(0, 112.0)
    for idx, bar in enumerate(b3):
        if np.isnan(trig_vals[idx]):
            ax_seg.text(bar.get_x() + bar.get_width() / 2.0, 2.0, 'N/A', ha='center', va='bottom', color=_MUTED, fontsize=7.5)
        else:
            ax_seg.text(bar.get_x() + bar.get_width() / 2.0, trig_vals[idx] + 1.5, f'{trig_vals[idx]:.1f}%', ha='center', va='bottom', color=_TEXT, fontsize=7.8)
    _annotate_bars(ax_seg, b4, '{:.1f}%', offset=1.5)
    ax_seg.legend(loc='upper right', fontsize=8, facecolor=_BG_FIG, edgecolor=_BORDER, labelcolor=_TEXT)

    # 3) Counts: CAP cuts, Spurious pauses, Hallucinations (lower is better)
    w3 = 0.25 if len(rows) <= 6 else 0.22
    cap_vals = [float(r.avg_cap_cut_count) for r in rows]
    spur_vals = [float(r.avg_spurious_pause_count) for r in rows]
    hal_vals = [float(r.total_hallucination_count) for r in rows]
    max_cnt = max([1.0] + cap_vals + spur_vals + hal_vals)
    b5 = ax_cnt.bar(x - w3, cap_vals, w3, label='CAP強制切断 ↓', color=_COLOR_CAP, alpha=0.92)
    b6 = ax_cnt.bar(x, spur_vals, w3, label='不要/早打ちpause ↓', color=_COLOR_SPURIOUS, alpha=0.92)
    b7 = ax_cnt.bar(x + w3, hal_vals, w3, label='無音幻聴 ↓', color=_COLOR_HALLUC, alpha=0.92)
    _style_axis(ax_cnt, '切断・誤発火・幻聴件数（低いほど良い）', '件数')
    ax_cnt.set_xticks(x)
    ax_cnt.set_xticklabels(labels, fontsize=x_fontsize)
    ax_cnt.set_ylim(0, max_cnt * 1.25 + 1.0)
    cnt_off = max(0.3, max_cnt * 0.03)
    _annotate_bars(ax_cnt, b5, '{:.0f}', offset=cnt_off, fontsize=7.5)
    _annotate_bars(ax_cnt, b6, '{:.0f}', offset=cnt_off, fontsize=7.5)
    _annotate_bars(ax_cnt, b7, '{:.0f}', offset=cnt_off, fontsize=7.5)
    ax_cnt.legend(loc='upper right', fontsize=8, facecolor=_BG_FIG, edgecolor=_BORDER, labelcolor=_TEXT)

    # 4) Latency vs CER trade-off scatter (bottom-left is ideal)
    _style_axis(ax_lat, '遅延 vs CER トレードオフ（左下が理想）', 'CER (%)')
    ax_lat.set_xlabel('終了→確定遅延 p50 (ms)', color=_MUTED, fontsize=9)
    ax_lat.grid(axis='x', color=_GRID, linestyle='--', linewidth=0.7, alpha=0.8)
    lat_points = [(idx + 1, r.avg_end_to_final_p50_ms, r.avg_cer * 100.0, r) for idx, r in enumerate(rows) if r.avg_end_to_final_p50_ms is not None]
    if lat_points:
        palette = ['#7aa2ff', '#64d2b4', '#f6b93b', '#ff7b8a', '#c58af9', '#5ce1e6']
        offsets = [(7, 6), (7, -12), (-18, 7), (-18, -12)]
        xs = [p[1] for p in lat_points]
        ys = [p[2] for p in lat_points]
        for idx, (rank, lx, ly, row) in enumerate(lat_points):
            color = palette[idx % len(palette)]
            tag = f'#{rank} {row.system.backend}/{row.system.segmenter} ({row.system.device})'
            ax_lat.scatter([lx], [ly], s=84, color=color, edgecolors=_TEXT, linewidths=0.9, label=tag, zorder=4)
            ox, oy = offsets[idx % len(offsets)]
            ax_lat.annotate(
                f'#{rank}',
                (lx, ly),
                xytext=(ox, oy),
                textcoords='offset points',
                color=_TEXT,
                fontsize=8.5,
                fontweight='bold',
            )
        x_pad = max(250.0, (max(xs) - min(xs)) * 0.30)
        y_pad = max(2.5, (max(ys) - min(ys)) * 0.35)
        ax_lat.set_xlim(max(0.0, min(xs) - x_pad * 0.45), max(xs) + x_pad)
        ax_lat.set_ylim(max(0.0, min(ys) - y_pad * 0.45), max(ys) + y_pad)
        ax_lat.legend(loc='upper right', fontsize=7.6, facecolor=_BG_FIG, edgecolor=_BORDER, labelcolor=_TEXT)
    else:
        ax_lat.text(0.5, 0.5, '遅延データなし', ha='center', va='center', color=_MUTED, fontsize=10, transform=ax_lat.transAxes)

    scope = '共通セッションのみ' if common_sessions_only else '全登録セッション横断'
    fig.suptitle(
        f'STT ベンチマーク比較（{scope} · {rows[0].total_sessions} セッション / {len(rows)} 構成）',
        color=_TEXT,
        fontsize=11.5,
        fontweight='bold',
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955), h_pad=1.6, w_pad=1.4)
    return rows


def save_stt_leaderboard_chart(
    records: Sequence[STTScoreRecord],
    output_path: Path,
    *,
    session_filter: str = '',
    situation_filter: str = '',
    common_sessions_only: bool = False,
    dpi: int = 150,
) -> Path:
    """Render STT leaderboard charts directly to a PNG file (headless/CLI friendly)."""
    fig = Figure(figsize=(12.5, 7.6), dpi=dpi)
    render_stt_leaderboard_figure(
        fig,
        records,
        session_filter=session_filter,
        situation_filter=situation_filter,
        common_sessions_only=common_sessions_only,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=dpi, facecolor=fig.get_facecolor())
    return output_path


class STTChartCanvas(QLabel):
    """Qt widget displaying an in-memory matplotlib Agg figure (safe across Qt shutdown/offscreen)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        configure_matplotlib_fonts()
        self.figure = Figure(figsize=(13.6, 5.6), dpi=130)
        self._pixmap = QPixmap()
        self._last_rows: list[STTLeaderboardRow] = []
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
        records: Sequence[STTScoreRecord],
        *,
        session_filter: str = '',
        situation_filter: str = '',
        common_sessions_only: bool = False,
    ) -> list[STTLeaderboardRow]:
        self._last_rows = render_stt_leaderboard_figure(
            self.figure,
            records,
            session_filter=session_filter,
            situation_filter=situation_filter,
            common_sessions_only=common_sessions_only,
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
