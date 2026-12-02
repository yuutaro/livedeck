"""Workspace manager and in-app editor (Documents, Records, Tags, Fixed Cues, Settings, Glossary)."""

from __future__ import annotations

from html import escape
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QRect, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .fixed_cues import CUES_DIRNAME, FixedCueSpec, fixed_cue_specs_for
from .glossary import CATEGORY_PRIORITY, build_stt_initial_prompt, format_glossary_hints
from .tag_editor import TagSettingsWidget
from .workspace import (
    TARGET_KINDS,
    GlossaryEntry,
    Original,
    Record,
    RecordLinkStatus,
    Records,
    Workspace,
    WorkspaceConfig,
    evaluate_record_link,
    workspace_root,
)

KIND_STYLE: dict[str, tuple[str, str]] = {
    'profile': ('プロフィール', '#81d4fa'),
    'self_intro': ('自己紹介', '#a9baff'),
    'experience': ('経験・実績', '#71ddc1'),
    'research': ('研究・ゼミ', '#5fd4e8'),
    'es': ('ES固有', '#80e5b5'),
    'motivation': ('志望動機', '#ffc477'),
    'company': ('企業情報', '#f5a97f'),
    'job': ('求人・職種', '#98d684'),
    'reverse_question': ('逆質問候補', '#c2db89'),
    'values': ('価値観・強み', '#ffa9cb'),
    'constraints': ('勤務条件', '#f5df83'),
    'knowledge': ('一般知識', '#c9a7ff'),
}

MODE_STYLE: dict[str, tuple[str, str]] = {
    'fixed': ('固定', '#d7e0ec'),
    'searchable': ('検索', '#9eb0c4'),
}

GLOSSARY_CAT_LABELS: dict[str, str] = {
    'company': '企業',
    'person': '人物',
    'organization': '組織',
    'product': '商品・計画',
    'place': '地名・店舗',
    'term': '専門語・略語',
    'other': 'その他',
}

_LOCAL_STYLE = """
QFrame#wsHeader {
    background: #171c24;
    border: 1px solid #343f50;
    border-radius: 10px;
}
QFrame#wsCard {
    background: #171c24;
    border: 1px solid #343f50;
    border-radius: 8px;
}
QFrame#wsInnerCard {
    background: #1d242e;
    border: 1px solid #3b4658;
    border-radius: 7px;
}
QLabel#wsTitle {
    font-size: 18px;
    font-weight: bold;
    color: #ffffff;
}
QLabel#wsPath {
    font-size: 12px;
    color: #8f9baa;
}
QLabel#wsDetailTitle {
    font-size: 16px;
    font-weight: bold;
    color: #ffffff;
}
QLabel#wsSectionLabel {
    font-size: 12px;
    font-weight: bold;
    color: #9ba8b8;
}
QLabel#wsMeta {
    font-size: 12px;
    color: #aab3bf;
}
QTabWidget#wsTabs::pane {
    border: 0;
    border-top: 1px solid #343d48;
    background: #1d232a;
}
QTabWidget#wsTabs QTabBar::tab {
    padding: 8px 14px;
    font-size: 13px;
}
QListWidget#wsList {
    background: #151a21;
    border: 1px solid #343f50;
    border-radius: 8px;
    padding: 4px;
    outline: 0;
}
QListWidget#wsList::item {
    border-radius: 6px;
    margin: 2px 0;
}
QListWidget#wsList::item:selected {
    background: #31316b;
}
QListWidget#wsList::item:hover:!selected {
    background: #222a36;
}
QPlainTextEdit#wsExcerpt, QLineEdit#wsField {
    background: #11161d;
    border: 1px solid #3c4a5e;
    border-radius: 6px;
    padding: 6px 8px;
    font-size: 13px;
    color: #e6ebf2;
}
QPlainTextEdit#wsExcerpt[readOnly="true"], QLineEdit#wsField[readOnly="true"] {
    background: #151a21;
    border: 1px solid #2a3342;
    color: #d4dce8;
}
QPushButton#wsDangerBtn {
    background: rgba(255, 98, 125, 0.14);
    color: #ff7a92;
    border: 1px solid rgba(255, 98, 125, 0.50);
    border-radius: 7px;
    padding: 7px 13px;
    font-weight: bold;
}
QPushButton#wsDangerBtn:hover {
    background: rgba(255, 98, 125, 0.26);
    color: #ffd6de;
    border-color: #ff627d;
}
QPushButton#wsDangerBtn:disabled {
    background: transparent;
    color: #5b6676;
    border-color: #2f3846;
}
QPushButton#wsToggleBtn:checked {
    background: #31316b;
    color: #ffffff;
    border: 1px solid #8f8dff;
    font-weight: bold;
}
QPushButton#wsToggleBtn:checked:hover {
    background: #3c3c82;
}
QTextBrowser#wsCoverage {
    background: #151a21;
    border: 1px solid #343f50;
    border-radius: 8px;
    padding: 6px;
}
QTableWidget#wsTable {
    background: #151a21;
    alternate-background-color: #19202a;
    border: 1px solid #343f50;
    border-radius: 8px;
    gridline-color: #273140;
    color: #eef2f7;
    font-size: 13px;
}
QTableWidget#wsTable QHeaderView::section {
    background: #1f2733;
    color: #9ba8b8;
    padding: 6px 8px;
    border: 0;
    border-bottom: 1px solid #343f50;
    font-weight: bold;
}
"""


class _LineNumberArea(QWidget):
    def __init__(self, editor: LineNumberPlainTextEdit):
        super().__init__(editor)
        self._editor = editor

    def sizeHint(self) -> QSize:
        return QSize(self._editor.line_number_area_width(), 0)

    def paintEvent(self, event):
        self._editor.paint_line_numbers(event)


class LineNumberPlainTextEdit(QPlainTextEdit):
    """VSCode-style wrapped plain-text editor with a left line-number gutter."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self._gutter = _LineNumberArea(self)
        self.blockCountChanged.connect(self._update_gutter_width)
        self.updateRequest.connect(self._update_gutter_rect)
        self.cursorPositionChanged.connect(self._gutter.update)
        self._update_gutter_width(0)

    def line_number_area_width(self) -> int:
        digits = max(2, len(str(max(1, self.blockCount()))))
        return 14 + self.fontMetrics().horizontalAdvance('9') * digits

    def _update_gutter_width(self, _count: int):
        self.setViewportMargins(self.line_number_area_width(), 0, 0, 0)

    def _update_gutter_rect(self, rect: QRect, dy: int):
        if dy:
            self._gutter.scroll(0, dy)
        else:
            self._gutter.update(0, rect.y(), self._gutter.width(), rect.height())
        if rect.contains(self.viewport().rect()):
            self._update_gutter_width(0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        cr = self.contentsRect()
        self._gutter.setGeometry(QRect(cr.left(), cr.top(), self.line_number_area_width(), cr.height()))

    def paint_line_numbers(self, event):
        painter = QPainter(self._gutter)
        painter.fillRect(event.rect(), QColor('#12171e'))
        painter.setPen(QColor('#283242'))
        painter.drawLine(self._gutter.width() - 1, event.rect().top(), self._gutter.width() - 1, event.rect().bottom())

        block = self.firstVisibleBlock()
        block_num = block.blockNumber()
        top = round(self.blockBoundingGeometry(block).translated(self.contentOffset()).top())
        bottom = top + round(self.blockBoundingRect(block).height())
        cur_block = self.textCursor().blockNumber()
        line_h = self.fontMetrics().height()

        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible() and bottom >= event.rect().top():
                painter.setPen(QColor('#d0d8e2') if block_num == cur_block and not self.isReadOnly() else QColor('#667488'))
                painter.drawText(
                    0, top, self._gutter.width() - 6, line_h,
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    str(block_num + 1),
                )
            block = block.next()
            top = bottom
            bottom = top + round(self.blockBoundingRect(block).height())
            block_num += 1


def _hex_to_rgba(color: str, alpha: float) -> str:
    h = color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f'rgba({r}, {g}, {b}, {alpha:.2f})'


def _pill_style(color: str, *, bg_alpha: float = 0.16, border_alpha: float = 0.45) -> str:
    return (
        f'background: {_hex_to_rgba(color, bg_alpha)}; color: {color}; '
        f'border: 1px solid {_hex_to_rgba(color, border_alpha)}; border-radius: 9px; '
        f'padding: 2px 8px; font-size: 11px; font-weight: bold;'
    )


def _make_pill(text: str, color: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setTextFormat(Qt.TextFormat.PlainText)
    lbl.setStyleSheet(_pill_style(color))
    lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    return lbl


def _make_mode_chip(mode: str) -> QLabel:
    is_fixed = mode == 'fixed'
    lbl = QLabel('固定' if is_fixed else '検索')
    lbl.setTextFormat(Qt.TextFormat.PlainText)
    if is_fixed:
        lbl.setStyleSheet(
            'background: #283242; color: #e6eef8; border: 1px solid #63758f; '
            'border-radius: 5px; padding: 1px 7px; font-size: 10px; font-weight: bold;'
        )
    else:
        lbl.setStyleSheet(
            'background: transparent; color: #8f9fb3; border: 1px solid #3e4a5c; '
            'border-radius: 5px; padding: 1px 7px; font-size: 10px;'
        )
    lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    return lbl


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 1] + '…'


def _record_row_widget(rec: Record, link_status: RecordLinkStatus | None = None) -> QWidget:
    row = QWidget()
    row.setStyleSheet('background: transparent;')
    outer = QVBoxLayout(row)
    outer.setContentsMargins(8, 6, 8, 6)
    outer.setSpacing(3)

    # Row 1: Color dot + wide title + monochrome mode chip on the right
    top = QHBoxLayout()
    top.setSpacing(6)
    k_label, k_color = KIND_STYLE.get(rec.kind, (rec.kind, '#aab3bf'))

    dot = QLabel('●')
    dot.setStyleSheet(f'background: transparent; color: {k_color}; font-size: 11px;')
    dot.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    top.addWidget(dot)

    title = QLabel(_truncate(rec.title, 34))
    title.setToolTip(rec.title)
    title.setTextFormat(Qt.TextFormat.PlainText)
    title.setStyleSheet('background: transparent; color: #f1f3f6; font-weight: bold; font-size: 13px;')
    title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    top.addWidget(title, 1)

    top.addWidget(_make_mode_chip(rec.mode))
    outer.addLayout(top)

    # Row 2: Kind name · source/manual · chars + drift warning / caution chips
    bottom = QHBoxLayout()
    bottom.setSpacing(6)
    origin = f'{rec.path}:L{rec.first_line}–{rec.last_line}' if rec.path else '手動作成'
    sub_parts = [k_label, origin, f'{len(rec.text):,}字']
    if rec.locked:
        sub_parts.append('保護')
    sub = QLabel(' · '.join(sub_parts))
    sub.setTextFormat(Qt.TextFormat.PlainText)
    sub.setStyleSheet('background: transparent; color: #95a2b3; font-size: 11px;')
    sub.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    bottom.addWidget(sub, 1)

    if link_status is not None and link_status.has_warning:
        w_col = '#ff627d' if link_status.kind == 'missing_doc' else '#fcb700'
        drift = QLabel(f'⚠ {link_status.short_label}')
        drift.setTextFormat(Qt.TextFormat.PlainText)
        drift.setStyleSheet(
            f'background: {_hex_to_rgba(w_col, 0.16)}; color: {w_col}; '
            f'border: 1px solid {_hex_to_rgba(w_col, 0.55)}; border-radius: 5px; '
            'padding: 0px 6px; font-size: 10px; font-weight: bold;'
        )
        drift.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        bottom.addWidget(drift)

    if rec.cautions:
        caut = QLabel(f'注意 {len(rec.cautions)}')
        caut.setTextFormat(Qt.TextFormat.PlainText)
        caut.setStyleSheet(
            'background: rgba(255, 207, 112, 0.14); color: #ffcf70; '
            'border: 1px solid rgba(255, 207, 112, 0.45); border-radius: 5px; '
            'padding: 0px 6px; font-size: 10px; font-weight: bold;'
        )
        caut.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        bottom.addWidget(caut)
    outer.addLayout(bottom)
    return row


def _doc_row_widget(
    path: str,
    records: list[Record],
    doc: Original,
    has_index: bool,
    drift_count: int = 0,
) -> QWidget:
    row = QWidget()
    row.setStyleSheet('background: transparent;')
    outer = QVBoxLayout(row)
    outer.setContentsMargins(8, 6, 8, 6)
    outer.setSpacing(3)

    top = QHBoxLayout()
    top.setSpacing(6)
    name = QLabel(path)
    name.setTextFormat(Qt.TextFormat.PlainText)
    name.setStyleSheet('background: transparent; color: #f1f3f6; font-weight: bold; font-size: 13px;')
    name.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    top.addWidget(name, 1)

    if drift_count > 0:
        top.addWidget(_make_pill(f'⚠ 乖離 {drift_count}', '#fcb700'))
    if not has_index:
        badge_text, badge_color = '未変換', '#aab3bf'
    elif records:
        badge_text, badge_color = f'{len(records)}件', '#71ddc1'
    else:
        badge_text, badge_color = '0件', '#8f9baa'
    top.addWidget(_make_pill(badge_text, badge_color))
    outer.addLayout(top)

    non_empty = sum(1 for ln in doc.lines if ln.strip())
    covered = len({
        ln for r in records for ln in range(r.first_line, r.last_line + 1)
        if 1 <= ln <= len(doc.lines) and doc.lines[ln - 1].strip()
    })
    meta = f'{len(doc.lines)}行 · 引用紐づけ {covered}/{non_empty}行' if has_index else f'{len(doc.lines)}行 · 非空行 {non_empty}行'
    sub = QLabel(meta)
    sub.setTextFormat(Qt.TextFormat.PlainText)
    sub.setStyleSheet('background: transparent; color: #95a2b3; font-size: 11px;')
    sub.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    outer.addWidget(sub)
    return row


def _render_coverage_html(
    doc: Original,
    records: list[Record],
    has_index: bool,
    link_statuses: dict[str, RecordLinkStatus] | None = None,
) -> str:
    statuses = link_statuses or {}
    line_owner: dict[int, Record] = {}
    span_starts: dict[int, list[Record]] = {}
    out_of_range: list[Record] = []
    max_ln = len(doc.lines)
    for rec in sorted(records, key=lambda r: (r.first_line, r.last_line)):
        if rec.first_line > max_ln:
            out_of_range.append(rec)
            continue
        span_starts.setdefault(rec.first_line, []).append(rec)
        for ln in range(rec.first_line, min(rec.last_line, max_ln) + 1):
            line_owner[ln] = rec

    blocks: list[str] = []
    current_rows: list[str] = []

    def flush_table():
        if current_rows:
            blocks.append(
                '<table cellspacing="0" cellpadding="0" width="100%" style="border-collapse: collapse;">'
                + ''.join(current_rows)
                + '</table>'
            )
            current_rows.clear()

    def _status_badge_html(sr: Record) -> str:
        st = statuses.get(sr.id)
        if st is None or st.kind == 'synced':
            return '<span style="color:#71ddc1;font-size:11px;margin-left:6px;">● 同期</span>'
        if st.kind == 'shifted':
            return (
                f'<span style="color:#fcb700;font-size:11px;font-weight:bold;margin-left:6px;">'
                f'⚠ 行ズレ (現在 L{st.matched_first_line}–{st.matched_last_line})</span>'
            )
        return '<span style="color:#ff9b91;font-size:11px;font-weight:bold;margin-left:6px;">⚠ 本文乖離</span>'

    for idx, raw_line in enumerate(doc.lines, 1):
        rec = line_owner.get(idx)
        if idx in span_starts:
            flush_table()
            for sr in span_starts[idx]:
                k_label, k_color = KIND_STYLE.get(sr.kind, (sr.kind, '#aab3bf'))
                m_label, _ = MODE_STYLE.get(sr.mode, (sr.mode, '#aab3bf'))
                st = statuses.get(sr.id)
                border_col = '#fcb700' if (st and st.has_warning) else k_color
                blocks.append(
                    f'<div style="margin: 10px 0 3px 0; background: #232b38; border-left: 3px solid {border_col}; '
                    f'padding: 5px 10px; font-size: 12px;">'
                    f'<span style="color: {k_color}; font-weight: bold;">[{escape(k_label)} · {escape(m_label)}]</span> '
                    f'<a href="record:{escape(sr.id)}" style="color: #ffffff; font-weight: bold; text-decoration: none;">'
                    f'{escape(sr.title)} ↗</a> '
                    f'<span style="color: #8f9baa;">(L{sr.first_line}–{sr.last_line} · {len(sr.text):,}字)</span>'
                    f'{_status_badge_html(sr)}'
                    f'</div>'
                )

        if rec is not None:
            k_label, k_color = KIND_STYLE.get(rec.kind, (rec.kind, '#aab3bf'))
            bg = '#1b222d'
            border = f'border-left: 3px solid {k_color};'
            tag_html = f'<span style="color: {k_color}; font-size: 11px;">{escape(k_label)}</span>'
            text_color = '#eef2f7'
        elif not raw_line.strip():
            bg = 'transparent'
            border = 'border-left: 3px solid transparent;'
            tag_html = ''
            text_color = '#5c6675'
        elif has_index:
            bg = '#181c22'
            border = 'border-left: 3px solid #495466;'
            tag_html = '<span style="color: #7c8798; font-size: 11px;">除外</span>'
            text_color = '#7c8798'
        else:
            bg = '#181c22'
            border = 'border-left: 3px solid #495466;'
            tag_html = '<span style="color: #7c8798; font-size: 11px;">未変換</span>'
            text_color = '#c5ccd6'

        escaped_text = escape(raw_line) if raw_line else '&nbsp;'
        current_rows.append(
            f'<tr style="background: {bg};">'
            f'<td width="34" align="right" style="color: #6e7b8c; padding: 3px 8px 3px 4px; '
            f'font-size: 12px; vertical-align: top; {border}">{idx}</td>'
            f'<td width="76" style="padding: 3px 6px; vertical-align: top; white-space: nowrap;">{tag_html}</td>'
            f'<td style="padding: 3px 8px; color: {text_color}; font-size: 13px; '
            f'white-space: pre-wrap;">{escaped_text}</td>'
            f'</tr>'
        )

    flush_table()
    if out_of_range:
        items_html = ''.join(
            f'<div style="margin:4px 0;"><a href="record:{escape(sr.id)}" style="color:#fcb700;font-weight:bold;">'
            f'⚠ {escape(sr.title)} (L{sr.first_line}–{sr.last_line} · 範囲外) ↗</a></div>'
            for sr in out_of_range
        )
        blocks.append(
            '<div style="margin-top:12px;padding:8px 10px;background:#261f16;border:1px solid #8a6427;border-radius:6px;">'
            '<div style="color:#ffcf70;font-weight:bold;font-size:12px;margin-bottom:4px;">'
            '⚠ ドキュメントの行範囲外になった引用レコード</div>'
            f'{items_html}</div>'
        )
    return (
        '<html><body style="margin: 0; padding: 4px; background: #151a21; color: #f1f3f6;">'
        + ''.join(blocks)
        + '</body></html>'
    )


class WorkspacePage(QWidget):
    changed = Signal()

    def __init__(self, settings, path=None):
        super().__init__()
        self.setStyleSheet(_LOCAL_STYLE)
        self.settings = settings
        self.workspace: Workspace | None = None
        self.job = None  # Kept for MainWindow compatibility.
        self._config: WorkspaceConfig | None = None
        self._originals: dict[str, Original] = {}
        self._records_obj: Records | None = None
        self._all_records: list[Record] = []
        self._filtered_records: list[Record] = []
        self._link_statuses: dict[str, RecordLinkStatus] = {}
        self._selected_record_id: str = ''
        self._selected_doc_path: str = ''
        self._doc_editing: bool = False
        self._doc_view_submode: int = 0  # 0: Coverage links (default), 1: Markdown/Text preview
        self._rec_editing: bool = False
        self._cue_editing: bool = False
        self._cue_specs: tuple[FixedCueSpec, ...] = ()

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # --- Top Header Card ---
        header = QFrame()
        header.setObjectName('wsHeader')
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(14, 10, 14, 10)
        header_layout.setSpacing(8)

        top_row = QHBoxLayout()
        top_row.setSpacing(10)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)

        title_line = QHBoxLayout()
        title_line.setSpacing(8)
        self.name = QLabel('ワークスペース未選択')
        self.name.setObjectName('wsTitle')
        self.name.setTextFormat(Qt.TextFormat.PlainText)
        title_line.addWidget(self.name)
        self.target_badge = QLabel()
        self.target_badge.setTextFormat(Qt.TextFormat.PlainText)
        self.target_badge.hide()
        title_line.addWidget(self.target_badge)
        title_line.addStretch(1)
        title_box.addLayout(title_line)

        self.path_label = QLabel('')
        self.path_label.setObjectName('wsPath')
        self.path_label.setTextFormat(Qt.TextFormat.PlainText)
        self.path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        title_box.addWidget(self.path_label)
        top_row.addLayout(title_box, 1)

        self.status_badge = QLabel('未選択')
        self.status_badge.setTextFormat(Qt.TextFormat.PlainText)
        self.status_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top_row.addWidget(self.status_badge, 0, Qt.AlignmentFlag.AlignTop)
        header_layout.addLayout(top_row)

        # Action Toolbar
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.open_btn = QPushButton('開く')
        self.open_btn.clicked.connect(self.choose)
        self.create_btn = QPushButton('新規作成')
        self.create_btn.clicked.connect(self.create)
        self.reload_btn = QPushButton('再読込')
        self.reload_btn.setProperty('primary', True)
        self.reload_btn.clicked.connect(self.reload_workspace)
        self.clear_btn = QPushButton('選択を解除')
        self.clear_btn.clicked.connect(self.clear)

        self.open_docs_btn = QPushButton('フォルダーを開く')
        self.open_docs_btn.clicked.connect(self.open_documents)
        self.open_cfg_btn = QPushButton('workspace.json')
        self.open_cfg_btn.clicked.connect(self.open_config)
        self.open_json_btn = QPushButton('index.json')
        self.open_json_btn.clicked.connect(self.open_records)

        for b in (self.open_btn, self.create_btn, self.reload_btn, self.clear_btn):
            btn_row.addWidget(b)
        btn_row.addStretch(1)
        for b in (self.open_docs_btn, self.open_cfg_btn, self.open_json_btn):
            btn_row.addWidget(b)
        header_layout.addLayout(btn_row)

        self.notice = QLabel()
        self.notice.setTextFormat(Qt.TextFormat.PlainText)
        self.notice.setWordWrap(True)
        self.notice.setStyleSheet('color: #fcb700; font-size: 13px; padding-top: 2px;')
        self.notice.hide()
        header_layout.addWidget(self.notice)
        root.addWidget(header)

        # --- Sub-tabs in user workflow order ---
        self.subtabs = QTabWidget()
        self.subtabs.setObjectName('wsTabs')
        self.subtabs.addTab(self._build_documents_tab(), 'ドキュメント')
        self.subtabs.addTab(self._build_records_tab(), '引用レコード')
        self.tag_settings = TagSettingsWidget()
        self.tag_settings.tags_changed.connect(self._on_tags_changed)
        self.subtabs.addTab(self.tag_settings, 'タグ設定')
        self.subtabs.addTab(self._build_fixed_cues_tab(), '固定台本')
        self.subtabs.addTab(self._build_glossary_tab(), '固有名詞辞書')
        self.subtabs.addTab(self._build_settings_tab(), '面接設定')
        root.addWidget(self.subtabs, 1)

        configured = path if path is not None else settings.storage.value('interview/workspace', '')
        if configured:
            self.select(Workspace(configured), persist=False)
        else:
            self.select(None, persist=False)

    # --- Tab 0: ドキュメント (<ws>/documents/) ---

    def _build_documents_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(8)

        left = QWidget()
        l_layout = QVBoxLayout(left)
        l_layout.setContentsMargins(0, 0, 0, 0)
        l_layout.setSpacing(6)
        doc_btns = QHBoxLayout()
        doc_btns.setSpacing(6)
        self.doc_add_btn = QPushButton('+ 新規ドキュメント')
        self.doc_add_btn.clicked.connect(self._create_document)
        doc_btns.addWidget(self.doc_add_btn, 1)
        l_layout.addLayout(doc_btns)

        self.doc_list = QListWidget()
        self.doc_list.setObjectName('wsList')
        self.doc_list.currentRowChanged.connect(self._show_selected_doc)
        l_layout.addWidget(self.doc_list, 1)
        splitter.addWidget(left)

        right = QFrame()
        right.setObjectName('wsCard')
        r_layout = QVBoxLayout(right)
        r_layout.setContentsMargins(12, 10, 12, 10)
        r_layout.setSpacing(8)

        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(8)
        self.cov_header = QLabel('ドキュメントを選択してください')
        self.cov_header.setObjectName('wsDetailTitle')
        self.cov_header.setTextFormat(Qt.TextFormat.PlainText)
        hdr_row.addWidget(self.cov_header, 1)

        self.doc_del_btn = QPushButton('削除')
        self.doc_del_btn.setObjectName('wsDangerBtn')
        self.doc_del_btn.clicked.connect(self._delete_document)
        self.doc_mode_preview_btn = QPushButton('プレビュー')
        self.doc_mode_preview_btn.setObjectName('wsToggleBtn')
        self.doc_mode_preview_btn.setCheckable(True)
        self.doc_mode_preview_btn.toggled.connect(lambda checked: self._set_doc_view_submode(1 if checked else 0))
        self.doc_open_btn = QPushButton('外部で開く')
        self.doc_open_btn.clicked.connect(self._open_selected_doc_external)
        self.doc_edit_btn = QPushButton('編集')
        self.doc_edit_btn.clicked.connect(lambda: self._set_doc_editing(True))
        self.doc_cancel_btn = QPushButton('キャンセル')
        self.doc_cancel_btn.clicked.connect(self._cancel_doc_edit)
        self.doc_save_btn = QPushButton('保存')
        self.doc_save_btn.setProperty('primary', True)
        self.doc_save_btn.clicked.connect(self._save_selected_doc)

        for b in (
            self.doc_del_btn,
            self.doc_mode_preview_btn,
            self.doc_open_btn,
            self.doc_edit_btn,
            self.doc_cancel_btn,
            self.doc_save_btn,
        ):
            hdr_row.addWidget(b)
        r_layout.addLayout(hdr_row)

        self.cov_meta = QLabel('')
        self.cov_meta.setObjectName('wsMeta')
        self.cov_meta.setTextFormat(Qt.TextFormat.PlainText)
        self.cov_meta.setWordWrap(True)
        r_layout.addWidget(self.cov_meta)

        self.doc_stack = QStackedWidget()
        self.cov_viewer = QTextBrowser()
        self.cov_viewer.setObjectName('wsCoverage')
        self.cov_viewer.setOpenExternalLinks(False)
        self.cov_viewer.setOpenLinks(False)
        self.cov_viewer.anchorClicked.connect(self._on_coverage_anchor_clicked)
        self.doc_preview = QTextBrowser()
        self.doc_preview.setObjectName('wsCoverage')
        self.doc_preview.setOpenExternalLinks(False)
        self.doc_preview.document().setDefaultStyleSheet(
            'body { color: #e6ebf2; font-size: 13px; line-height: 1.65; }'
            'h1, h2, h3, h4 { color: #ffffff; margin-top: 10px; margin-bottom: 6px; }'
            'code { background: #232c38; color: #a9baff; padding: 1px 4px; }'
            'pre { background: #12171e; padding: 8px; border-radius: 6px; }'
            'p { margin: 6px 0; } li { margin: 3px 0; }'
        )
        self.doc_editor = LineNumberPlainTextEdit()
        self.doc_editor.setObjectName('wsExcerpt')
        self.doc_editor.setPlaceholderText('Markdown またはテキスト形式で資料を編集できます…')
        self.doc_stack.addWidget(self.cov_viewer)    # 0: coverage link view (default)
        self.doc_stack.addWidget(self.doc_preview)   # 1: Markdown/Text preview
        self.doc_stack.addWidget(self.doc_editor)    # 2: VSCode-style line-numbered editor
        r_layout.addWidget(self.doc_stack, 1)

        splitter.addWidget(right)
        splitter.setSizes([340, 820])
        layout.addWidget(splitter, 1)
        self._set_doc_editing(False)
        return page

    def _set_doc_view_submode(self, submode: int):
        self._doc_view_submode = submode
        self.doc_mode_preview_btn.blockSignals(True)
        self.doc_mode_preview_btn.setChecked(submode == 1)
        self.doc_mode_preview_btn.blockSignals(False)
        if not self._doc_editing:
            self.doc_stack.setCurrentIndex(submode)

    def _set_doc_editing(self, editing: bool):
        self._doc_editing = editing and bool(self._selected_doc_path)
        self.doc_mode_preview_btn.setVisible(not self._doc_editing)
        self.doc_edit_btn.setVisible(not self._doc_editing)
        self.doc_cancel_btn.setVisible(self._doc_editing)
        self.doc_save_btn.setVisible(self._doc_editing)
        if self._doc_editing:
            self.doc_stack.setCurrentIndex(2)
            self.doc_editor.setFocus()
        else:
            self.doc_stack.setCurrentIndex(self._doc_view_submode)
            self.doc_mode_preview_btn.blockSignals(True)
            self.doc_mode_preview_btn.setChecked(self._doc_view_submode == 1)
            self.doc_mode_preview_btn.blockSignals(False)

    def _cancel_doc_edit(self):
        if self._selected_doc_path in self._originals:
            self.doc_editor.setPlainText('\n'.join(self._originals[self._selected_doc_path].lines))
        self._set_doc_editing(False)

    # --- Tab 1: 引用レコード (<ws>/records/index.json) ---

    def _build_records_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(8)

        filters = QHBoxLayout()
        filters.setSpacing(8)
        self.kind_filter = QComboBox()
        self.kind_filter.setMinimumWidth(135)
        self.kind_filter.currentIndexChanged.connect(self._apply_record_filters)

        self.mode_filter = QComboBox()
        self.mode_filter.addItem('方式: すべて', '')
        self.mode_filter.addItem('固定 (fixed)', 'fixed')
        self.mode_filter.addItem('検索 (searchable)', 'searchable')
        self.mode_filter.currentIndexChanged.connect(self._apply_record_filters)

        self.doc_filter = QComboBox()
        self.doc_filter.setMinimumWidth(145)
        self.doc_filter.currentIndexChanged.connect(self._apply_record_filters)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText('タイトル・要約・本文・IDで絞り込み…')
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(self._apply_record_filters)

        self.warn_only_check = QCheckBox('乖離のみ')
        self.warn_only_check.toggled.connect(self._apply_record_filters)

        self.records_stats = QLabel('')
        self.records_stats.setObjectName('wsMeta')
        self.records_stats.setTextFormat(Qt.TextFormat.PlainText)

        self.rec_open_btn = QPushButton('外部で開く')
        self.rec_open_btn.clicked.connect(self.open_records)
        self.rec_add_btn = QPushButton('+ レコード追加')
        self.rec_add_btn.clicked.connect(self._add_record)

        filters.addWidget(self.kind_filter)
        filters.addWidget(self.mode_filter)
        filters.addWidget(self.doc_filter)
        filters.addWidget(self.search_input, 1)
        filters.addWidget(self.warn_only_check)
        filters.addWidget(self.records_stats)
        filters.addWidget(self.rec_open_btn)
        filters.addWidget(self.rec_add_btn)
        layout.addLayout(filters)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(8)

        self.record_list = QListWidget()
        self.record_list.setObjectName('wsList')
        self.record_list.currentRowChanged.connect(self._show_selected_record)
        splitter.addWidget(self.record_list)

        detail = QFrame()
        detail.setObjectName('wsCard')
        d_layout = QVBoxLayout(detail)
        d_layout.setContentsMargins(14, 12, 14, 12)
        d_layout.setSpacing(8)

        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)
        self.detail_meta = QLabel('')
        self.detail_meta.setObjectName('wsMeta')
        self.detail_meta.setTextFormat(Qt.TextFormat.PlainText)
        self.detail_meta.setWordWrap(True)
        top_bar.addWidget(self.detail_meta, 1)
        self.rec_source_link_btn = QPushButton('')
        self.rec_source_link_btn.setFlat(True)
        self.rec_source_link_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.rec_source_link_btn.setStyleSheet(
            'QPushButton { color: #81d4fa; font-size: 12px; font-weight: bold; padding: 2px 6px; border: 0; }'
            'QPushButton:hover { color: #c4ecff; text-decoration: underline; }'
        )
        self.rec_source_link_btn.clicked.connect(self._jump_to_record_source)
        self.rec_source_link_btn.hide()
        top_bar.addWidget(self.rec_source_link_btn)
        self.rec_del_btn = QPushButton('削除')
        self.rec_del_btn.setObjectName('wsDangerBtn')
        self.rec_del_btn.clicked.connect(self._delete_selected_record)
        self.rec_edit_btn = QPushButton('編集')
        self.rec_edit_btn.clicked.connect(lambda: self._set_record_editing(True))
        self.rec_cancel_btn = QPushButton('キャンセル')
        self.rec_cancel_btn.clicked.connect(self._cancel_record_edit)
        self.rec_save_btn = QPushButton('保存')
        self.rec_save_btn.setProperty('primary', True)
        self.rec_save_btn.clicked.connect(self._save_selected_record)
        for b in (self.rec_del_btn, self.rec_edit_btn, self.rec_cancel_btn, self.rec_save_btn):
            top_bar.addWidget(b)
        d_layout.addLayout(top_bar)

        # Drift warning bar (shown only when a linked record diverges from its source document)
        self.rec_drift_bar = QFrame()
        self.rec_drift_bar.setStyleSheet(
            'QFrame { background: #261f16; border: 1px solid #8a6427; border-radius: 7px; }'
        )
        drift_l = QHBoxLayout(self.rec_drift_bar)
        drift_l.setContentsMargins(10, 7, 10, 7)
        drift_l.setSpacing(8)
        self.rec_drift_label = QLabel('')
        self.rec_drift_label.setTextFormat(Qt.TextFormat.PlainText)
        self.rec_drift_label.setWordWrap(True)
        self.rec_drift_label.setStyleSheet('color: #ffe299; font-size: 12px; border: 0;')
        drift_l.addWidget(self.rec_drift_label, 1)
        self.rec_sync_lines_btn = QPushButton('行番号を自動同期')
        self.rec_sync_lines_btn.clicked.connect(self._repair_sync_lines)
        self.rec_pull_doc_btn = QPushButton('原本の該当行で上書き')
        self.rec_pull_doc_btn.clicked.connect(self._repair_pull_from_doc)
        self.rec_unlink_btn = QPushButton('リンク解除（独立化）')
        self.rec_unlink_btn.clicked.connect(self._repair_unlink_record)
        for b in (self.rec_sync_lines_btn, self.rec_pull_doc_btn, self.rec_unlink_btn):
            drift_l.addWidget(b)
        self.rec_drift_bar.hide()
        d_layout.addWidget(self.rec_drift_bar)

        title_lbl = QLabel('タイトル (title)')
        title_lbl.setObjectName('wsSectionLabel')
        d_layout.addWidget(title_lbl)
        self.detail_title_edit = QLineEdit()
        self.detail_title_edit.setObjectName('wsField')
        d_layout.addWidget(self.detail_title_edit)

        meta_row = QHBoxLayout()
        meta_row.setSpacing(8)
        kind_lbl = QLabel('種別')
        kind_lbl.setObjectName('wsSectionLabel')
        self.rec_kind_combo = QComboBox()
        for k, (k_label, _) in KIND_STYLE.items():
            self.rec_kind_combo.addItem(f'{k_label} ({k})', k)
        mode_lbl = QLabel('注入方式')
        mode_lbl.setObjectName('wsSectionLabel')
        self.rec_mode_combo = QComboBox()
        self.rec_mode_combo.addItem('固定注入 (fixed)', 'fixed')
        self.rec_mode_combo.addItem('検索注入 (searchable)', 'searchable')
        self.rec_locked_check = QCheckBox('再準備から保護')
        meta_row.addWidget(kind_lbl)
        meta_row.addWidget(self.rec_kind_combo, 1)
        meta_row.addWidget(mode_lbl)
        meta_row.addWidget(self.rec_mode_combo, 1)
        meta_row.addWidget(self.rec_locked_check)
        d_layout.addLayout(meta_row)

        sum_hdr = QLabel('要約 (summary)')
        sum_hdr.setObjectName('wsSectionLabel')
        d_layout.addWidget(sum_hdr)
        self.detail_summary_edit = QLineEdit()
        self.detail_summary_edit.setObjectName('wsField')
        self.detail_summary_edit.setPlaceholderText('このレコードの短い要約…')
        d_layout.addWidget(self.detail_summary_edit)

        caut_hdr = QLabel('注意・事実境界 (cautions · 1行1項目)')
        caut_hdr.setStyleSheet('color: #ffcf70; font-size: 12px; font-weight: bold;')
        d_layout.addWidget(caut_hdr)
        self.detail_cautions_edit = QPlainTextEdit()
        self.detail_cautions_edit.setObjectName('wsExcerpt')
        self.detail_cautions_edit.setPlaceholderText('例: 売上への影響は未計測のため断定しない')
        self.detail_cautions_edit.setMaximumHeight(68)
        d_layout.addWidget(self.detail_cautions_edit)

        exc_hdr = QLabel('本文 (text · RAG に注入される内容)')
        exc_hdr.setObjectName('wsSectionLabel')
        d_layout.addWidget(exc_hdr)
        self.detail_excerpt = LineNumberPlainTextEdit()
        self.detail_excerpt.setObjectName('wsExcerpt')
        d_layout.addWidget(self.detail_excerpt, 1)

        splitter.addWidget(detail)
        splitter.setSizes([430, 730])
        layout.addWidget(splitter, 1)
        self._set_record_editing(False)
        return page

    def _set_record_editing(self, editing: bool):
        self._rec_editing = editing and bool(self._selected_record_id)
        for w in (self.detail_title_edit, self.detail_summary_edit, self.detail_cautions_edit, self.detail_excerpt):
            w.setReadOnly(not self._rec_editing)
            w.style().unpolish(w)
            w.style().polish(w)
        self.rec_kind_combo.setEnabled(self._rec_editing)
        self.rec_mode_combo.setEnabled(self._rec_editing)
        self.rec_locked_check.setEnabled(self._rec_editing)
        self.rec_edit_btn.setVisible(not self._rec_editing)
        self.rec_cancel_btn.setVisible(self._rec_editing)
        self.rec_save_btn.setVisible(self._rec_editing)
        if self._rec_editing:
            self.detail_excerpt.setFocus()

    def _cancel_record_edit(self):
        row = self.record_list.currentRow()
        self._set_record_editing(False)
        if row >= 0:
            self._show_selected_record(row)

    # --- Tab 3: 固定台本 (<ws>/cues/*.md) ---

    def _build_fixed_cues_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(8)

        self.cue_list = QListWidget()
        self.cue_list.setObjectName('wsList')
        self.cue_list.currentRowChanged.connect(self._show_selected_cue)
        splitter.addWidget(self.cue_list)

        right = QFrame()
        right.setObjectName('wsCard')
        r_layout = QVBoxLayout(right)
        r_layout.setContentsMargins(14, 12, 14, 12)
        r_layout.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.cue_header = QLabel('固定台本を選択してください')
        self.cue_header.setObjectName('wsDetailTitle')
        self.cue_header.setTextFormat(Qt.TextFormat.PlainText)
        top.addWidget(self.cue_header, 1)
        self.cue_open_btn = QPushButton('外部で開く')
        self.cue_open_btn.clicked.connect(self._open_selected_cue_external)
        self.cue_template_btn = QPushButton('ひな形を挿入')
        self.cue_template_btn.clicked.connect(self._insert_cue_template)
        self.cue_edit_btn = QPushButton('編集')
        self.cue_edit_btn.clicked.connect(lambda: self._set_cue_editing(True))
        self.cue_cancel_btn = QPushButton('キャンセル')
        self.cue_cancel_btn.clicked.connect(self._cancel_cue_edit)
        self.cue_save_btn = QPushButton('保存')
        self.cue_save_btn.setProperty('primary', True)
        self.cue_save_btn.clicked.connect(self._save_selected_cue)
        for b in (self.cue_open_btn, self.cue_template_btn, self.cue_edit_btn, self.cue_cancel_btn, self.cue_save_btn):
            top.addWidget(b)
        r_layout.addLayout(top)

        self.cue_meta = QLabel('')
        self.cue_meta.setObjectName('wsMeta')
        self.cue_meta.setTextFormat(Qt.TextFormat.PlainText)
        self.cue_meta.setWordWrap(True)
        r_layout.addWidget(self.cue_meta)

        self.cue_stack = QStackedWidget()
        self.cue_preview = QTextBrowser()
        self.cue_preview.setObjectName('wsCoverage')
        self.cue_preview.setOpenExternalLinks(False)
        self.cue_preview.document().setDefaultStyleSheet(
            'body { color: #e6ebf2; font-size: 14px; line-height: 1.65; }'
            'h1, h2, h3 { color: #ffffff; margin-top: 8px; margin-bottom: 6px; }'
            'p { margin: 8px 0; } li { margin: 4px 0; }'
        )
        self.cue_editor = LineNumberPlainTextEdit()
        self.cue_editor.setObjectName('wsExcerpt')
        self.cue_editor.setPlaceholderText('そのまま読み上げる固定台本を入力し、「保存」を押してください…')
        self.cue_stack.addWidget(self.cue_preview)   # 0: Markdown preview
        self.cue_stack.addWidget(self.cue_editor)    # 1: Line-numbered editor
        r_layout.addWidget(self.cue_stack, 1)

        splitter.addWidget(right)
        splitter.setSizes([340, 820])
        layout.addWidget(splitter, 1)
        self._set_cue_editing(False)
        return page

    def _set_cue_editing(self, editing: bool):
        spec = self._selected_cue_spec()
        self._cue_editing = editing and spec is not None and self.workspace is not None
        self.cue_edit_btn.setVisible(not self._cue_editing)
        self.cue_template_btn.setVisible(self._cue_editing)
        self.cue_cancel_btn.setVisible(self._cue_editing)
        self.cue_save_btn.setVisible(self._cue_editing)
        if self._cue_editing:
            self.cue_stack.setCurrentIndex(1)
            self.cue_editor.setFocus()
        else:
            self.cue_stack.setCurrentIndex(0)

    def _cancel_cue_edit(self):
        row = self.cue_list.currentRow()
        self._set_cue_editing(False)
        if row >= 0:
            self._show_selected_cue(row)

    # --- Tab 4: 面接設定 (<ws>/workspace.json) ---

    def _build_settings_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)

        cfg_card = QFrame()
        cfg_card.setObjectName('wsCard')
        c_layout = QVBoxLayout(cfg_card)
        c_layout.setContentsMargins(16, 14, 16, 14)
        c_layout.setSpacing(10)

        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(8)
        c_hdr = QLabel('ワークスペース・面接設定 (workspace.json)')
        c_hdr.setObjectName('wsDetailTitle')
        hdr_row.addWidget(c_hdr, 1)
        self.cfg_open_btn = QPushButton('外部で開く')
        self.cfg_open_btn.clicked.connect(self.open_config)
        self.cfg_save_btn = QPushButton('設定を保存')
        self.cfg_save_btn.setProperty('primary', True)
        self.cfg_save_btn.clicked.connect(self._save_settings)
        hdr_row.addWidget(self.cfg_open_btn)
        hdr_row.addWidget(self.cfg_save_btn)
        c_layout.addLayout(hdr_row)

        name_row = QHBoxLayout()
        name_row.setSpacing(12)
        n_col = QVBoxLayout()
        n_lbl = QLabel('ワークスペース表示名 (name)')
        n_lbl.setObjectName('wsSectionLabel')
        self.cfg_name_edit = QLineEdit()
        self.cfg_name_edit.setObjectName('wsField')
        n_col.addWidget(n_lbl)
        n_col.addWidget(self.cfg_name_edit)

        t_col = QVBoxLayout()
        t_lbl = QLabel('応募先 ID (target_id)')
        t_lbl.setObjectName('wsSectionLabel')
        self.cfg_target_edit = QLineEdit()
        self.cfg_target_edit.setObjectName('wsField')
        self.cfg_target_edit.setPlaceholderText('例: niihama-beverage')
        t_col.addWidget(t_lbl)
        t_col.addWidget(self.cfg_target_edit)

        name_row.addLayout(n_col, 2)
        name_row.addLayout(t_col, 1)
        c_layout.addLayout(name_row)

        sit_lbl = QLabel('面接状況 (situation · 全プロンプトに共有される面接の前提)')
        sit_lbl.setObjectName('wsSectionLabel')
        c_layout.addWidget(sit_lbl)
        self.cfg_situation = QPlainTextEdit()
        self.cfg_situation.setObjectName('wsExcerpt')
        self.cfg_situation.setMinimumHeight(110)
        c_layout.addWidget(self.cfg_situation, 1)

        pol_lbl = QLabel('回答方針 (answer_policy · 話し方やトーンの基本方針)')
        pol_lbl.setObjectName('wsSectionLabel')
        c_layout.addWidget(pol_lbl)
        self.cfg_policy = QPlainTextEdit()
        self.cfg_policy.setObjectName('wsExcerpt')
        self.cfg_policy.setMinimumHeight(110)
        c_layout.addWidget(self.cfg_policy, 1)

        layout.addWidget(cfg_card, 1)
        return page

    # --- Tab 5: 固有名詞辞書 (<ws>/glossary.json) ---

    def _build_glossary_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setHandleWidth(8)

        preview_container = QWidget()
        preview_row = QHBoxLayout(preview_container)
        preview_row.setContentsMargins(0, 0, 0, 0)
        preview_row.setSpacing(8)

        stt_card = QFrame()
        stt_card.setObjectName('wsCard')
        s_layout = QVBoxLayout(stt_card)
        s_layout.setContentsMargins(12, 8, 12, 8)
        s_layout.setSpacing(4)
        s_hdr = QLabel('STT 注入プレビュー (initial_prompt)')
        s_hdr.setObjectName('wsSectionLabel')
        self.glossary_prompt_view = QPlainTextEdit()
        self.glossary_prompt_view.setObjectName('wsExcerpt')
        self.glossary_prompt_view.setReadOnly(True)
        self.glossary_prompt_view.setMinimumHeight(76)
        s_layout.addWidget(s_hdr)
        s_layout.addWidget(self.glossary_prompt_view, 1)

        ana_card = QFrame()
        ana_card.setObjectName('wsCard')
        a_layout = QVBoxLayout(ana_card)
        a_layout.setContentsMargins(12, 8, 12, 8)
        a_layout.setSpacing(4)
        a_hdr = QLabel('文章整形器 (Refiner) 注入プレビュー (誤字・固有名詞補正ヒント)')
        a_hdr.setObjectName('wsSectionLabel')
        self.glossary_hints_view = QPlainTextEdit()
        self.glossary_hints_view.setObjectName('wsExcerpt')
        self.glossary_hints_view.setReadOnly(True)
        self.glossary_hints_view.setMinimumHeight(76)
        a_layout.addWidget(a_hdr)
        a_layout.addWidget(self.glossary_hints_view, 1)

        preview_row.addWidget(stt_card, 1)
        preview_row.addWidget(ana_card, 1)
        splitter.addWidget(preview_container)

        list_card = QFrame()
        list_card.setObjectName('wsCard')
        l_layout = QVBoxLayout(list_card)
        l_layout.setContentsMargins(12, 10, 12, 10)
        l_layout.setSpacing(8)

        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.glossary_meta = QLabel('固有名詞・重要語辞書 (glossary.json)')
        self.glossary_meta.setObjectName('wsSectionLabel')
        bar.addWidget(self.glossary_meta, 1)
        self.glossary_add_btn = QPushButton('+ 行を追加')
        self.glossary_add_btn.clicked.connect(self._add_glossary_row)
        self.glossary_del_btn = QPushButton('選択行を削除')
        self.glossary_del_btn.setObjectName('wsDangerBtn')
        self.glossary_del_btn.clicked.connect(self._delete_glossary_row)
        self.glossary_reset_btn = QPushButton('自動抽出に戻す')
        self.glossary_reset_btn.clicked.connect(self._reset_glossary)
        self.glossary_open_btn = QPushButton('外部で開く')
        self.glossary_open_btn.clicked.connect(self._open_glossary_external)
        self.glossary_save_btn = QPushButton('辞書を保存')
        self.glossary_save_btn.setProperty('primary', True)
        self.glossary_save_btn.clicked.connect(self._save_glossary)
        for b in (
            self.glossary_add_btn,
            self.glossary_del_btn,
            self.glossary_reset_btn,
            self.glossary_open_btn,
            self.glossary_save_btn,
        ):
            bar.addWidget(b)
        l_layout.addLayout(bar)

        self.glossary_table = QTableWidget(0, 3)
        self.glossary_table.setObjectName('wsTable')
        self.glossary_table.setHorizontalHeaderLabels(['用語 (term)', '読み (reading)', 'カテゴリ (category)'])
        self.glossary_table.setAlternatingRowColors(True)
        self.glossary_table.verticalHeader().setVisible(False)
        hdr = self.glossary_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        l_layout.addWidget(self.glossary_table, 1)

        splitter.addWidget(list_card)
        splitter.setSizes([145, 475])
        layout.addWidget(splitter, 1)
        return page

    # --- Workspace loading & refreshing ---

    def select(self, ws: Workspace | None, *, persist: bool = True):
        self.workspace = ws
        if persist:
            self.settings.storage.setValue('interview/workspace', str(ws.root) if ws else '')
        self.reload_workspace(emit_change=False)
        self.changed.emit()

    def reload_workspace(self, *, emit_change: bool = True):
        self._config = None
        self._originals = {}
        self._records_obj = None
        self._all_records = []
        self._filtered_records = []
        self._link_statuses = {}
        self.notice.hide()
        self.notice.clear()

        ws = self.workspace
        has_ws = ws is not None
        for b in (
            self.reload_btn, self.clear_btn, self.open_docs_btn, self.open_cfg_btn,
            self.doc_add_btn, self.doc_del_btn, self.doc_open_btn, self.doc_edit_btn, self.doc_save_btn,
            self.rec_add_btn, self.rec_open_btn, self.rec_edit_btn, self.rec_save_btn, self.rec_del_btn,
            self.cfg_open_btn, self.cfg_save_btn,
            self.glossary_add_btn, self.glossary_del_btn, self.glossary_reset_btn, self.glossary_open_btn, self.glossary_save_btn,
        ):
            b.setEnabled(has_ws)
        self.open_json_btn.setEnabled(bool(ws and ws.record_path.is_file()))
        self.rec_open_btn.setEnabled(bool(ws and ws.record_path.is_file()))

        if ws is None:
            self.name.setText('ワークスペース未選択')
            self.path_label.setText('「開く」または「新規作成」でワークスペースを選択してください。')
            self.target_badge.hide()
            self._set_status('未選択', '#aab3bf')
            self._populate_all_views()
            if emit_change:
                self.changed.emit()
            return

        self.path_label.setText(str(ws.root))
        try:
            self._config = ws.config()
            self.name.setText(self._config.name)
            if self._config.target_id:
                self.target_badge.setText(f'target: {self._config.target_id}')
                self.target_badge.setStyleSheet(_pill_style('#8f8dff'))
                self.target_badge.show()
            else:
                self.target_badge.hide()
        except (ValueError, OSError) as exc:
            self.name.setText(ws.root.name)
            self.target_badge.hide()
            self._set_status('設定エラー', '#ff627d')
            self._show_notice(f'workspace.json を読み込めません: {exc}')
            self._populate_all_views()
            if emit_change:
                self.changed.emit()
            return

        try:
            self._originals = ws.originals()
        except (ValueError, OSError) as exc:
            self._set_status('ドキュメントエラー', '#ff627d')
            self._show_notice(str(exc))
            self._populate_all_views()
            if emit_change:
                self.changed.emit()
            return

        if not ws.record_path.is_file():
            self._set_status(f'未変換 · {len(self._originals)}ドキュメント', '#fcb700')
            self._show_notice('records/index.json がまだ作成されていません。外部エージェントで変換するか、「引用レコード」タブから直接追加してください。')
        else:
            try:
                rec_obj = ws.records()
                self._records_obj = rec_obj
                self._all_records = list(rec_obj.records)
                self._link_statuses = {r.id: evaluate_record_link(r, self._originals) for r in self._all_records}
                ws.validate(rec_obj, self._originals, self._config)
                fixed_n = sum(1 for r in self._all_records if r.mode == 'fixed')
                search_n = len(self._all_records) - fixed_n
                drift_n = sum(1 for st in self._link_statuses.values() if st.has_warning)
                if drift_n > 0:
                    self._set_status(
                        f'準備済み · {len(self._originals)}資料 / {len(self._all_records)}件 (固定{fixed_n}・検索{search_n}) · ⚠ 乖離{drift_n}件',
                        '#fcb700',
                    )
                else:
                    self._set_status(
                        f'準備済み · {len(self._originals)}資料 / {len(self._all_records)}件 (固定{fixed_n}・検索{search_n})',
                        '#71ddc1',
                    )
            except (ValueError, OSError) as exc:
                self._set_status('レコード検証エラー', '#fcb700')
                self._show_notice(f'検証エラー: {exc}')

        self._populate_all_views()
        if emit_change:
            self.changed.emit()

    def _set_status(self, text: str, color: str):
        self.status_badge.setText(f'● {text}')
        self.status_badge.setStyleSheet(_pill_style(color, bg_alpha=0.14, border_alpha=0.55))

    def _show_notice(self, text: str):
        self.notice.setText(text)
        self.notice.show()

    def _populate_all_views(self):
        self.subtabs.setTabText(0, f'ドキュメント ({len(self._originals)})')
        self.subtabs.setTabText(1, f'引用レコード ({len(self._all_records)})')
        self.tag_settings.set_workspace(self.workspace)
        en_tags, total_tags = self.tag_settings.tab_badge_counts()
        self.subtabs.setTabText(2, f'タグ設定 ({en_tags}/{total_tags})')

        prev_kind = self.kind_filter.currentData()
        self.kind_filter.blockSignals(True)
        self.kind_filter.clear()
        self.kind_filter.addItem(f'種別: すべて ({len(self._all_records)})', '')
        counts_by_kind: dict[str, int] = {}
        for r in self._all_records:
            counts_by_kind[r.kind] = counts_by_kind.get(r.kind, 0) + 1
        for kind, (label_ja, _) in KIND_STYLE.items():
            n = counts_by_kind.get(kind, 0)
            if n:
                self.kind_filter.addItem(f'{label_ja} ({n})', kind)
        self.kind_filter.setCurrentIndex(max(0, self.kind_filter.findData(prev_kind)))
        self.kind_filter.blockSignals(False)

        prev_doc = self.doc_filter.currentData()
        self.doc_filter.blockSignals(True)
        self.doc_filter.clear()
        self.doc_filter.addItem('出典: すべて', '')
        self.doc_filter.addItem('手動作成のみ', '__manual__')
        for path in self._originals:
            self.doc_filter.addItem(path, path)
        self.doc_filter.setCurrentIndex(max(0, self.doc_filter.findData(prev_doc)))
        self.doc_filter.blockSignals(False)

        self._populate_documents_list()
        self._apply_record_filters()
        self._populate_fixed_cues_list()
        self._populate_settings_view()
        self._populate_glossary_view()

    # --- Documents tab logic ---

    def _populate_documents_list(self):
        self.doc_list.blockSignals(True)
        self.doc_list.clear()
        by_path: dict[str, list[Record]] = {}
        for r in self._all_records:
            if r.path:
                by_path.setdefault(r.path, []).append(r)

        has_index = self._records_obj is not None
        select_row = 0
        for idx, (path, doc) in enumerate(self._originals.items()):
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setSizeHint(QSize(0, 56))
            self.doc_list.addItem(item)
            doc_recs = by_path.get(path, [])
            drift_n = sum(
                1 for r in doc_recs
                if self._link_statuses.get(r.id) is not None and self._link_statuses[r.id].has_warning
            )
            self.doc_list.setItemWidget(item, _doc_row_widget(path, doc_recs, doc, has_index, drift_count=drift_n))
            if path == self._selected_doc_path:
                select_row = idx
        self.doc_list.blockSignals(False)

        if self.doc_list.count():
            self.doc_list.setCurrentRow(select_row)
            self._show_selected_doc(select_row)
        else:
            self._show_selected_doc(-1)

    def _show_selected_doc(self, row: int):
        item = self.doc_list.item(row) if row >= 0 else None
        path = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if not path or path not in self._originals:
            self._selected_doc_path = ''
            self.cov_header.setText('ドキュメントがありません')
            self.cov_meta.setText('')
            self.doc_preview.setPlainText('')
            self.doc_editor.setPlainText('')
            self.cov_viewer.setHtml('')
            self.doc_open_btn.setEnabled(False)
            self.doc_edit_btn.setEnabled(False)
            self.doc_del_btn.setEnabled(False)
            self._set_doc_editing(False)
            return

        self._selected_doc_path = path
        self.doc_open_btn.setEnabled(True)
        self.doc_edit_btn.setEnabled(True)
        self.doc_del_btn.setEnabled(True)
        doc = self._originals[path]
        recs = [r for r in self._all_records if r.path == path]
        has_index = self._records_obj is not None
        non_empty = sum(1 for ln in doc.lines if ln.strip())
        covered = len({
            ln for r in recs for ln in range(r.first_line, r.last_line + 1)
            if 1 <= ln <= len(doc.lines) and doc.lines[ln - 1].strip()
        })

        self.cov_header.setText(path)
        if not has_index:
            self.cov_meta.setText(f'全{len(doc.lines)}行 · 非空行 {non_empty}行（未変換）')
        elif recs:
            self.cov_meta.setText(f'レコード {len(recs)}件 · 引用紐づけ {covered}/{non_empty}行')
        else:
            self.cov_meta.setText(f'レコード 0件 · 全{len(doc.lines)}行')
        raw_text = '\n'.join(doc.lines)
        if path.lower().endswith('.md'):
            self.doc_preview.setMarkdown(raw_text)
        else:
            self.doc_preview.setPlainText(raw_text)
        self.doc_editor.setPlainText(raw_text)
        self.cov_viewer.setHtml(_render_coverage_html(doc, recs, has_index, self._link_statuses))
        self._set_doc_editing(False)

    def _on_coverage_anchor_clicked(self, url: QUrl):
        raw = url.toString()
        if raw.startswith('record:'):
            self.jump_to_record(raw[len('record:'):])

    def jump_to_record(self, record_id: str):
        if not record_id:
            return
        self._selected_record_id = record_id
        self.kind_filter.setCurrentIndex(0)
        self.mode_filter.setCurrentIndex(0)
        self.doc_filter.setCurrentIndex(0)
        self.search_input.clear()
        self.warn_only_check.setChecked(False)
        self._apply_record_filters()
        self.subtabs.setCurrentIndex(1)

    def jump_to_document(self, path: str):
        if not path or path not in self._originals:
            return
        self._selected_doc_path = path
        for row in range(self.doc_list.count()):
            if self.doc_list.item(row).data(Qt.ItemDataRole.UserRole) == path:
                self.doc_list.setCurrentRow(row)
                break
        self._set_doc_view_submode(0)
        self._set_doc_editing(False)
        self.subtabs.setCurrentIndex(0)

    def _open_selected_doc_external(self):
        ws = self.workspace
        if ws is None or not self._selected_doc_path:
            return
        target = ws.documents / self._selected_doc_path
        if target.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def _create_document(self):
        ws = self.workspace
        if ws is None:
            return
        raw_name, ok = QInputDialog.getText(self, '新規ドキュメント作成', 'ファイル名（例: 逆質問メモ.md）')
        if not ok or not raw_name.strip():
            return
        name = raw_name.strip().replace('\\', '/')
        if '/' in name or name in ('.', '..'):
            self._show_notice('ファイル名にパス区切り文字は使用できません。')
            return
        if not name.lower().endswith(('.md', '.txt')):
            name += '.md'
        target = ws.documents / name
        if target.exists():
            self._show_notice(f'同名のドキュメントが既に存在します: {name}')
            return
        try:
            ws.documents.mkdir(parents=True, exist_ok=True)
            target.write_text(f'# {Path(name).stem}\n\n', encoding='utf-8')
            self._selected_doc_path = name
            self.reload_workspace()
            self._set_doc_editing(True)
        except OSError as exc:
            self._show_notice(f'ドキュメントを作成できませんでした: {exc}')

    def _save_selected_doc(self):
        ws = self.workspace
        if ws is None or not self._selected_doc_path:
            return
        target = ws.documents / self._selected_doc_path
        try:
            target.write_text(self.doc_editor.toPlainText(), encoding='utf-8')
            self._set_doc_editing(False)
            self.reload_workspace()
        except OSError as exc:
            self._show_notice(f'ドキュメントを保存できませんでした: {exc}')

    def _delete_document(self):
        ws = self.workspace
        if ws is None or not self._selected_doc_path:
            return
        reply = QMessageBox.question(
            self,
            'ドキュメントの削除',
            f'「{self._selected_doc_path}」を削除しますか？（引用レコードは独立しているため残ります）',
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        target = ws.documents / self._selected_doc_path
        try:
            if target.is_file() and not target.is_symlink():
                target.unlink()
            self._selected_doc_path = ''
            self.reload_workspace()
        except OSError as exc:
            self._show_notice(f'ドキュメントを削除できませんでした: {exc}')

    # --- Records tab logic ---

    def _apply_record_filters(self):
        kind_val = self.kind_filter.currentData() or ''
        mode_val = self.mode_filter.currentData() or ''
        doc_val = self.doc_filter.currentData() or ''
        query = self.search_input.text().strip().casefold()
        warn_only = self.warn_only_check.isChecked()

        filtered = []
        for r in self._all_records:
            if kind_val and r.kind != kind_val:
                continue
            if mode_val and r.mode != mode_val:
                continue
            if doc_val == '__manual__' and r.path:
                continue
            if doc_val and doc_val != '__manual__' and r.path != doc_val:
                continue
            if warn_only:
                st = self._link_statuses.get(r.id)
                if st is None or not st.has_warning:
                    continue
            if query:
                hay = f'{r.id}\n{r.title}\n{r.summary}\n{r.text}\n{r.path}'.casefold()
                if query not in hay:
                    continue
            filtered.append(r)

        self._filtered_records = filtered
        fixed_n = sum(1 for r in filtered if r.mode == 'fixed')
        search_n = len(filtered) - fixed_n
        self.records_stats.setText(f'{len(filtered)}件（固定{fixed_n} / 検索{search_n}）')

        self.record_list.blockSignals(True)
        self.record_list.clear()
        select_row = 0
        for idx, r in enumerate(filtered):
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, r.id)
            item.setSizeHint(QSize(0, 56))
            self.record_list.addItem(item)
            self.record_list.setItemWidget(item, _record_row_widget(r, self._link_statuses.get(r.id)))
            if r.id == self._selected_record_id:
                select_row = idx
        self.record_list.blockSignals(False)

        if filtered:
            self.record_list.setCurrentRow(select_row)
            self._show_selected_record(select_row)
        else:
            self._show_selected_record(-1)

    def _show_selected_record(self, row: int):
        if not (0 <= row < len(self._filtered_records)):
            self._selected_record_id = ''
            self.detail_meta.setText('表示するレコードがありません')
            self.rec_source_link_btn.hide()
            self.rec_drift_bar.hide()
            self.detail_title_edit.setText('')
            self.detail_summary_edit.setText('')
            self.detail_cautions_edit.setPlainText('')
            self.detail_excerpt.setPlainText('')
            self.rec_locked_check.setChecked(False)
            self.rec_edit_btn.setEnabled(False)
            self.rec_save_btn.setEnabled(False)
            self.rec_del_btn.setEnabled(False)
            self._set_record_editing(False)
            return

        rec = self._filtered_records[row]
        self._selected_record_id = rec.id
        has_ws = self.workspace is not None
        self.rec_edit_btn.setEnabled(has_ws)
        self.rec_save_btn.setEnabled(has_ws)
        self.rec_del_btn.setEnabled(has_ws)

        st = self._link_statuses.get(rec.id) or evaluate_record_link(rec, self._originals)
        self.detail_meta.setText(f'ID: {rec.id}  ·  {len(rec.text):,}字  ·  {st.short_label}')
        if rec.path and rec.path in self._originals:
            self.rec_source_link_btn.setText(f'出典: {rec.path} (L{rec.first_line}–{rec.last_line}) ↗')
            self.rec_source_link_btn.show()
        elif rec.path:
            self.rec_source_link_btn.setText(f'出典: {rec.path}（削除済み）')
            self.rec_source_link_btn.show()
        else:
            self.rec_source_link_btn.hide()

        if st.has_warning:
            if st.kind == 'shifted':
                self.rec_drift_label.setText(
                    f'⚠ 行ズレ検知：原本では L{st.matched_first_line}–{st.matched_last_line} に移動しています。'
                )
                self.rec_sync_lines_btn.show()
                self.rec_pull_doc_btn.hide()
            elif st.kind == 'diverged':
                self.rec_drift_label.setText(
                    '⚠ 本文乖離：元ドキュメントの該当行とレコード本文が一致しません。'
                )
                self.rec_sync_lines_btn.hide()
                doc = self._originals.get(rec.path)
                can_pull = bool(doc is not None and 1 <= rec.first_line <= rec.last_line <= len(doc.lines))
                self.rec_pull_doc_btn.setVisible(can_pull)
            else:
                self.rec_drift_label.setText(
                    f'⚠ 原本なし：参照元のドキュメント（{rec.path}）が見つかりません。'
                )
                self.rec_sync_lines_btn.hide()
                self.rec_pull_doc_btn.hide()
            self.rec_unlink_btn.show()
            self.rec_drift_bar.show()
        else:
            self.rec_drift_bar.hide()

        self.detail_title_edit.setText(rec.title)
        self.rec_kind_combo.setCurrentIndex(max(0, self.rec_kind_combo.findData(rec.kind)))
        self.rec_mode_combo.setCurrentIndex(max(0, self.rec_mode_combo.findData(rec.mode)))
        self.rec_locked_check.setChecked(bool(rec.locked))
        self.detail_summary_edit.setText(rec.summary)
        self.detail_cautions_edit.setPlainText('\n'.join(rec.cautions))
        self.detail_excerpt.setPlainText(rec.text)
        self._set_record_editing(False)

    def _jump_to_record_source(self):
        rec = next((r for r in self._all_records if r.id == self._selected_record_id), None)
        if rec is not None and rec.path in self._originals:
            self.jump_to_document(rec.path)

    def _update_selected_record_fields(self, updates: dict):
        ws = self.workspace
        if ws is None or self._config is None or not self._selected_record_id:
            return
        updated_list = [
            (r.model_copy(update=updates) if r.id == self._selected_record_id else r)
            for r in self._all_records
        ]
        glossary_list = self._records_obj.glossary if self._records_obj is not None else []
        try:
            rec_obj = Records(records=updated_list, glossary=glossary_list)
            ws.validate(rec_obj, config=self._config)
            ws.save_records(rec_obj)
            self.reload_workspace()
        except (ValueError, OSError) as exc:
            self._show_notice(f'レコードを更新できませんでした: {exc}')

    def _repair_sync_lines(self):
        rec = next((r for r in self._all_records if r.id == self._selected_record_id), None)
        if rec is None:
            return
        st = self._link_statuses.get(rec.id)
        doc = self._originals.get(rec.path)
        if st is None or st.kind != 'shifted' or doc is None or st.matched_first_line is None or st.matched_last_line is None:
            return
        self._update_selected_record_fields({
            'first_line': st.matched_first_line,
            'last_line': st.matched_last_line,
            'headings': doc.headings(st.matched_first_line),
        })

    def _repair_pull_from_doc(self):
        rec = next((r for r in self._all_records if r.id == self._selected_record_id), None)
        if rec is None:
            return
        doc = self._originals.get(rec.path)
        if doc is None:
            return
        try:
            excerpt = doc.excerpt(rec.first_line, rec.last_line)
        except ValueError as exc:
            self._show_notice(str(exc))
            return
        if not excerpt.strip():
            self._show_notice('原本の該当行が空のため上書きできません。')
            return
        self._update_selected_record_fields({
            'text': excerpt,
            'headings': doc.headings(rec.first_line),
        })

    def _repair_unlink_record(self):
        self._update_selected_record_fields({
            'path': '',
            'first_line': 1,
            'last_line': 1,
            'headings': [],
        })

    def _add_record(self):
        ws = self.workspace
        if ws is None or self._config is None:
            return
        new_id = f'manual-{uuid4().hex[:8]}'
        new_rec = Record(
            id=new_id,
            kind='reverse_question',
            title='新しい逆質問候補',
            summary='',
            cautions=[],
            mode='fixed',
            text='ここに入力した内容が RAG でプロンプトに注入されます。',
            locked=True,
        )
        updated_records = [*self._all_records, new_rec]
        glossary_list = self._records_obj.glossary if self._records_obj is not None else []
        try:
            ws.save_records(Records(records=updated_records, glossary=glossary_list))
            self._selected_record_id = new_id
            # Clear filters so the newly added record is immediately visible
            self.kind_filter.setCurrentIndex(0)
            self.mode_filter.setCurrentIndex(0)
            self.doc_filter.setCurrentIndex(0)
            self.search_input.clear()
            self.reload_workspace()
            self._set_record_editing(True)
        except (ValueError, OSError) as exc:
            self._show_notice(f'レコードを追加できませんでした: {exc}')

    def _save_selected_record(self):
        ws = self.workspace
        if ws is None or self._config is None or not self._selected_record_id:
            return
        title = self.detail_title_edit.text().strip()
        text = self.detail_excerpt.toPlainText().strip()
        if not title or not text:
            self._show_notice('タイトルと本文は必須です。')
            return
        kind = str(self.rec_kind_combo.currentData() or 'experience')
        mode = str(self.rec_mode_combo.currentData() or 'searchable')
        summary = self.detail_summary_edit.text().strip()
        cautions = [ln.strip() for ln in self.detail_cautions_edit.toPlainText().splitlines() if ln.strip()]
        locked = self.rec_locked_check.isChecked()
        target_id = self._config.target_id if kind in TARGET_KINDS else ''
        if kind in TARGET_KINDS and not target_id:
            self._show_notice('企業・求人・志望動機レコードを使うには「面接設定」で応募先 ID (target_id) を設定してください。')
            return

        updated_list: list[Record] = []
        for rec in self._all_records:
            if rec.id == self._selected_record_id:
                updated_list.append(rec.model_copy(update={
                    'kind': kind,
                    'target_id': target_id,
                    'title': title,
                    'summary': summary,
                    'cautions': cautions,
                    'mode': mode,
                    'text': text,
                    'locked': locked,
                }))
            else:
                updated_list.append(rec)

        glossary_list = self._records_obj.glossary if self._records_obj is not None else []
        try:
            rec_obj = Records(records=updated_list, glossary=glossary_list)
            ws.validate(rec_obj, config=self._config)
            ws.save_records(rec_obj)
            self._set_record_editing(False)
            self.reload_workspace()
        except (ValueError, OSError) as exc:
            self._show_notice(f'レコードを保存できませんでした: {exc}')

    def _delete_selected_record(self):
        ws = self.workspace
        if ws is None or not self._selected_record_id:
            return
        target_rec = next((r for r in self._all_records if r.id == self._selected_record_id), None)
        label = target_rec.title if target_rec is not None else self._selected_record_id
        reply = QMessageBox.question(
            self,
            '引用レコードの削除',
            f'引用レコード「{label}」を削除しますか？\nこの操作は取り消せません。',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        updated_list = [r for r in self._all_records if r.id != self._selected_record_id]
        glossary_list = self._records_obj.glossary if self._records_obj is not None else []
        try:
            ws.save_records(Records(records=updated_list, glossary=glossary_list))
            self._selected_record_id = ''
            self._set_record_editing(False)
            self.reload_workspace()
        except (ValueError, OSError) as exc:
            self._show_notice(f'レコードを削除できませんでした: {exc}')

    # --- Fixed cues tab logic ---

    def _populate_fixed_cues_list(self):
        self._cue_specs = fixed_cue_specs_for(self.tag_settings.registry)
        self.cue_list.blockSignals(True)
        self.cue_list.clear()
        ws = self.workspace
        created_count = 0
        for spec in self._cue_specs:
            path = (ws.cues_dir / f'{spec.id}.md') if ws is not None else None
            exists = bool(path is not None and path.is_file() and not path.is_symlink())
            chars = 0
            if exists and path is not None:
                try:
                    chars = len(path.read_text(encoding='utf-8-sig').strip())
                except OSError:
                    exists = False
            if exists:
                created_count += 1
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, spec.id)
            item.setSizeHint(QSize(0, 56))
            self.cue_list.addItem(item)

            row_w = QWidget()
            row_l = QVBoxLayout(row_w)
            row_l.setContentsMargins(8, 6, 8, 6)
            row_l.setSpacing(3)
            top = QHBoxLayout()
            top.setContentsMargins(0, 0, 0, 0)
            top.setSpacing(6)
            badge = _make_pill('作成済み', '#71ddc1') if exists else _make_pill('未作成', '#7f8a99')
            top.addWidget(badge)
            title = QLabel(spec.label)
            title.setTextFormat(Qt.TextFormat.PlainText)
            title.setStyleSheet(
                'color: #ffffff; font-size: 13px; font-weight: bold;'
                if exists else 'color: #7f8a99; font-size: 13px;'
            )
            top.addWidget(title, 1)
            row_l.addLayout(top)
            sub_txt = f'{spec.rel_path} · {chars:,}字' if exists else f'{spec.rel_path}（未作成）'
            sub = QLabel(sub_txt)
            sub.setTextFormat(Qt.TextFormat.PlainText)
            sub.setStyleSheet('color: #8f9baa; font-size: 11px;' if exists else 'color: #677280; font-size: 11px;')
            row_l.addWidget(sub)
            self.cue_list.setItemWidget(item, row_w)
        self.cue_list.blockSignals(False)
        self.subtabs.setTabText(3, f'固定台本 ({created_count}/{len(self._cue_specs)})')
        if self.cue_list.count():
            self.cue_list.setCurrentRow(0)
            self._show_selected_cue(0)
        else:
            self._show_selected_cue(-1)

    def _on_tags_changed(self):
        en_tags, total_tags = self.tag_settings.tab_badge_counts()
        self.subtabs.setTabText(2, f'タグ設定 ({en_tags}/{total_tags})')
        self._populate_fixed_cues_list()
        self.changed.emit()

    def _selected_cue_spec(self) -> FixedCueSpec | None:
        item = self.cue_list.currentItem()
        cue_id = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        return next((s for s in self._cue_specs if s.id == cue_id), None)

    def _show_selected_cue(self, row: int):
        spec = self._cue_specs[row] if 0 <= row < len(self._cue_specs) else None
        ws = self.workspace
        if spec is None or ws is None:
            self.cue_header.setText('固定台本を選択してください')
            self.cue_meta.setText('')
            self.cue_preview.setHtml('')
            self.cue_editor.setPlainText('')
            for b in (self.cue_edit_btn, self.cue_template_btn, self.cue_save_btn, self.cue_open_btn):
                b.setEnabled(False)
            self._set_cue_editing(False)
            return

        path = ws.cues_dir / f'{spec.id}.md'
        exists = path.is_file() and not path.is_symlink()
        self.cue_header.setText(f'固定台本：{spec.label}')
        self.cue_edit_btn.setEnabled(True)
        self.cue_template_btn.setEnabled(True)
        self.cue_save_btn.setEnabled(True)
        self.cue_open_btn.setEnabled(exists)
        if exists:
            try:
                content = path.read_text(encoding='utf-8-sig')
            except OSError as exc:
                self.cue_meta.setText(f'読込エラー: {exc}')
                self.cue_preview.setPlainText('')
                self.cue_editor.setPlainText('')
                self._set_cue_editing(False)
                return
            self.cue_meta.setText(f'ファイル: {spec.rel_path} · 対象タグ: {spec.intent} · {len(content.strip()):,}字（0ms即反映）')
            self.cue_preview.setMarkdown(content)
            self.cue_editor.setPlainText(content)
        else:
            self.cue_meta.setText(f'ファイル: {spec.rel_path}（未作成） · {spec.description}')
            self.cue_preview.setHtml(
                '<div style="padding:14px;color:#9ba8b8;font-size:13px;line-height:1.7;">'
                f'<p style="color:#d0d8e2;font-weight:bold;">{escape(spec.rel_path)} はまだ作成されていません。</p>'
                f'<p>{escape(spec.description)}</p>'
                '<p>右上の「編集」を押して内容を入力し保存してください（編集中に「ひな形を挿入」も使えます）。</p>'
                '</div>'
            )
            self.cue_editor.setPlainText('')
        self._set_cue_editing(False)

    def _insert_cue_template(self):
        spec = self._selected_cue_spec()
        if spec is not None:
            self.cue_editor.setPlainText(spec.template)

    def _save_selected_cue(self):
        spec = self._selected_cue_spec()
        ws = self.workspace
        if spec is None or ws is None:
            return
        content = self.cue_editor.toPlainText()
        path = ws.cues_dir / f'{spec.id}.md'
        try:
            ws.cues_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding='utf-8')
            self._set_cue_editing(False)
            self._populate_fixed_cues_list()
            self.changed.emit()
        except OSError as exc:
            self._show_notice(f'固定台本を保存できませんでした: {exc}')

    def _open_selected_cue_external(self):
        spec = self._selected_cue_spec()
        ws = self.workspace
        if spec is None or ws is None:
            return
        path = ws.cues_dir / f'{spec.id}.md'
        if path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    # --- Settings tab logic ---

    def _populate_settings_view(self):
        if self._config is None:
            self.cfg_name_edit.setText('')
            self.cfg_target_edit.setText('')
            self.cfg_situation.setPlainText('')
            self.cfg_policy.setPlainText('')
            return
        self.cfg_name_edit.setText(self._config.name)
        self.cfg_target_edit.setText(self._config.target_id)
        self.cfg_situation.setPlainText(self._config.situation)
        self.cfg_policy.setPlainText(self._config.answer_policy)

    def _save_settings(self):
        ws = self.workspace
        if ws is None:
            return
        name = self.cfg_name_edit.text().strip()
        if not name:
            self._show_notice('ワークスペース表示名は必須です。')
            return
        new_cfg = WorkspaceConfig(
            name=name,
            target_id=self.cfg_target_edit.text().strip(),
            situation=self.cfg_situation.toPlainText().strip(),
            answer_policy=self.cfg_policy.toPlainText().strip(),
        )
        try:
            ws.save_config(new_cfg)
            self.reload_workspace()
        except (ValueError, OSError) as exc:
            self._show_notice(f'面接設定を保存できませんでした: {exc}')

    # --- Glossary tab logic ---

    def _populate_glossary_view(self):
        ws = self.workspace
        self.glossary_table.setRowCount(0)
        if ws is None:
            self.subtabs.setTabText(4, '固有名詞辞書 (0)')
            self.glossary_prompt_view.setPlainText('')
            self.glossary_hints_view.setPlainText('')
            self.glossary_meta.setText('固有名詞・重要語辞書 (glossary.json)')
            return

        try:
            entries = ws.glossary(self._records_obj)
        except (ValueError, OSError) as exc:
            self._show_notice(f'固有名詞辞書を読み込めませんでした: {exc}')
            entries = ()

        is_standalone = ws.glossary_path.is_file()
        source_note = 'glossary.json（単独保存済み）' if is_standalone else '自動抽出 / レコード辞書（保存で glossary.json を作成）'
        self.subtabs.setTabText(4, f'固有名詞辞書 ({len(entries)})')
        self.glossary_meta.setText(f'固有名詞・重要語辞書 · {len(entries)}語（{source_note}）')
        self.glossary_prompt_view.setPlainText(build_stt_initial_prompt(entries))
        self.glossary_hints_view.setPlainText(' / '.join(format_glossary_hints(entries)))

        for entry in entries:
            self._append_glossary_row(entry.term, entry.reading, entry.category)

    def _append_glossary_row(self, term: str = '', reading: str = '', category: str = 'term'):
        row = self.glossary_table.rowCount()
        self.glossary_table.insertRow(row)
        self.glossary_table.setItem(row, 0, QTableWidgetItem(term))
        self.glossary_table.setItem(row, 1, QTableWidgetItem(reading))
        combo = QComboBox()
        for cat in CATEGORY_PRIORITY:
            combo.addItem(f'{GLOSSARY_CAT_LABELS.get(cat, cat)} ({cat})', cat)
        combo.setCurrentIndex(max(0, combo.findData(category)))
        self.glossary_table.setCellWidget(row, 2, combo)

    def _add_glossary_row(self):
        self._append_glossary_row('', '', 'term')
        self.glossary_table.setCurrentCell(self.glossary_table.rowCount() - 1, 0)

    def _delete_glossary_row(self):
        row = self.glossary_table.currentRow()
        if row >= 0:
            self.glossary_table.removeRow(row)

    def _collect_glossary_entries(self) -> list[GlossaryEntry]:
        entries: list[GlossaryEntry] = []
        for row in range(self.glossary_table.rowCount()):
            term_item = self.glossary_table.item(row, 0)
            read_item = self.glossary_table.item(row, 1)
            cat_widget = self.glossary_table.cellWidget(row, 2)
            term = term_item.text().strip() if term_item is not None else ''
            if not term:
                continue
            reading = read_item.text().strip() if read_item is not None else ''
            category = str(cat_widget.currentData() if isinstance(cat_widget, QComboBox) else 'term')
            entries.append(GlossaryEntry(term=term, reading=reading, category=category))  # type: ignore[arg-type]
        return entries

    def _save_glossary(self):
        ws = self.workspace
        if ws is None:
            return
        try:
            ws.save_glossary(self._collect_glossary_entries())
            self._populate_glossary_view()
            self.changed.emit()
        except (ValueError, OSError) as exc:
            self._show_notice(f'固有名詞辞書を保存できませんでした: {exc}')

    def _reset_glossary(self):
        ws = self.workspace
        if ws is None:
            return
        try:
            ws.reset_glossary()
            self._populate_glossary_view()
            self.changed.emit()
        except (ValueError, OSError) as exc:
            self._show_notice(f'固有名詞辞書をリセットできませんでした: {exc}')

    def _open_glossary_external(self):
        ws = self.workspace
        if ws is None:
            return
        if ws.glossary_path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(ws.glossary_path)))
        elif ws.record_path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(ws.record_path)))

    # --- Workspace Actions ---

    def clear(self):
        self.select(None)

    def create(self):
        name, accepted = QInputDialog.getText(self, 'ワークスペースを作成', '表示名')
        if not accepted or not name.strip():
            return
        config = WorkspaceConfig(name=name.strip())
        try:
            self.select(Workspace.create(workspace_root() / uuid4().hex[:12], config))
            self.open_documents()
        except (ValueError, OSError) as exc:
            self._show_notice(str(exc))

    def choose(self):
        file, _ = QFileDialog.getOpenFileName(
            self, 'ワークスペースを開く', str(workspace_root()), 'workspace.json (workspace.json)',
        )
        if file:
            self.select(Workspace(Path(file).parent))

    def open_documents(self):
        if self.workspace:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.workspace.documents)))

    def open_config(self):
        if self.workspace:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.workspace.config_path)))

    def open_records(self):
        if self.workspace and self.workspace.record_path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.workspace.record_path)))
