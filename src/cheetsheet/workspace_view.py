"""Workspace selection and read-only record/coverage inspector for the desktop app."""

from html import escape
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QSize, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFrame, QHBoxLayout, QInputDialog, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit, QPushButton,
    QSizePolicy, QSplitter, QTabWidget, QTextBrowser, QVBoxLayout, QWidget,
)

from .conversation_view import ConversationView
from .fixed_cues import CUES_DIRNAME, FixedCueSpec, fixed_cue_specs_for
from .tag_editor import TagSettingsWidget
from .workspace import Original, Record, Records, Workspace, WorkspaceConfig, workspace_root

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
    'fixed': ('固定', '#8f8dff'),
    'searchable': ('検索', '#5fd4e8'),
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
    font-size: 17px;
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
    padding: 8px 18px;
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
QPlainTextEdit#wsExcerpt {
    background: #151a21;
    border: 1px solid #343f50;
    border-radius: 7px;
    padding: 8px;
    font-size: 13px;
    color: #e6ebf2;
}
QTextBrowser#wsCoverage {
    background: #151a21;
    border: 1px solid #343f50;
    border-radius: 8px;
    padding: 6px;
}
"""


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


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 1] + '…'


def _record_row_widget(rec: Record) -> QWidget:
    row = QWidget()
    row.setStyleSheet('background: transparent;')
    outer = QVBoxLayout(row)
    outer.setContentsMargins(8, 6, 8, 6)
    outer.setSpacing(3)

    top = QHBoxLayout()
    top.setSpacing(6)
    k_label, k_color = KIND_STYLE.get(rec.kind, (rec.kind, '#aab3bf'))
    m_label, m_color = MODE_STYLE.get(rec.mode, (rec.mode, '#aab3bf'))
    top.addWidget(_make_pill(k_label, k_color))
    top.addWidget(_make_pill(m_label, m_color))

    title = QLabel(_truncate(rec.title, 22))
    title.setToolTip(rec.title)
    title.setTextFormat(Qt.TextFormat.PlainText)
    title.setStyleSheet('background: transparent; color: #f1f3f6; font-weight: bold; font-size: 13px;')
    title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    top.addWidget(title, 1)
    outer.addLayout(top)

    sub_text = f'{rec.path} : L{rec.first_line}–{rec.last_line}  ·  {len(rec.text):,}字'
    if rec.locked:
        sub_text += '  ·  ロック'
    elif rec.generated_hash and rec.generated_hash != rec.editable_hash():
        sub_text += '  ·  手修正あり'
    sub = QLabel(sub_text)
    sub.setTextFormat(Qt.TextFormat.PlainText)
    sub.setStyleSheet('background: transparent; color: #95a2b3; font-size: 11px;')
    sub.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    outer.addWidget(sub)
    return row


def _doc_row_widget(path: str, records: list[Record], doc: Original, has_index: bool) -> QWidget:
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

    if not has_index:
        badge_text, badge_color = '未変換', '#aab3bf'
    elif records:
        badge_text, badge_color = f'{len(records)}件', '#71ddc1'
    else:
        badge_text, badge_color = '0件 (除外)', '#fcb700'
    top.addWidget(_make_pill(badge_text, badge_color))
    outer.addLayout(top)

    non_empty = sum(1 for ln in doc.lines if ln.strip())
    covered = len({
        ln for r in records for ln in range(r.first_line, r.last_line + 1)
        if 1 <= ln <= len(doc.lines) and doc.lines[ln - 1].strip()
    })
    if has_index:
        meta = f'{len(doc.lines)}行 · 非空行 {covered}/{non_empty}行をレコード化'
    else:
        meta = f'{len(doc.lines)}行 · 非空行 {non_empty}行'
    sub = QLabel(meta)
    sub.setTextFormat(Qt.TextFormat.PlainText)
    sub.setStyleSheet('background: transparent; color: #95a2b3; font-size: 11px;')
    sub.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    outer.addWidget(sub)
    return row


def _render_coverage_html(doc: Original, records: list[Record], has_index: bool) -> str:
    line_owner: dict[int, Record] = {}
    span_starts: dict[int, Record] = {}
    for rec in sorted(records, key=lambda r: (r.first_line, r.last_line)):
        span_starts[rec.first_line] = rec
        for ln in range(rec.first_line, rec.last_line + 1):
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

    for idx, raw_line in enumerate(doc.lines, 1):
        rec = line_owner.get(idx)
        if idx in span_starts:
            flush_table()
            sr = span_starts[idx]
            k_label, k_color = KIND_STYLE.get(sr.kind, (sr.kind, '#aab3bf'))
            m_label, _ = MODE_STYLE.get(sr.mode, (sr.mode, '#aab3bf'))
            blocks.append(
                f'<div style="margin: 10px 0 3px 0; background: #232b38; border-left: 3px solid {k_color}; '
                f'padding: 5px 10px; font-size: 12px;">'
                f'<span style="color: {k_color}; font-weight: bold;">[{escape(k_label)} · {escape(m_label)}]</span> '
                f'<span style="color: #ffffff; font-weight: bold;">{escape(sr.title)}</span> '
                f'<span style="color: #8f9baa;">(L{sr.first_line}–{sr.last_line} · {len(sr.text):,}字)</span>'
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

        self.open_docs_btn = QPushButton('原本フォルダー')
        self.open_docs_btn.clicked.connect(self.open_documents)
        self.open_cfg_btn = QPushButton('面接設定を開く')
        self.open_cfg_btn.clicked.connect(self.open_config)
        self.open_json_btn = QPushButton('JSONを開く')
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

        # --- Sub-tabs ---
        self.subtabs = QTabWidget()
        self.subtabs.setObjectName('wsTabs')
        self.subtabs.addTab(self._build_records_tab(), '引用レコード')
        self.subtabs.addTab(self._build_coverage_tab(), '原本とカバレッジ')
        self.tag_settings = TagSettingsWidget()
        self.tag_settings.tags_changed.connect(self._on_tags_changed)
        self.subtabs.addTab(self.tag_settings, 'タグ設定')
        self.subtabs.addTab(self._build_fixed_cues_tab(), '固定台本')
        self.subtabs.addTab(self._build_settings_tab(), '面接設定・保存済み会話')
        self.subtabs.addTab(self._build_glossary_tab(), '固有名詞辞書')
        root.addWidget(self.subtabs, 1)

        configured = path if path is not None else settings.storage.value('interview/workspace', '')
        if configured:
            self.select(Workspace(configured), persist=False)
        else:
            self.select(None, persist=False)

    # --- Sub-tab builders ---

    def _build_records_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(8)

        filters = QHBoxLayout()
        filters.setSpacing(8)
        self.kind_filter = QComboBox()
        self.kind_filter.setMinimumWidth(145)
        self.kind_filter.currentIndexChanged.connect(self._apply_record_filters)

        self.mode_filter = QComboBox()
        self.mode_filter.addItem('方式: すべて', '')
        self.mode_filter.addItem('固定 (fixed)', 'fixed')
        self.mode_filter.addItem('検索 (searchable)', 'searchable')
        self.mode_filter.currentIndexChanged.connect(self._apply_record_filters)

        self.doc_filter = QComboBox()
        self.doc_filter.setMinimumWidth(180)
        self.doc_filter.currentIndexChanged.connect(self._apply_record_filters)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText('タイトル・要約・本文・IDで絞り込み…')
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(self._apply_record_filters)

        self.records_stats = QLabel('')
        self.records_stats.setObjectName('wsMeta')
        self.records_stats.setTextFormat(Qt.TextFormat.PlainText)

        filters.addWidget(self.kind_filter)
        filters.addWidget(self.mode_filter)
        filters.addWidget(self.doc_filter)
        filters.addWidget(self.search_input, 1)
        filters.addWidget(self.records_stats)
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
        d_layout.setSpacing(10)

        self.detail_pills = QHBoxLayout()
        self.detail_pills.setSpacing(6)
        self.detail_pills.addStretch(1)
        d_layout.addLayout(self.detail_pills)

        self.detail_title = QLabel('レコードを選択してください')
        self.detail_title.setObjectName('wsDetailTitle')
        self.detail_title.setTextFormat(Qt.TextFormat.PlainText)
        self.detail_title.setWordWrap(True)
        d_layout.addWidget(self.detail_title)

        self.detail_meta = QLabel('')
        self.detail_meta.setObjectName('wsMeta')
        self.detail_meta.setTextFormat(Qt.TextFormat.PlainText)
        self.detail_meta.setWordWrap(True)
        self.detail_meta.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        d_layout.addWidget(self.detail_meta)

        sum_card = QFrame()
        sum_card.setObjectName('wsInnerCard')
        sum_layout = QVBoxLayout(sum_card)
        sum_layout.setContentsMargins(10, 8, 10, 8)
        sum_layout.setSpacing(4)
        sum_hdr = QLabel('要約 (summary)')
        sum_hdr.setObjectName('wsSectionLabel')
        sum_layout.addWidget(sum_hdr)
        self.detail_summary = QLabel('—')
        self.detail_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.detail_summary.setWordWrap(True)
        self.detail_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.detail_summary.setStyleSheet('color: #e6ebf2; font-size: 13px;')
        sum_layout.addWidget(self.detail_summary)
        d_layout.addWidget(sum_card)

        self.caution_card = QFrame()
        self.caution_card.setObjectName('wsInnerCard')
        self.caution_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.caution_card.setStyleSheet(
            'QFrame#wsInnerCard { background: #261f16; border: 1px solid #8a6427; border-radius: 7px; }'
        )
        caut_layout = QVBoxLayout(self.caution_card)
        caut_layout.setContentsMargins(10, 8, 10, 8)
        caut_layout.setSpacing(4)
        caut_hdr = QLabel('注意・事実境界 (cautions)')
        caut_hdr.setStyleSheet('color: #ffcf70; font-size: 12px; font-weight: bold;')
        caut_layout.addWidget(caut_hdr)
        self.detail_cautions = QLabel('')
        self.detail_cautions.setTextFormat(Qt.TextFormat.PlainText)
        self.detail_cautions.setWordWrap(True)
        self.detail_cautions.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.detail_cautions.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.detail_cautions.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.detail_cautions.setStyleSheet('color: #ffe8b8; font-size: 13px;')
        caut_layout.addWidget(self.detail_cautions)
        self.caution_card.hide()
        d_layout.addWidget(self.caution_card)

        exc_hdr = QLabel('原文抜粋 (text)')
        exc_hdr.setObjectName('wsSectionLabel')
        d_layout.addWidget(exc_hdr)
        self.detail_excerpt = QPlainTextEdit()
        self.detail_excerpt.setObjectName('wsExcerpt')
        self.detail_excerpt.setReadOnly(True)
        d_layout.addWidget(self.detail_excerpt, 1)

        splitter.addWidget(detail)
        splitter.setSizes([470, 720])
        layout.addWidget(splitter, 1)
        return page

    def _build_coverage_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(8)

        self.doc_list = QListWidget()
        self.doc_list.setObjectName('wsList')
        self.doc_list.currentRowChanged.connect(self._show_selected_doc)
        splitter.addWidget(self.doc_list)

        right = QFrame()
        right.setObjectName('wsCard')
        r_layout = QVBoxLayout(right)
        r_layout.setContentsMargins(12, 10, 12, 10)
        r_layout.setSpacing(8)

        self.cov_header = QLabel('原本ファイルを選択してください')
        self.cov_header.setObjectName('wsDetailTitle')
        self.cov_header.setTextFormat(Qt.TextFormat.PlainText)
        r_layout.addWidget(self.cov_header)

        self.cov_meta = QLabel('')
        self.cov_meta.setObjectName('wsMeta')
        self.cov_meta.setTextFormat(Qt.TextFormat.PlainText)
        self.cov_meta.setWordWrap(True)
        r_layout.addWidget(self.cov_meta)

        self.cov_viewer = QTextBrowser()
        self.cov_viewer.setObjectName('wsCoverage')
        self.cov_viewer.setOpenExternalLinks(False)
        r_layout.addWidget(self.cov_viewer, 1)

        splitter.addWidget(right)
        splitter.setSizes([380, 810])
        layout.addWidget(splitter, 1)
        return page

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
        self.cue_action_btn = QPushButton('開く')
        self.cue_action_btn.clicked.connect(self._trigger_selected_cue_action)
        self.cue_action_btn.setEnabled(False)
        top.addWidget(self.cue_action_btn)
        r_layout.addLayout(top)

        self.cue_meta = QLabel('')
        self.cue_meta.setObjectName('wsMeta')
        self.cue_meta.setTextFormat(Qt.TextFormat.PlainText)
        self.cue_meta.setWordWrap(True)
        r_layout.addWidget(self.cue_meta)

        self.cue_viewer = QTextBrowser()
        self.cue_viewer.setObjectName('wsCoverage')
        self.cue_viewer.setOpenExternalLinks(False)
        self.cue_viewer.document().setDefaultStyleSheet(
            'body { color: #e6ebf2; font-size: 14px; line-height: 1.65; }'
            'h1, h2, h3 { color: #ffffff; margin-top: 8px; margin-bottom: 6px; }'
            'p { margin: 8px 0; }'
            'li { margin: 4px 0; }'
        )
        r_layout.addWidget(self.cue_viewer, 1)

        splitter.addWidget(right)
        splitter.setSizes([380, 810])
        layout.addWidget(splitter, 1)
        return page

    def _build_settings_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setHandleWidth(8)

        cfg_card = QFrame()
        cfg_card.setObjectName('wsCard')
        c_layout = QVBoxLayout(cfg_card)
        c_layout.setContentsMargins(14, 12, 14, 12)
        c_layout.setSpacing(8)

        c_hdr = QLabel('面接設定 (workspace.json · 閲覧専用)')
        c_hdr.setObjectName('wsSectionLabel')
        c_layout.addWidget(c_hdr)

        self.cfg_target = QLabel('')
        self.cfg_target.setObjectName('wsMeta')
        self.cfg_target.setTextFormat(Qt.TextFormat.PlainText)
        c_layout.addWidget(self.cfg_target)

        sit_lbl = QLabel('面接状況 (situation)')
        sit_lbl.setObjectName('wsSectionLabel')
        c_layout.addWidget(sit_lbl)
        self.cfg_situation = QPlainTextEdit()
        self.cfg_situation.setObjectName('wsExcerpt')
        self.cfg_situation.setReadOnly(True)
        self.cfg_situation.setMaximumHeight(95)
        c_layout.addWidget(self.cfg_situation)

        pol_lbl = QLabel('回答方針 (answer_policy)')
        pol_lbl.setObjectName('wsSectionLabel')
        c_layout.addWidget(pol_lbl)
        self.cfg_policy = QPlainTextEdit()
        self.cfg_policy.setObjectName('wsExcerpt')
        self.cfg_policy.setReadOnly(True)
        self.cfg_policy.setMaximumHeight(95)
        c_layout.addWidget(self.cfg_policy)

        splitter.addWidget(cfg_card)

        conv_card = QFrame()
        conv_card.setObjectName('wsCard')
        conv_layout = QVBoxLayout(conv_card)
        conv_layout.setContentsMargins(6, 6, 6, 6)
        self.conversations = ConversationView()
        conv_layout.addWidget(self.conversations)
        splitter.addWidget(conv_card)
        splitter.setSizes([280, 360])
        layout.addWidget(splitter, 1)
        return page

    def _build_glossary_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)

        prompt_card = QFrame()
        prompt_card.setObjectName('wsCard')
        p_layout = QVBoxLayout(prompt_card)
        p_layout.setContentsMargins(14, 12, 14, 12)
        p_layout.setSpacing(6)
        p_hdr = QLabel('STT 自動生成 initial_prompt（ルールベース）')
        p_hdr.setObjectName('wsSectionLabel')
        p_layout.addWidget(p_hdr)
        self.glossary_prompt_view = QPlainTextEdit()
        self.glossary_prompt_view.setObjectName('wsExcerpt')
        self.glossary_prompt_view.setReadOnly(True)
        self.glossary_prompt_view.setMaximumHeight(82)
        p_layout.addWidget(self.glossary_prompt_view)
        layout.addWidget(prompt_card)

        list_card = QFrame()
        list_card.setObjectName('wsCard')
        l_layout = QVBoxLayout(list_card)
        l_layout.setContentsMargins(14, 12, 14, 12)
        l_layout.setSpacing(6)
        self.glossary_meta = QLabel('固有名詞・重要語辞書 (glossary)')
        self.glossary_meta.setObjectName('wsSectionLabel')
        l_layout.addWidget(self.glossary_meta)
        self.glossary_browser = QTextBrowser()
        self.glossary_browser.setObjectName('wsCoverage')
        self.glossary_browser.setOpenExternalLinks(False)
        l_layout.addWidget(self.glossary_browser, 1)
        layout.addWidget(list_card, 1)
        return page

    # --- Workspace loading & refreshing ---

    def select(self, ws: Workspace | None, *, persist: bool = True):
        self.workspace = ws
        if persist:
            self.settings.storage.setValue('interview/workspace', str(ws.root) if ws else '')
        self.conversations.set_workspace(ws)
        self.reload_workspace(emit_change=False)
        self.changed.emit()

    def reload_workspace(self, *, emit_change: bool = True):
        self._config = None
        self._originals = {}
        self._records_obj = None
        self._all_records = []
        self._filtered_records = []
        self.notice.hide()
        self.notice.clear()

        ws = self.workspace
        has_ws = ws is not None
        for b in (self.reload_btn, self.clear_btn, self.open_docs_btn, self.open_cfg_btn):
            b.setEnabled(has_ws)
        self.open_json_btn.setEnabled(bool(ws and ws.record_path.is_file()))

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
            self._set_status('原本エラー', '#ff627d')
            self._show_notice(str(exc))
            self._populate_all_views()
            if emit_change:
                self.changed.emit()
            return

        if not ws.record_path.is_file():
            self._set_status(f'未変換 · {len(self._originals)}原本', '#fcb700')
            self._show_notice('records/index.json がまだ作成されていません。外部エージェント（ldc-prepare スキル等）で変換後、「再読込」を押してください。')
        else:
            try:
                rec_obj = ws.records()
                self._records_obj = rec_obj
                self._all_records = list(rec_obj.records)
                ws.validate(rec_obj, self._originals, self._config)
                fixed_n = sum(1 for r in self._all_records if r.mode == 'fixed')
                search_n = len(self._all_records) - fixed_n
                self._set_status(
                    f'準備済み · {len(self._originals)}原本 / {len(self._all_records)}件 (固定{fixed_n}・検索{search_n})',
                    '#71ddc1',
                )
            except (ValueError, OSError) as exc:
                self._set_status('整合エラー（要再変換）', '#fcb700')
                self._show_notice(f'検証エラー: {exc}')

        self._populate_all_views()
        self.conversations.refresh()
        if emit_change:
            self.changed.emit()

    def _set_status(self, text: str, color: str):
        self.status_badge.setText(f'● {text}')
        self.status_badge.setStyleSheet(_pill_style(color, bg_alpha=0.14, border_alpha=0.55))

    def _show_notice(self, text: str):
        self.notice.setText(text)
        self.notice.show()

    def _populate_all_views(self):
        # Tab titles with counts
        self.subtabs.setTabText(0, f'引用レコード ({len(self._all_records)})')
        self.subtabs.setTabText(1, f'原本とカバレッジ ({len(self._originals)})')
        self.tag_settings.set_workspace(self.workspace)
        en_tags, total_tags = self.tag_settings.tab_badge_counts()
        self.subtabs.setTabText(2, f'タグ設定 ({en_tags}/{total_tags})')

        # Filters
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
        self.doc_filter.addItem('原本: すべて', '')
        for path in self._originals:
            self.doc_filter.addItem(path, path)
        self.doc_filter.setCurrentIndex(max(0, self.doc_filter.findData(prev_doc)))
        self.doc_filter.blockSignals(False)

        self._apply_record_filters()
        self._populate_coverage_list()
        self._populate_fixed_cues_list()
        self._populate_settings_view()
        self._populate_glossary_view()

    def _apply_record_filters(self):
        kind_val = self.kind_filter.currentData() or ''
        mode_val = self.mode_filter.currentData() or ''
        doc_val = self.doc_filter.currentData() or ''
        query = self.search_input.text().strip().casefold()

        filtered = []
        for r in self._all_records:
            if kind_val and r.kind != kind_val:
                continue
            if mode_val and r.mode != mode_val:
                continue
            if doc_val and r.path != doc_val:
                continue
            if query:
                hay = f'{r.id}\n{r.title}\n{r.summary}\n{r.text}\n{r.path}'.casefold()
                if query not in hay:
                    continue
            filtered.append(r)

        self._filtered_records = filtered
        fixed_chars = sum(len(r.text) for r in filtered if r.mode == 'fixed')
        fixed_n = sum(1 for r in filtered if r.mode == 'fixed')
        search_n = len(filtered) - fixed_n
        self.records_stats.setText(f'表示 {len(filtered)}件 · 固定 {fixed_n}件 ({fixed_chars:,}字) / 検索 {search_n}件')

        self.record_list.blockSignals(True)
        self.record_list.clear()
        for r in filtered:
            item = QListWidgetItem()
            item.setSizeHint(QSize(0, 56))
            self.record_list.addItem(item)
            self.record_list.setItemWidget(item, _record_row_widget(r))
        self.record_list.blockSignals(False)

        if filtered:
            self.record_list.setCurrentRow(0)
            self._show_selected_record(0)
        else:
            self._show_selected_record(-1)

    def _clear_detail_pills(self):
        while self.detail_pills.count() > 1:
            item = self.detail_pills.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()

    def _show_selected_record(self, row: int):
        self._clear_detail_pills()
        if not (0 <= row < len(self._filtered_records)):
            self.detail_title.setText('表示するレコードがありません')
            self.detail_meta.setText('')
            self.detail_summary.setText('—')
            self.detail_cautions.setText('')
            self.caution_card.hide()
            self.detail_excerpt.setPlainText('')
            return

        rec = self._filtered_records[row]
        k_label, k_color = KIND_STYLE.get(rec.kind, (rec.kind, '#aab3bf'))
        m_label, m_color = MODE_STYLE.get(rec.mode, (rec.mode, '#aab3bf'))

        pills = [
            _make_pill(f'{k_label} ({rec.kind})', k_color),
            _make_pill(f'{m_label} ({rec.mode})', m_color),
        ]
        if rec.cautions:
            pills.append(_make_pill(f'注意 {len(rec.cautions)}件', '#ffcf70'))
        if rec.target_id:
            pills.append(_make_pill(f'target: {rec.target_id}', '#f5a97f'))
        if rec.locked:
            pills.append(_make_pill('ロック保護', '#fcb700'))
        elif rec.generated_hash and rec.generated_hash != rec.editable_hash():
            pills.append(_make_pill('手修正あり', '#fcb700'))
        else:
            pills.append(_make_pill('自動生成', '#95a2b3'))

        for idx, pill in enumerate(pills):
            self.detail_pills.insertWidget(idx, pill)

        self.detail_title.setText(rec.title)
        heading_trail = ' › '.join(rec.headings) if rec.headings else '(見出しなし)'
        self.detail_meta.setText(
            f'原本: {rec.path}  (L{rec.first_line}–{rec.last_line} · {len(rec.text):,}字)\n'
            f'見出し階層: {heading_trail}\n'
            f'ID: {rec.id}'
        )
        self.detail_summary.setText(rec.summary if rec.summary.strip() else '（要約なし）')
        if rec.cautions:
            self.detail_cautions.setText('\n'.join(f'• {c}' for c in rec.cautions))
            est_lines = sum(max(1, (len(c) + 34) // 35) for c in rec.cautions)
            self.detail_cautions.setMinimumHeight(est_lines * 22 + 6)
            self.caution_card.show()
        else:
            self.detail_cautions.setText('')
            self.detail_cautions.setMinimumHeight(0)
            self.caution_card.hide()
        self.detail_excerpt.setPlainText(rec.text)

    def _populate_coverage_list(self):
        self.doc_list.blockSignals(True)
        self.doc_list.clear()
        by_path: dict[str, list[Record]] = {}
        for r in self._all_records:
            by_path.setdefault(r.path, []).append(r)

        has_index = self._records_obj is not None
        for path, doc in self._originals.items():
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setSizeHint(QSize(0, 56))
            self.doc_list.addItem(item)
            self.doc_list.setItemWidget(item, _doc_row_widget(path, by_path.get(path, []), doc, has_index))
        self.doc_list.blockSignals(False)

        if self.doc_list.count():
            self.doc_list.setCurrentRow(0)
            self._show_selected_doc(0)
        else:
            self._show_selected_doc(-1)

    def _show_selected_doc(self, row: int):
        item = self.doc_list.item(row) if row >= 0 else None
        path = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if not path or path not in self._originals:
            self.cov_header.setText('原本ファイルがありません')
            self.cov_meta.setText('')
            self.cov_viewer.setHtml('')
            return

        doc = self._originals[path]
        recs = [r for r in self._all_records if r.path == path]
        has_index = self._records_obj is not None
        non_empty = sum(1 for ln in doc.lines if ln.strip())
        covered = len({
            ln for r in recs for ln in range(r.first_line, r.last_line + 1)
            if 1 <= ln <= len(doc.lines) and doc.lines[ln - 1].strip()
        })
        excluded = non_empty - covered

        self.cov_header.setText(path)
        if not has_index:
            self.cov_meta.setText(f'全{len(doc.lines)}行 · 非空行 {non_empty}行 · sha256: {doc.sha256[:12]}… （未変換）')
        elif recs:
            self.cov_meta.setText(
                f'レコード {len(recs)}件 · 非空行 {covered}/{non_empty}行カバー（見出し・リード等 {excluded}行除外） · '
                f'sha256: {doc.sha256[:12]}…'
            )
        else:
            self.cov_meta.setText(
                f'レコード 0件（全{non_empty}非空行を除外：重複資料などの対象外ファイル） · '
                f'sha256: {doc.sha256[:12]}…'
            )
        self.cov_viewer.setHtml(_render_coverage_html(doc, recs, has_index))

    def _populate_fixed_cues_list(self):
        self._cue_specs: tuple[FixedCueSpec, ...] = fixed_cue_specs_for(self.tag_settings.registry)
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
            self.cue_header.setText('ワークスペースを選択してください')
            self.cue_meta.setText('')
            self.cue_viewer.setHtml('')
            self.cue_action_btn.setEnabled(False)
            return

        path = ws.cues_dir / f'{spec.id}.md'
        exists = path.is_file() and not path.is_symlink()
        self.cue_header.setText(f'固定台本：{spec.label}')
        self.cue_action_btn.setEnabled(True)
        if exists:
            try:
                content = path.read_text(encoding='utf-8-sig')
            except OSError as exc:
                self.cue_meta.setText(f'読込エラー: {exc}')
                self.cue_viewer.setPlainText('')
                return
            self.cue_action_btn.setText('エディタで開く')
            self.cue_meta.setText(
                f'ファイル: {spec.rel_path} · 対象タグ: {spec.intent} · {len(content.strip()):,}字（編集は再準備不要で即反映）'
            )
            self.cue_viewer.setMarkdown(content)
        else:
            self.cue_action_btn.setText('ひな形を作成')
            self.cue_meta.setText(f'ファイル: {spec.rel_path}（未作成） · 対象タグ: {spec.intent}')
            self.cue_viewer.setHtml(
                '<div style="padding:14px;color:#9ba8b8;font-size:13px;line-height:1.7;">'
                f'<p style="color:#d0d8e2;font-weight:bold;">{escape(spec.rel_path)} はまだ作成されていません。</p>'
                f'<p>{escape(spec.description)}</p>'
                f'<p>右上の「ひな形を作成」を押すと <code>{escape(CUES_DIRNAME)}/{escape(spec.id)}.md</code> '
                'を作成し、すぐに編集できます。</p>'
                '</div>'
            )

    def _trigger_selected_cue_action(self):
        spec = self._selected_cue_spec()
        ws = self.workspace
        if spec is None or ws is None:
            return
        path = ws.cues_dir / f'{spec.id}.md'
        if not path.is_file():
            try:
                ws.cues_dir.mkdir(parents=True, exist_ok=True)
                path.write_text(spec.template, encoding='utf-8')
            except OSError as exc:
                self._show_notice(f'固定台本を作成できませんでした: {exc}')
                return
            self._populate_fixed_cues_list()
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _populate_settings_view(self):
        if self._config is None:
            self.cfg_target.setText('応募先 ID (target_id): —')
            self.cfg_situation.setPlainText('')
            self.cfg_policy.setPlainText('')
            return
        self.cfg_target.setText(f'応募先 ID (target_id): {self._config.target_id or "（未設定）"}')
        self.cfg_situation.setPlainText(self._config.situation)
        self.cfg_policy.setPlainText(self._config.answer_policy)

    def _populate_glossary_view(self):
        if self._records_obj is None:
            self.subtabs.setTabText(5, '固有名詞辞書 (0)')
            self.glossary_prompt_view.setPlainText('')
            self.glossary_meta.setText('固有名詞・重要語辞書 (glossary)')
            self.glossary_browser.setHtml(
                '<div style="color:#8f9baa;padding:12px;">records/index.json が準備されると表示されます。</div>'
            )
            return

        entries = self._records_obj.effective_glossary()
        is_explicit = bool(self._records_obj.glossary)
        self.subtabs.setTabText(5, f'固有名詞辞書 ({len(entries)})')
        source_note = '準備時に確定済み' if is_explicit else 'ルールベース自動抽出（フォールバック）'
        self.glossary_meta.setText(f'固有名詞・重要語辞書 · {len(entries)}語（{source_note}）')
        self.glossary_prompt_view.setPlainText(self._records_obj.stt_initial_prompt())

        cat_style = {
            'company': ('企業', '#f5a97f'),
            'person': ('人物', '#81d4fa'),
            'organization': ('組織', '#a9baff'),
            'product': ('商品・計画', '#71ddc1'),
            'place': ('地名・店舗', '#c2db89'),
            'term': ('専門語・略語', '#f5df83'),
            'other': ('その他', '#aab3bf'),
        }
        rows = [
            '<table width="100%" cellspacing="0" cellpadding="6" style="border-collapse:collapse;font-size:13px;">',
            '<tr style="color:#9ba8b8;border-bottom:1px solid #343f50;text-align:left;">'
            '<th>カテゴリ</th><th>用語</th><th>読み</th></tr>',
        ]
        for entry in entries:
            c_label, c_color = cat_style.get(entry.category, (entry.category, '#aab3bf'))
            rows.append(
                f'<tr style="border-bottom:1px solid #232c38;">'
                f'<td style="color:{c_color};font-weight:bold;white-space:nowrap;">{escape(c_label)}</td>'
                f'<td style="color:#ffffff;font-weight:bold;">{escape(entry.term)}</td>'
                f'<td style="color:#aab3bf;">{escape(entry.reading or "—")}</td>'
                f'</tr>'
            )
        rows.append('</table>')
        self.glossary_browser.setHtml(''.join(rows))

    # --- Actions ---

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
