"""Standalone answer-pane components supporting pluggable formats and parallel side-by-side streaming."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QSplitter,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .core import Proposal
from .responders import DEFAULT_RESPONDER, get_responder, list_responders


def _render_cue_card_html(payload: dict) -> str:
    blocks: list[str] = []
    hook = payload.get('hook', '')
    if hook:
        blocks.append(
            '<table width="100%" cellspacing="0" cellpadding="10" '
            'style="background:#242d3b;border-left:4px solid #605dff;margin-bottom:10px;">'
            '<tr><td>'
            '<div style="font-size:11px;color:#9da8ff;font-weight:bold;">一言目（話し出し）</div>'
            f'<div style="font-size:20px;font-weight:bold;color:#ffffff;margin-top:4px;">{escape(hook)}</div>'
            '</td></tr></table>'
        )
    steps = payload.get('steps') or []
    if steps:
        rows = []
        for idx, step in enumerate(steps, 1):
            rows.append(
                '<tr>'
                f'<td width="28" valign="top" style="padding:6px 4px 6px 8px;">'
                f'<span style="background:#464b96;color:#ffffff;font-weight:bold;font-size:13px;">&nbsp;{idx}&nbsp;</span>'
                '</td>'
                f'<td valign="top" style="padding:6px 10px 6px 4px;font-size:16px;color:#f1f3f6;">{escape(step)}</td>'
                '</tr>'
            )
        blocks.append(
            '<div style="font-size:11px;color:#aab3bf;font-weight:bold;margin-top:4px;margin-bottom:4px;">話す順</div>'
            '<table width="100%" cellspacing="0" cellpadding="0" '
            'style="background:#19202a;border:1px solid #323e50;margin-bottom:8px;">'
            + ''.join(rows)
            + '</table>'
        )
    caution = payload.get('caution', '')
    if caution:
        blocks.append(
            '<table width="100%" cellspacing="0" cellpadding="8" '
            'style="background:#2d2616;border:1px solid #8a6d1d;margin-top:6px;">'
            '<tr><td>'
            '<span style="color:#fcb700;font-weight:bold;font-size:12px;">注意&nbsp;&nbsp;</span>'
            f'<span style="color:#ffe299;font-size:14px;">{escape(caution)}</span>'
            '</td></tr></table>'
        )
    extras = payload.get('extras') or []
    if extras:
        extra_html = '<br>'.join(escape(line) for line in extras)
        blocks.append(f'<div style="margin-top:8px;color:#c5ccd6;font-size:14px;">{extra_html}</div>')
    return ''.join(blocks)


def _render_keyword_flow_html(payload: dict) -> str:
    blocks: list[str] = []
    flows = payload.get('flows') or []
    if flows:
        flow_rows = []
        for chain in flows:
            pills = []
            for idx, node in enumerate(chain):
                if idx > 0:
                    pills.append('<span style="color:#8f9bb3;font-weight:bold;font-size:17px;">&nbsp;&nbsp;→&nbsp;&nbsp;</span>')
                bg = '#383d7a' if idx == 0 else '#242e3e'
                pills.append(
                    f'<span style="background:{bg};color:#ffffff;font-size:16px;font-weight:bold;">'
                    f'&nbsp;{escape(node)}&nbsp;</span>'
                )
            flow_rows.append(
                '<tr><td style="padding:8px 10px;line-height:180%;">' + ''.join(pills) + '</td></tr>'
            )
        blocks.append(
            '<div style="font-size:11px;color:#9da8ff;font-weight:bold;margin-bottom:4px;">話す流れ</div>'
            '<table width="100%" cellspacing="0" cellpadding="0" '
            'style="background:#19202a;border:1px solid #323e50;margin-bottom:10px;">'
            + ''.join(flow_rows)
            + '</table>'
        )
    chips = payload.get('chips') or []
    if chips:
        chip_html = '&nbsp;&nbsp;'.join(
            '<span style="background:#1c3530;color:#9ef0d8;font-size:14px;font-weight:bold;">'
            f'&nbsp;{escape(chip)}&nbsp;</span>'
            for chip in chips
        )
        blocks.append(
            '<div style="font-size:11px;color:#7fd4bc;font-weight:bold;margin-bottom:4px;">記憶トリガー（数字・固有名詞）</div>'
            '<table width="100%" cellspacing="0" cellpadding="8" '
            'style="background:#162422;border:1px solid #2a544b;margin-bottom:8px;">'
            f'<tr><td style="line-height:170%;">{chip_html}</td></tr></table>'
        )
    ng = payload.get('ng', '')
    if ng:
        blocks.append(
            '<table width="100%" cellspacing="0" cellpadding="8" '
            'style="background:#2d2616;border:1px solid #8a6d1d;margin-top:4px;">'
            '<tr><td>'
            '<span style="color:#fcb700;font-weight:bold;font-size:12px;">NG&nbsp;&nbsp;</span>'
            f'<span style="color:#ffe299;font-size:14px;">{escape(ng)}</span>'
            '</td></tr></table>'
        )
    extras = payload.get('extras') or []
    if extras:
        extra_html = '<br>'.join(escape(line) for line in extras)
        blocks.append(f'<div style="margin-top:8px;color:#c5ccd6;font-size:14px;">{extra_html}</div>')
    return ''.join(blocks)


class AnswerViewHost(QWidget):
    """Single answer display widget switching seamlessly between plain, cue_card, and keyword_flow."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._raw_text = ''
        self._format_id = DEFAULT_RESPONDER
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        layout.addWidget(self.stack)

        self.plain_view = QPlainTextEdit()
        self.plain_view.setObjectName('answer')
        self.plain_view.setReadOnly(True)
        self.rich_view = QTextEdit()
        self.rich_view.setObjectName('answerRich')
        self.rich_view.setReadOnly(True)
        self.rich_view.setStyleSheet('QTextEdit#answerRich { background: #1d242e; border: 0; color: #f1f3f6; }')

        self.stack.addWidget(self.plain_view)
        self.stack.addWidget(self.rich_view)
        self.stack.setCurrentWidget(self.plain_view)

    def clear(self):
        self._raw_text = ''
        self._format_id = DEFAULT_RESPONDER
        self.plain_view.clear()
        self.rich_view.clear()
        self.stack.setCurrentWidget(self.plain_view)

    def setPlainText(self, text: str):
        self._raw_text = text
        self._format_id = DEFAULT_RESPONDER
        self.plain_view.setPlainText(text)
        self.stack.setCurrentWidget(self.plain_view)

    def toPlainText(self) -> str:
        return self._raw_text

    def set_proposal(self, proposal: Proposal | None, *, format_override: str | None = None):
        if proposal is None:
            self.clear()
            return
        text = proposal.text
        self._raw_text = text
        fmt = format_override or proposal.format_id or DEFAULT_RESPONDER
        payload = proposal.payload
        if payload is None and fmt != 'plain' and text.strip():
            try:
                payload = get_responder(fmt).parse(text)
            except ValueError:
                payload = None
        self._format_id = fmt

        if fmt == 'cue_card' and payload:
            self.rich_view.setHtml(_render_cue_card_html(payload))
            self.stack.setCurrentWidget(self.rich_view)
            return
        # Disabled per docs/answer-ux-design.md; _render_keyword_flow_html is kept for reference.
        # if fmt == 'keyword_flow' and payload:
        #     self.rich_view.setHtml(_render_keyword_flow_html(payload))
        #     self.stack.setCurrentWidget(self.rich_view)
        #     return
        self.plain_view.setPlainText(text)
        self.stack.setCurrentWidget(self.plain_view)


class _ParallelPane(QFrame):
    def __init__(self, responder_id: str, title: str, parent=None):
        super().__init__(parent)
        self.responder_id = responder_id
        self.setObjectName('parallelPane')
        self.setStyleSheet(
            'QFrame#parallelPane { background: #1d242e; border: 1px solid #3b4658; border-radius: 8px; }'
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        self.title = QLabel(title)
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setStyleSheet('font-weight: bold; font-size: 14px; color: #ffffff;')
        self.meta = QLabel('待機中')
        self.meta.setTextFormat(Qt.TextFormat.PlainText)
        self.meta.setStyleSheet('font-size: 12px; color: #aab3bf;')
        header.addWidget(self.title)
        header.addStretch()
        header.addWidget(self.meta)
        layout.addLayout(header)

        self.host = AnswerViewHost()
        layout.addWidget(self.host, 1)

        self.sources = QLabel('')
        self.sources.setTextFormat(Qt.TextFormat.PlainText)
        self.sources.setWordWrap(True)
        self.sources.setStyleSheet('font-size: 11px; color: #96a2b4;')
        self.sources.hide()
        layout.addWidget(self.sources)

    def reset(self, status_text: str = '生成中…'):
        self.meta.setText(status_text)
        self.host.clear()
        self.sources.clear()
        self.sources.hide()

    def update_proposal(self, proposal: Proposal):
        self.host.set_proposal(proposal, format_override=self.responder_id)
        if proposal.citations:
            names = [s.title or s.path for s in proposal.citations]
            self.sources.setText('出典: ' + ' / '.join(names))
            self.sources.show()
        else:
            self.sources.hide()

    def set_outcome(self, timing, error: str):
        if error:
            self.meta.setText(f'エラー: {error}')
            return
        if timing is not None:
            first = f'初速 {timing.first_sentence_ms / 1000:.2f}s' if timing.first_sentence_ms is not None else '初速 —'
            self.meta.setText(f'{first} · 完了 {timing.completion_ms / 1000:.2f}s')
        else:
            self.meta.setText('完了')


class ParallelCompareDeck(QWidget):
    """Side-by-side streaming comparison deck for multiple responders running concurrently."""

    def __init__(self, responder_ids: Sequence[str] | None = None, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(8)
        layout.addWidget(self.splitter, 1)
        self.panes: dict[str, _ParallelPane] = {}
        self.configure(responder_ids or tuple(spec.id for spec in list_responders()))

    def configure(self, responder_ids: Sequence[str]):
        while self.splitter.count():
            widget = self.splitter.widget(0)
            widget.setParent(None)
            widget.deleteLater()
        self.panes.clear()
        specs = {spec.id: spec for spec in list_responders()}
        for rid in responder_ids:
            label = specs[rid].label if rid in specs else rid
            pane = _ParallelPane(rid, label)
            self.panes[rid] = pane
            self.splitter.addWidget(pane)
        if self.splitter.count():
            self.splitter.setSizes([300] * self.splitter.count())

    def reset(self, status_text: str = '生成中…'):
        for pane in self.panes.values():
            pane.reset(status_text)

    def update_proposal(self, responder_id: str, proposal: Proposal):
        pane = self.panes.get(responder_id)
        if pane is not None:
            pane.update_proposal(proposal)

    def set_outcome(self, responder_id: str, timing, error: str):
        pane = self.panes.get(responder_id)
        if pane is not None:
            pane.set_outcome(timing, error)
