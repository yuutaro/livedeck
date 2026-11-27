"""Standalone answer-pane widget rendering structured cue_card answers with plain fallback."""

from __future__ import annotations

from html import escape

from PySide6.QtWidgets import (
    QPlainTextEdit,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .core import Proposal
from .responders import DEFAULT_RESPONDER, get_responder


def _render_no_action_html() -> str:
    return (
        '<table width="100%" cellspacing="0" cellpadding="12" '
        'style="background:#1c222b;border-left:4px solid #6b7688;border-top:1px solid #2c3543;'
        'border-right:1px solid #2c3543;border-bottom:1px solid #2c3543;">'
        '<tr><td>'
        '<div style="font-size:12px;color:#aab3bf;font-weight:bold;margin-bottom:4px;">'
        '応答不要（カンペ生成スキップ · 0ms）</div>'
        '<div style="font-size:14px;color:#8c96a6;">'
        '接続確認・感想・面接官の説明など、応募者への新しい質問を含まない発話です。</div>'
        '</td></tr></table>'
    )


def _render_fixed_script_html(text: str) -> str:
    paragraphs = [ln.strip() for ln in text.splitlines() if ln.strip()]
    body_html = ''.join(
        f'<p style="margin:6px 0;font-size:16px;line-height:1.55;color:#f1f3f6;">{escape(p)}</p>'
        for p in paragraphs
    )
    return (
        '<table width="100%" cellspacing="0" cellpadding="12" '
        'style="background:#192826;border-left:4px solid #3fd4b0;border-top:1px solid #2b4a45;'
        'border-right:1px solid #2b4a45;border-bottom:1px solid #2b4a45;">'
        '<tr><td>'
        '<div style="font-size:11px;color:#71ddc1;font-weight:bold;margin-bottom:6px;">'
        '固定カンペ（事前用意・0ms表示）</div>'
        f'{body_html}'
        '</td></tr></table>'
    )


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


class AnswerViewHost(QWidget):
    """Single answer display widget rendering cue_card HTML with plain text fallback."""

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
        if not text.strip() and proposal.intents and all(i == 'no_action' for i in proposal.intents):
            self._format_id = 'no_action'
            self.rich_view.setHtml(_render_no_action_html())
            self.stack.setCurrentWidget(self.rich_view)
            return
        if fmt == 'fixed_script' and text.strip():
            self._format_id = fmt
            self.rich_view.setHtml(_render_fixed_script_html(text))
            self.stack.setCurrentWidget(self.rich_view)
            return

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
        self.plain_view.setPlainText(text)
        self.stack.setCurrentWidget(self.plain_view)
