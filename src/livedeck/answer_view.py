"""Standalone answer-pane widget rendering all 6 response modes with tag-color accent sync."""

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
from .i18n import tr
from .responders import DEFAULT_RESPONDER, get_responder
from .taxonomy import DEFAULT_TAG_REGISTRY, HEX_COLOR_RE, TagRegistry, localized_tag_label

_DEFAULT_ACCENT = '#8f8dff'


def _safe_color(color: str) -> str:
    return color if HEX_COLOR_RE.fullmatch(color) else _DEFAULT_ACCENT


def _render_no_action_html() -> str:
    return (
        '<table width="100%" cellspacing="0" cellpadding="12" '
        'style="background:#1c222b;border-left:4px solid #6b7688;border-top:1px solid #2c3543;'
        'border-right:1px solid #2c3543;border-bottom:1px solid #2c3543;">'
        '<tr><td>'
        '<div style="font-size:12px;color:#aab3bf;font-weight:bold;margin-bottom:4px;">'
        f'{escape(tr("answer.no_action_title"))}</div>'
        '<div style="font-size:14px;color:#8c96a6;">'
        f'{escape(tr("answer.no_action_body"))}</div>'
        '</td></tr></table>'
    )


def _render_fixed_phrase_html(text: str, label: str, accent: str) -> str:
    col = _safe_color(accent)
    hdr = tr('answer.fixed_phrase_header')
    eyebrow = f'{escape(label)} · {escape(hdr)}' if label else escape(hdr)
    paragraphs = [ln.strip() for ln in text.splitlines() if ln.strip()]
    body_html = ''.join(
        f'<div style="font-size:19px;font-weight:bold;line-height:1.5;color:#ffffff;margin-top:4px;">{escape(p)}</div>'
        for p in paragraphs
    )
    return (
        '<table width="100%" cellspacing="0" cellpadding="14" '
        f'style="background:#1e2632;border-left:4px solid {col};border-top:1px solid #323e50;'
        'border-right:1px solid #323e50;border-bottom:1px solid #323e50;">'
        '<tr><td>'
        f'<div style="font-size:11px;color:{col};font-weight:bold;margin-bottom:6px;">{eyebrow}</div>'
        f'{body_html}'
        '</td></tr></table>'
    )


def _render_fixed_script_html(text: str, label: str, accent: str) -> str:
    col = _safe_color(accent)
    hdr = tr('answer.fixed_script_header')
    eyebrow = f'{escape(label)} · {escape(hdr)}' if label else escape(hdr)
    paragraphs = [ln.strip() for ln in text.splitlines() if ln.strip()]
    body_html = ''.join(
        f'<p style="margin:6px 0;font-size:16px;line-height:1.55;color:#f1f3f6;">{escape(p)}</p>'
        for p in paragraphs
    )
    return (
        '<table width="100%" cellspacing="0" cellpadding="12" '
        f'style="background:#19252b;border-left:4px solid {col};border-top:1px solid #2d3e4a;'
        'border-right:1px solid #2d3e4a;border-bottom:1px solid #2d3e4a;">'
        '<tr><td>'
        f'<div style="font-size:11px;color:{col};font-weight:bold;margin-bottom:6px;">{eyebrow}</div>'
        f'{body_html}'
        '</td></tr></table>'
    )


def _render_caution_box(caution: str, title: str | None = None) -> str:
    resolved_title = title if title is not None else tr('answer.caution_label')
    return (
        '<table width="100%" cellspacing="0" cellpadding="7" '
        'style="background:#1a2028;border:1px solid #262e3b;border-left:3px solid #8a7340;margin-top:10px;">'
        '<tr><td style="line-height:1.45;">'
        f'<span style="color:#c9a85c;font-weight:bold;font-size:11px;letter-spacing:0.3px;">{escape(resolved_title)}&nbsp;&nbsp;</span>'
        f'<span style="color:#c4cbd6;font-size:13px;">{escape(caution)}</span>'
        '</td></tr></table>'
    )


def _render_strategy_card_html(payload: dict, accent: str = _DEFAULT_ACCENT) -> str:
    col = _safe_color(accent)
    blocks: list[str] = []
    strategy = payload.get('strategy') or payload.get('hook') or ''
    if strategy:
        blocks.append(
            '<table width="100%" cellspacing="0" cellpadding="13" '
            f'style="background:#212936;border:1px solid #2c3647;border-left:4px solid {col};margin-bottom:12px;">'
            '<tr><td>'
            f'<div style="font-size:11px;color:{col};font-weight:bold;letter-spacing:0.4px;">{escape(tr("answer.strategy_heading"))}</div>'
            f'<div style="font-size:20px;font-weight:bold;line-height:1.45;color:#ffffff;margin-top:6px;">{escape(strategy)}</div>'
            '</td></tr></table>'
        )
    points = payload.get('points') or payload.get('steps') or []
    if points:
        rows = []
        for idx, point in enumerate(points, 1):
            border_bottom = 'border-bottom:1px solid #242d3a;' if idx < len(points) else ''
            rows.append(
                '<tr>'
                f'<td width="30" valign="top" style="padding:9px 4px 9px 10px;{border_bottom}">'
                f'<span style="background:#232c39;color:{col};border:1px solid #344154;'
                f'font-weight:bold;font-size:12px;">&nbsp;{idx}&nbsp;</span>'
                '</td>'
                f'<td valign="top" style="padding:8px 12px 9px 6px;font-size:16px;line-height:1.5;color:#edf1f7;{border_bottom}">{escape(point)}</td>'
                '</tr>'
            )
        blocks.append(
            f'<div style="font-size:11px;color:#8b97a8;font-weight:bold;margin-top:2px;margin-bottom:5px;letter-spacing:0.3px;">{escape(tr("answer.strategy_points_heading"))}</div>'
            '<table width="100%" cellspacing="0" cellpadding="0" '
            'style="background:#1a2029;border:1px solid #293241;border-collapse:collapse;margin-bottom:6px;">'
            + ''.join(rows)
            + '</table>'
        )
    caution = payload.get('caution', '')
    if caution:
        blocks.append(_render_caution_box(caution))
    extras = payload.get('extras') or []
    if extras:
        extra_html = '<br>'.join(escape(line) for line in extras)
        blocks.append(f'<div style="margin-top:8px;color:#c5ccd6;font-size:14px;">{extra_html}</div>')
    return ''.join(blocks)


def _render_cue_card_html(payload: dict, accent: str = _DEFAULT_ACCENT) -> str:
    col = _safe_color(accent)
    blocks: list[str] = []
    hook = payload.get('hook', '')
    if hook:
        blocks.append(
            '<table width="100%" cellspacing="0" cellpadding="13" '
            f'style="background:#212936;border:1px solid #2c3647;border-left:4px solid {col};margin-bottom:12px;">'
            '<tr><td>'
            f'<div style="font-size:11px;color:{col};font-weight:bold;letter-spacing:0.4px;">{escape(tr("answer.cue_hook_heading"))}</div>'
            f'<div style="font-size:21px;font-weight:bold;line-height:1.45;color:#ffffff;margin-top:6px;">{escape(hook)}</div>'
            '</td></tr></table>'
        )
    steps = payload.get('steps') or []
    if steps:
        rows = []
        for idx, step in enumerate(steps, 1):
            border_bottom = 'border-bottom:1px solid #242d3a;' if idx < len(steps) else ''
            rows.append(
                '<tr>'
                f'<td width="30" valign="top" style="padding:9px 4px 9px 10px;{border_bottom}">'
                f'<span style="background:#232c39;color:{col};border:1px solid #344154;'
                f'font-weight:bold;font-size:12px;">&nbsp;{idx}&nbsp;</span>'
                '</td>'
                f'<td valign="top" style="padding:8px 12px 9px 6px;font-size:16px;line-height:1.5;color:#edf1f7;{border_bottom}">{escape(step)}</td>'
                '</tr>'
            )
        blocks.append(
            f'<div style="font-size:11px;color:#8b97a8;font-weight:bold;margin-top:2px;margin-bottom:5px;letter-spacing:0.3px;">{escape(tr("answer.cue_steps_heading"))}</div>'
            '<table width="100%" cellspacing="0" cellpadding="0" '
            'style="background:#1a2029;border:1px solid #293241;border-collapse:collapse;margin-bottom:6px;">'
            + ''.join(rows)
            + '</table>'
        )
    caution = payload.get('caution', '')
    if caution:
        blocks.append(_render_caution_box(caution))
    extras = payload.get('extras') or []
    if extras:
        extra_html = '<br>'.join(escape(line) for line in extras)
        blocks.append(f'<div style="margin-top:8px;color:#c5ccd6;font-size:14px;">{extra_html}</div>')
    return ''.join(blocks)


def _render_knowledge_card_html(payload: dict, accent: str = '#c9a7ff') -> str:
    col = _safe_color(accent)
    blocks: list[str] = []
    conclusion = payload.get('conclusion', '')
    if conclusion:
        blocks.append(
            '<table width="100%" cellspacing="0" cellpadding="10" '
            f'style="background:#222838;border-left:4px solid {col};margin-bottom:10px;">'
            '<tr><td>'
            f'<div style="font-size:11px;color:{col};font-weight:bold;">{escape(tr("answer.conclusion_heading"))}</div>'
            f'<div style="font-size:18px;font-weight:bold;color:#ffffff;margin-top:4px;">{escape(conclusion)}</div>'
            '</td></tr></table>'
        )

    flow = payload.get('flow') or []
    if flow:
        blocks.append(
            f'<div style="font-size:11px;color:{col};font-weight:bold;margin-top:4px;margin-bottom:6px;">'
            f'{escape(tr("answer.flow_heading"))}</div>'
        )
        for idx, step in enumerate(flow, 1):
            title = escape(step.get('title', ''))
            note = escape(step.get('note', ''))
            note_html = (
                f'&nbsp;&nbsp;<span style="color:{col};font-size:13px;">({note})</span>'
                if note else ''
            )
            blocks.append(
                '<table width="100%" cellspacing="0" cellpadding="7" '
                f'style="background:#19202a;border:1px solid #323e50;border-left:3px solid {col};">'
                '<tr>'
                '<td width="28" valign="middle" align="center">'
                f'<span style="color:{col};font-weight:bold;font-size:12px;">{idx}</span>'
                '</td>'
                '<td valign="middle">'
                f'<span style="font-size:15px;font-weight:bold;color:#ffffff;">{title}</span>'
                f'{note_html}'
                '</td>'
                '</tr></table>'
            )
            if idx < len(flow):
                blocks.append(
                    f'<div align="center" style="color:{col};font-size:14px;font-weight:bold;'
                    'margin:1px 0;line-height:1.0;">↓</div>'
                )

    compare_header = payload.get('compare_header') or []
    compare_rows = payload.get('compare_rows') or []
    if compare_header:
        col_count = max(len(compare_header), max((len(r) for r in compare_rows), default=0))
        padded_header = list(compare_header) + [''] * max(0, col_count - len(compare_header))
        blocks.append(
            f'<div style="font-size:11px;color:{col};font-weight:bold;margin-top:10px;margin-bottom:5px;">'
            f'{escape(tr("answer.compare_heading"))}</div>'
        )
        th_cells = ''.join(
            f'<th align="left" style="padding:7px 9px;color:{col};font-size:13px;'
            f'border-bottom:1px solid #3b4658;background:#242d3b;">{escape(h)}</th>'
            for h in padded_header
        )
        body_rows: list[str] = []
        for r_idx, row in enumerate(compare_rows):
            bg = '#19202a' if r_idx % 2 == 0 else '#1e2632'
            padded_row = list(row)[:col_count] + [''] * max(0, col_count - len(row))
            tds = []
            for c_idx, cell in enumerate(padded_row):
                style = (
                    'padding:6px 9px;font-size:14px;font-weight:bold;color:#ffffff;border-bottom:1px solid #2b3545;'
                    if c_idx == 0 else
                    'padding:6px 9px;font-size:14px;color:#e6ebf2;border-bottom:1px solid #2b3545;'
                )
                tds.append(f'<td style="{style}">{escape(cell)}</td>')
            body_rows.append(f'<tr style="background:{bg};">' + ''.join(tds) + '</tr>')
        blocks.append(
            '<table width="100%" cellspacing="0" cellpadding="0" '
            'style="border-collapse:collapse;border:1px solid #323e50;margin-bottom:8px;">'
            f'<tr>{th_cells}</tr>'
            + ''.join(body_rows)
            + '</table>'
        )

    points = payload.get('points') or []
    if points:
        rows = ''.join(
            '<tr>'
            f'<td width="18" valign="top" style="padding:4px 4px 4px 8px;color:{col};font-weight:bold;">•</td>'
            f'<td valign="top" style="padding:4px 8px 4px 2px;font-size:15px;color:#f1f3f6;">{escape(pt)}</td>'
            '</tr>'
            for pt in points
        )
        blocks.append(
            f'<div style="font-size:11px;color:#aab3bf;font-weight:bold;margin-top:8px;margin-bottom:4px;">{escape(tr("answer.knowledge_points_heading"))}</div>'
            '<table width="100%" cellspacing="0" cellpadding="0" '
            'style="background:#19202a;border:1px solid #323e50;margin-bottom:6px;">'
            + rows
            + '</table>'
        )

    caution = payload.get('caution', '')
    if caution:
        blocks.append(_render_caution_box(caution, tr('answer.notes_heading')))

    extras = payload.get('extras') or []
    if extras:
        extra_html = '<br>'.join(escape(line) for line in extras)
        blocks.append(f'<div style="margin-top:8px;color:#c5ccd6;font-size:14px;">{extra_html}</div>')
    return ''.join(blocks)


def _render_choice_cards_html(payload: dict, accent: str = '#c2db89') -> str:
    col = _safe_color(accent)
    blocks: list[str] = []
    choices = payload.get('choices') or []
    if choices:
        blocks.append(
            f'<div style="font-size:11px;color:{col};font-weight:bold;margin-bottom:6px;">'
            f'{escape(tr("answer.choices_heading"))}</div>'
        )
        for idx, item in enumerate(choices, 1):
            question = escape(item.get('question', ''))
            aim = escape(item.get('aim', ''))
            aim_html = (
                f'<div style="font-size:13px;color:#9fb0c4;margin-top:5px;">{escape(tr("answer.choice_aim_prefix"))}{aim}</div>'
                if aim else ''
            )
            blocks.append(
                '<table width="100%" cellspacing="0" cellpadding="11" '
                f'style="background:#1c232e;border:1px solid #293241;border-left:4px solid {col};margin-bottom:9px;">'
                '<tr><td>'
                f'<div style="font-size:11px;color:{col};font-weight:bold;margin-bottom:5px;letter-spacing:0.3px;">{escape(tr("answer.choice_item_prefix"))}{idx}</div>'
                f'<div style="font-size:16px;font-weight:bold;color:#ffffff;line-height:1.5;">{question}</div>'
                f'{aim_html}'
                '</td></tr></table>'
            )

    caution = payload.get('caution', '')
    if caution:
        blocks.append(_render_caution_box(caution))

    extras = payload.get('extras') or []
    if extras:
        extra_html = '<br>'.join(escape(line) for line in extras)
        blocks.append(f'<div style="margin-top:8px;color:#c5ccd6;font-size:14px;">{extra_html}</div>')
    return ''.join(blocks)


class AnswerViewHost(QWidget):
    """Single answer display widget rendering all 6 response modes with tag-color accents."""

    def __init__(self, parent=None, *, tags: TagRegistry = DEFAULT_TAG_REGISTRY):
        super().__init__(parent)
        self._raw_text = ''
        self._format_id = DEFAULT_RESPONDER
        self._tags = tags
        self._last_proposal: Proposal | None = None
        self._last_override: str | None = None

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

    def set_tags(self, tags: TagRegistry):
        self._tags = tags
        if self._last_proposal is not None:
            self.set_proposal(self._last_proposal, format_override=self._last_override)

    def _accent_for(self, proposal: Proposal) -> tuple[str, str]:
        for intent_id in proposal.intents:
            if self._tags.has(intent_id):
                spec = self._tags.get(intent_id)
                return localized_tag_label(spec), spec.color
        return '', _DEFAULT_ACCENT

    def clear(self):
        self._raw_text = ''
        self._format_id = DEFAULT_RESPONDER
        self._last_proposal = None
        self._last_override = None
        self.plain_view.clear()
        self.rich_view.clear()
        self.stack.setCurrentWidget(self.plain_view)

    def setPlainText(self, text: str):
        self._raw_text = text
        self._format_id = DEFAULT_RESPONDER
        self._last_proposal = None
        self._last_override = None
        self.plain_view.setPlainText(text)
        self.stack.setCurrentWidget(self.plain_view)

    def toPlainText(self) -> str:
        return self._raw_text

    def set_proposal(self, proposal: Proposal | None, *, format_override: str | None = None):
        self._last_proposal = proposal
        self._last_override = format_override
        if proposal is None:
            self.clear()
            return
        text = proposal.text
        self._raw_text = text
        label, accent = self._accent_for(proposal)
        fmt = format_override or proposal.format_id or DEFAULT_RESPONDER

        # 1. no_action (0ms skip)
        if not text.strip() and proposal.intents and all(i == 'no_action' for i in proposal.intents):
            self._format_id = 'no_action'
            self.rich_view.setHtml(_render_no_action_html())
            self.stack.setCurrentWidget(self.rich_view)
            return

        # 2. fixed_phrase (0ms phrase card)
        if fmt == 'fixed_phrase' and text.strip():
            self._format_id = 'fixed_phrase'
            self.rich_view.setHtml(_render_fixed_phrase_html(text, label, accent))
            self.stack.setCurrentWidget(self.rich_view)
            return

        # 3. fixed_script (0ms markdown script card)
        if fmt == 'fixed_script' and text.strip():
            self._format_id = 'fixed_script'
            self.rich_view.setHtml(_render_fixed_script_html(text, label, accent))
            self.stack.setCurrentWidget(self.rich_view)
            return

        # 4-6. Structured LLM cards (cue_card / knowledge_card / choice_cards)
        payload = proposal.payload
        if payload is None and fmt != 'plain' and text.strip():
            try:
                payload = get_responder(fmt).parse(text)
            except ValueError:
                payload = None
        self._format_id = fmt

        if fmt == 'knowledge_card' and payload:
            self.rich_view.setHtml(_render_knowledge_card_html(payload, accent))
            self.stack.setCurrentWidget(self.rich_view)
            return
        if fmt == 'choice_cards' and payload:
            self.rich_view.setHtml(_render_choice_cards_html(payload, accent))
            self.stack.setCurrentWidget(self.rich_view)
            return
        if fmt == 'strategy_card' and payload:
            self.rich_view.setHtml(_render_strategy_card_html(payload, accent))
            self.stack.setCurrentWidget(self.rich_view)
            return
        if fmt == 'cue_card' and payload:
            self.rich_view.setHtml(_render_cue_card_html(payload, accent))
            self.stack.setCurrentWidget(self.rich_view)
            return

        self.plain_view.setPlainText(text)
        self.stack.setCurrentWidget(self.plain_view)
