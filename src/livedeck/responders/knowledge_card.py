"""Structured knowledge-card responder for technical/domain questions (flow diagram & comparison table)."""

from __future__ import annotations

import re

from ..i18n import get_language, load_prompt
from . import ResponderSpec, register_responder

KNOWLEDGE_CARD_SPEC = ResponderSpec(
    id='knowledge_card',
    label='Knowledge Card (flow / comparison)',
    description='Structured card for technical/domain questions with Conclusion, Flow diagram or Comparison table, and Note.',
    format_id='knowledge_card',
)

_CONCLUSION_RE = re.compile(r'^(?:結論|一言|定義|conclusion|takeaway|definition)\s*[:：]\s*(.+)$', re.IGNORECASE)
_FLOW_RE = re.compile(r'^(?:流れ|手順|フロー|flow|steps|process)\s*[:：]\s*(.+)$', re.IGNORECASE)
_COMPARE_RE = re.compile(r'^(?:比較|対比|compare|comparison)\s*[:：]\s*(.+)$', re.IGNORECASE)
_POINT_RE = re.compile(
    r'^(?:要点|ポイント|point|順\s*[1-3]|[1-3][.)）]|・|-)\s*[:：]?\s*(.+)$',
    re.IGNORECASE,
)
_CAUTION_RE = re.compile(r'^(?:補足|注意|NG|ポイント注意|caution|note|pitfall)\s*[:：]\s*(.+)$', re.IGNORECASE)
_ARROW_SPLIT_RE = re.compile(r'\s*(?:->|→|⇒|＞|>)\s*')
_PAREN_NOTE_RE = re.compile(r'^(.+?)\s*[（(]([^）)]+)[）)]\s*$')
_STEP_NUM_PREFIX_RE = re.compile(r'^(?:[①-⑳]|\d+\s*[.)）:：、])\s*')


def _parse_flow_steps(raw_flow: str) -> list[dict[str, str]]:
    steps: list[dict[str, str]] = []
    for part in _ARROW_SPLIT_RE.split(raw_flow.strip()):
        token = _STEP_NUM_PREFIX_RE.sub('', part.strip()).strip()
        if not token:
            continue
        m = _PAREN_NOTE_RE.match(token)
        if m:
            steps.append({'title': m[1].strip(), 'note': m[2].strip()})
        else:
            steps.append({'title': token, 'note': ''})
    return steps[:8]


def _normalize_compare_table(compare_raw: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    if not compare_raw:
        return [], []
    header = list(compare_raw[0])
    rows = [list(r) for r in compare_raw[1:7]]
    max_row_cols = max((len(r) for r in rows), default=0)
    if rows and max_row_cols == len(header) + 1:
        header = ['観点', *header]
    col_count = max(len(header), max_row_cols)
    if len(header) < col_count:
        header.extend([''] * (col_count - len(header)))
    norm_rows = [r[:col_count] + [''] * max(0, col_count - len(r)) for r in rows]
    return header, norm_rows


def parse_knowledge_card(text: str) -> dict | None:
    conclusion = ''
    flow: list[dict[str, str]] = []
    compare_raw: list[list[str]] = []
    points: list[str] = []
    caution = ''
    extras: list[str] = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if m := _CONCLUSION_RE.match(line):
            conclusion = f'{conclusion} / {m[1].strip()}' if conclusion else m[1].strip()
        elif m := _FLOW_RE.match(line):
            flow.extend(_parse_flow_steps(m[1]))
        elif m := _COMPARE_RE.match(line):
            cells = [c.strip() for c in m[1].split('|') if c.strip()]
            if len(cells) >= 2:
                compare_raw.append(cells)
        elif m := _CAUTION_RE.match(line):
            caution = f'{caution} / {m[1].strip()}' if caution else m[1].strip()
        elif m := _POINT_RE.match(line):
            points.append(m[1].strip())
        else:
            extras.append(line)

    if not (conclusion or flow or compare_raw or points or caution):
        return None

    compare_header, compare_rows = _normalize_compare_table(compare_raw)

    return {
        'conclusion': conclusion,
        'flow': flow[:8],
        'compare_header': compare_header,
        'compare_rows': compare_rows,
        'points': points[:5],
        'caution': caution,
        'extras': extras,
    }


class KnowledgeCardResponder:
    spec = KNOWLEDGE_CARD_SPEC

    def build_prompt(self, instruction: str, *, effort: str = 'detailed') -> str:
        del effort
        head = load_prompt('responder_knowledge_card')
        return f'{head} {instruction}' if get_language() != 'ja' else head + instruction

    def parse(self, text: str) -> dict | None:
        return parse_knowledge_card(text)


register_responder(KnowledgeCardResponder())
