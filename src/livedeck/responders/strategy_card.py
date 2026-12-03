"""Structured strategy-card responder: 1-line core answer strategy + up to 3 fact points + optional critical caution."""

from __future__ import annotations

import re

from ..i18n import get_language, load_prompt
from . import ResponderSpec, register_responder

STRATEGY_CARD_SPEC = ResponderSpec(
    id='strategy_card',
    label='Strategy Card',
    description='Glanceable answer blueprint with Strategy (angle), up to 3 concrete Points, and an optional Caution.',
    format_id='strategy_card',
)

_STRATEGY_RE = re.compile(
    r'^(?:方針|回答方針|コア方針|軸|回答の軸|一言|結論|strategy|angle|core)\s*[:：]\s*(.+)$',
    re.IGNORECASE,
)
_POINT_RE = re.compile(
    r'^(?:要素\s*[1-3]|順\s*[1-3]|要点\s*[1-3]|ポイント\s*[1-3]|point\s*[1-3]|fact\s*[1-3]|[1-3][.)）]|・|-)\s*[:：]?\s*(.+)$',
    re.IGNORECASE,
)
_WARN_RE = re.compile(
    r'^(?:注意|NG|避ける|気をつける|caution|warning|avoid)\s*[:：]\s*(.+)$',
    re.IGNORECASE,
)


def parse_strategy_card(text: str) -> dict | None:
    strategy = ''
    points: list[str] = []
    caution = ''
    extras: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if m := _STRATEGY_RE.match(line):
            strategy = f'{strategy} / {m[1].strip()}' if strategy else m[1].strip()
        elif m := _POINT_RE.match(line):
            points.append(m[1].strip())
        elif m := _WARN_RE.match(line):
            caution = f'{caution} / {m[1].strip()}' if caution else m[1].strip()
        else:
            extras.append(line)
    if not (strategy or points or caution):
        return None
    capped = points[:6]
    return {
        'strategy': strategy,
        'points': capped,
        'caution': caution,
        'extras': extras,
        # Backwards-compatible aliases for evaluators/inspectors
        'hook': strategy,
        'steps': capped,
    }


class StrategyCardResponder:
    spec = STRATEGY_CARD_SPEC

    def build_prompt(self, instruction: str, *, effort: str = 'fast') -> str:
        head = load_prompt('responder_strategy_card')
        if effort == 'detailed':
            extra = (
                ' 知識質問なら「方針」に核心の定義、「要素1〜3」に手順や比較の要点を短く入れる。'
                if get_language() == 'ja'
                else ' For knowledge questions, put the core definition in Strategy and concise steps/comparisons in Points 1–3.'
            )
        else:
            extra = ''
        return f'{head} {instruction}{extra}' if get_language() != 'ja' else head + instruction + extra

    def parse(self, text: str) -> dict | None:
        return parse_strategy_card(text)


register_responder(StrategyCardResponder())
