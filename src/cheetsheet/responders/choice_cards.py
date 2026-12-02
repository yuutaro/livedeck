"""Structured choice-cards responder for reverse questions (pick 1 of 2-3 independent candidates)."""

from __future__ import annotations

import re

from ..i18n import get_language, load_prompt
from . import ResponderSpec, register_responder

CHOICE_CARDS_SPEC = ResponderSpec(
    id='choice_cards',
    label='Choice Cards',
    description='Presents 1–3 selectable options with intent/aim, suited for reverse questions and open choices.',
    format_id='choice_cards',
)

_CHOICE_RE = re.compile(
    r'^(?:候補\s*[1-3]|案\s*[1-3]|質問\s*[1-3]|option\s*[1-3]|choice\s*[1-3]|question\s*[1-3]|[1-3][.)）]|・|-)\s*[:：]?\s*(.+)$',
    re.IGNORECASE,
)
_CAUTION_RE = re.compile(r'^(?:注意|NG|避ける|補足|caution|note)\s*[:：]\s*(.+)$', re.IGNORECASE)
_CHAR_COUNT_META_RE = re.compile(r'\s*[（(]\s*\d+(?:\s*[〜~\-]\s*\d+)?\s*文?字(?:目安|以内)?\s*[）)]\s*$')


def _clean_field(value: str) -> str:
    return _CHAR_COUNT_META_RE.sub('', value.strip()).strip()


def _split_choice_body(body: str) -> dict[str, str]:
    if '|' in body:
        q_part, aim_part = body.split('|', 1)
        return {'question': _clean_field(q_part), 'aim': _clean_field(aim_part)}
    if '｜' in body:
        q_part, aim_part = body.split('｜', 1)
        return {'question': _clean_field(q_part), 'aim': _clean_field(aim_part)}
    return {'question': _clean_field(body), 'aim': ''}


def parse_choice_cards(text: str) -> dict | None:
    choices: list[dict[str, str]] = []
    caution = ''
    extras: list[str] = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if m := _CAUTION_RE.match(line):
            caution = f'{caution} / {m[1].strip()}' if caution else m[1].strip()
        elif m := _CHOICE_RE.match(line):
            item = _split_choice_body(m[1].strip())
            if item['question']:
                choices.append(item)
        elif ('|' in line or '｜' in line):
            # Tolerate omitted "候補1:" prefix when the model still emitted "question | aim".
            item = _split_choice_body(line)
            if len(item['question']) >= 6:
                choices.append(item)
            else:
                extras.append(line)
        else:
            extras.append(line)

    if not (choices or caution):
        return None
    return {'choices': choices[:5], 'caution': caution, 'extras': extras}


class ChoiceCardsResponder:
    spec = CHOICE_CARDS_SPEC

    def build_prompt(self, instruction: str, *, effort: str = 'fast') -> str:
        del effort
        head = load_prompt('responder_choice_cards')
        return f'{head} {instruction}' if get_language() != 'ja' else head + instruction

    def parse(self, text: str) -> dict | None:
        return parse_choice_cards(text)


register_responder(ChoiceCardsResponder())
