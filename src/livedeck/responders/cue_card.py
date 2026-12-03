"""Structured cue-card responder: 1-line hook + up to 3 ordered points + 1 caution line."""

from __future__ import annotations

import re

from ..i18n import get_language, load_prompt
from . import ResponderSpec, register_responder

CUE_CARD_SPEC = ResponderSpec(
    id='cue_card',
    label='Cue Card',
    description='Structured 3-slot cue card with Hook (opener), Steps (up to 3 talking points), and Caution.',
    format_id='cue_card',
)

_HOOK_RE = re.compile(r'^(?:一言|結論|話し出し|hook|opener|opening)\s*[:：]\s*(.+)$', re.IGNORECASE)
_STEP_RE = re.compile(
    r'^(?:順\s*[1-3]|ステップ\s*[1-3]|step\s*[1-3]|point\s*[1-3]|[1-3][.)）]|・|-)\s*[:：]?\s*(.+)$',
    re.IGNORECASE,
)
_WARN_RE = re.compile(r'^(?:注意|NG|避ける|気をつける|caution|warning|avoid)\s*[:：]\s*(.+)$', re.IGNORECASE)


def parse_cue_card(text: str) -> dict | None:
    hook = ''
    steps: list[str] = []
    caution = ''
    extras: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if m := _HOOK_RE.match(line):
            hook = f'{hook} / {m[1].strip()}' if hook else m[1].strip()
        elif m := _STEP_RE.match(line):
            steps.append(m[1].strip())
        elif m := _WARN_RE.match(line):
            caution = f'{caution} / {m[1].strip()}' if caution else m[1].strip()
        else:
            extras.append(line)
    if not (hook or steps or caution):
        return None
    return {'hook': hook, 'steps': steps[:6], 'caution': caution, 'extras': extras}


class CueCardResponder:
    spec = CUE_CARD_SPEC

    def build_prompt(self, instruction: str, *, effort: str = 'fast') -> str:
        head = load_prompt('responder_cue_card')
        if effort == 'detailed':
            extra = (
                ' 知識質問なら「一言」に結論、「順1〜3」に理由や手順の要点を短く入れる。'
                if get_language() == 'ja'
                else ' For knowledge questions, put the takeaway in Hook and concise reasons/steps in Steps 1–3.'
            )
        else:
            extra = ''
        return f'{head} {instruction}{extra}' if get_language() != 'ja' else head + instruction + extra

    def parse(self, text: str) -> dict | None:
        return parse_cue_card(text)


register_responder(CueCardResponder())
