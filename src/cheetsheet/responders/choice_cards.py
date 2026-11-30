"""Structured choice-cards responder for reverse questions (pick 1 of 2-3 independent candidates)."""

from __future__ import annotations

import re

from . import ResponderSpec, register_responder

CHOICE_CARDS_SPEC = ResponderSpec(
    id='choice_cards',
    label='選択候補カード (Choice Cards)',
    description='逆質問などで「そのまま聞ける候補」と「ねらい」を独立したカードとして1〜3件並べる形式。',
    format_id='choice_cards',
)

_PROMPT_HEAD = '''面接中の応募者がその場で1つ選んで聞ける「質問候補カード」を1〜3件作る。
参照資料に事前用意された逆質問候補がある場合は、それを優先して選び、直前の会話の流れに合わせて自然な聞き方に微調整する。
これまでの会話全体で面接官が既に説明した内容や、既に聞いた質問の重複は必ず除外する。事前候補が無い、または既出で足りない分だけ企業・職種資料から補う。
各候補の質問文は一息でそのまま口に出せる長さ（45〜55文字以内目安）に簡潔にまとめる。
資料を根拠に使った行の末尾だけに [[S1]] 形式で実際に使ったIDを付ける（本文中に S1 などのID名を語句として書かない）。

# 出力形式（厳守・前置きやマークダウン記号なし）
候補1: そのまま口に出せる簡潔な質問文（45〜55文字目安） | この質問のねらい（15〜25文字）
候補2: 別観点からの簡潔な質問文 | この質問のねらい（任意）
候補3: さらに別観点からの簡潔な質問文 | この質問のねらい（任意）
※ 「注意:」や既出話題を回避した理由のメタ解説は出力しない。

この回答では次の方針に従う：'''

_CHOICE_RE = re.compile(r'^(?:候補\s*[1-3]|案\s*[1-3]|質問\s*[1-3]|[1-3][.)）]|・|-)\s*[:：]?\s*(.+)$')
_CAUTION_RE = re.compile(r'^(?:注意|NG|避ける|補足)\s*[:：]\s*(.+)$')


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
            body = m[1].strip()
            if '|' in body:
                q_part, aim_part = body.split('|', 1)
                choices.append({'question': q_part.strip(), 'aim': aim_part.strip()})
            elif '｜' in body:
                q_part, aim_part = body.split('｜', 1)
                choices.append({'question': q_part.strip(), 'aim': aim_part.strip()})
            else:
                choices.append({'question': body, 'aim': ''})
        else:
            extras.append(line)

    if not (choices or caution):
        return None
    return {'choices': choices[:5], 'caution': caution, 'extras': extras}


class ChoiceCardsResponder:
    spec = CHOICE_CARDS_SPEC

    def build_prompt(self, instruction: str, *, effort: str = 'fast') -> str:
        del effort
        return _PROMPT_HEAD + instruction

    def parse(self, text: str) -> dict | None:
        return parse_choice_cards(text)


register_responder(ChoiceCardsResponder())
