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
すべて自然な日本語のみで出力する（中国語・簡体字の混入は禁止）。
参照資料に事前用意された逆質問候補がある場合は、それを優先して選び、直前の会話の流れに合わせて自然な聞き方に微調整する。
これまでの会話全体で面接官が既に説明した内容や、既に聞いた質問の重複は必ず除外する。事前候補が無い、または既出で足りない分だけ企業・職種資料から補う。
各候補の質問文は一息でそのまま口に出せる簡潔な長さ、ねらいは短い体言止めにする（文字数表記は書かない）。
資料を根拠に使った行の末尾だけに [[S1]] 形式で実際に使ったIDを付ける（本文中に S1 などのID名を語句として書かない）。

# 出力形式（厳守・前置きやマークダウン記号なし・各行を「候補1:」等で始める）
候補1: そのまま口に出せる簡潔な質問文 | この質問のねらい
候補2: 別観点からの簡潔な質問文 | この質問のねらい
候補3: さらに別観点からの簡潔な質問文 | この質問のねらい
※ 「注意:」や既出話題を回避した理由のメタ解説は出力しない。

この回答では次の方針に従う：'''

_CHOICE_RE = re.compile(r'^(?:候補\s*[1-3]|案\s*[1-3]|質問\s*[1-3]|[1-3][.)）]|・|-)\s*[:：]?\s*(.+)$')
_CAUTION_RE = re.compile(r'^(?:注意|NG|避ける|補足)\s*[:：]\s*(.+)$')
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
        return _PROMPT_HEAD + instruction

    def parse(self, text: str) -> dict | None:
        return parse_choice_cards(text)


register_responder(ChoiceCardsResponder())
