"""Structured knowledge-card responder for technical/domain questions (flow diagram & comparison table)."""

from __future__ import annotations

import re

from . import ResponderSpec, register_responder

KNOWLEDGE_CARD_SPEC = ResponderSpec(
    id='knowledge_card',
    label='専門解説カード (図解・比較)',
    description='「結論」「流れ（矢印フロー図）」「比較（対比テーブル）」「補足」で構造的に理解できる専門質問向けカード。',
    format_id='knowledge_card',
)

_PROMPT_HEAD = '''面接中の応募者が一瞬で仕組みや違いを思い出せる「専門解説カード（図解用）」を作る。
長い文章は書かない。個人の経歴や会話履歴に引っ張られず、正確で分かりやすい一般・専門知識として整理する。
資料を根拠に使った行の末尾だけに [[S1]] 形式で実際に使ったIDを付ける（一般知識だけなら付けない）。

# 出力形式（厳守・前置きやマークダウン記号なし）
結論: 質問に対する定義や結論を1行で端的に言い切る（35文字以内目安）
※仕組み・手順を問う質問なら「流れ:」を使う（3〜6ステップを -> で繋ぎ、各ステップの重要語を括弧で添える）：
流れ: ステップ1(補足) -> ステップ2(補足) -> ステップ3(補足) -> ステップ4(補足)
※違い・比較を問う質問なら「比較:」を使う（1行目を見出し、2〜4行目を比較行にし、| で区切る）：
比較: 観点 | 対象A | 対象B
比較: 項目1 | Aの特徴 | Bの特徴
比較: 項目2 | Aの特徴 | Bの特徴
※上記に収まらない重要点がある場合のみ「要点:」を最大3行まで書いてよい：
要点: 重要なポイント（25文字以内）
補足: 面接でつまずきやすい注意点や追加キーワード1つ（任意）

この回答では次の方針に従う：'''

_CONCLUSION_RE = re.compile(r'^(?:結論|一言|定義)\s*[:：]\s*(.+)$')
_FLOW_RE = re.compile(r'^(?:流れ|手順|フロー)\s*[:：]\s*(.+)$')
_COMPARE_RE = re.compile(r'^(?:比較|対比)\s*[:：]\s*(.+)$')
_POINT_RE = re.compile(r'^(?:要点|ポイント|順\s*[1-3]|[1-3][.)）]|・|-)\s*[:：]?\s*(.+)$')
_CAUTION_RE = re.compile(r'^(?:補足|注意|NG|ポイント注意)\s*[:：]\s*(.+)$')
_ARROW_SPLIT_RE = re.compile(r'\s*(?:->|→|⇒|＞|>)\s*')
_PAREN_NOTE_RE = re.compile(r'^(.+?)\s*[（(]([^）)]+)[）)]\s*$')


def _parse_flow_steps(raw_flow: str) -> list[dict[str, str]]:
    steps: list[dict[str, str]] = []
    for part in _ARROW_SPLIT_RE.split(raw_flow.strip()):
        token = part.strip()
        if not token:
            continue
        m = _PAREN_NOTE_RE.match(token)
        if m:
            steps.append({'title': m[1].strip(), 'note': m[2].strip()})
        else:
            steps.append({'title': token, 'note': ''})
    return steps[:8]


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

    compare_header: list[str] = []
    compare_rows: list[list[str]] = []
    if compare_raw:
        compare_header = compare_raw[0]
        compare_rows = compare_raw[1:]

    return {
        'conclusion': conclusion,
        'flow': flow[:8],
        'compare_header': compare_header,
        'compare_rows': compare_rows[:6],
        'points': points[:5],
        'caution': caution,
        'extras': extras,
    }


class KnowledgeCardResponder:
    spec = KNOWLEDGE_CARD_SPEC

    def build_prompt(self, instruction: str, *, effort: str = 'detailed') -> str:
        del effort
        return _PROMPT_HEAD + instruction

    def parse(self, text: str) -> dict | None:
        return parse_knowledge_card(text)


register_responder(KnowledgeCardResponder())
