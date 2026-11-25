"""Ultra-low-cognitive-load keyword-flow responder: arrow-separated nodes + fact/number chips."""

from __future__ import annotations

import re

from . import ResponderSpec, register_responder

KEYWORD_FLOW_SPEC = ResponderSpec(
    id='keyword_flow',
    label='キーワードフロー (Keyword Flow)',
    description='文章を排し、「話す流れ（矢印ノード）」と「思い出す数字・固有名詞チップ」だけで提示する超低負荷カンペ。',
    format_id='keyword_flow',
)

_PROMPT_HEAD = '''面接中の応募者が「文章を読まずに」視線スキャンだけで思い出せるキーワードフローを作る。
丁寧語や完全な文は書かない。体言止め・短い語句のみ。資料にない事実・数値は絶対に作らない。
資料を根拠に使った行の末尾だけに [[S1]] 形式で実際に使ったIDを付ける（会話や一般知識だけなら付けない）。

# 出力形式（厳守・前置きやマークダウン記号なし・最大2〜3行）
流れ: 語句1 -> 語句2 -> 語句3 -> 語句4
鍵: 思い出すべき数字・固有名詞・条件を / 区切りで最大4つ（不要なら省略）
NG: 避けるべき言い切りや重複があれば10文字以内で1つ（不要なら省略）

この回答では次の方針に従う：'''

_FLOW_RE = re.compile(r'^(?:流れ|フロー|展開)\s*[:：]\s*(.+)$')
_KEY_RE = re.compile(r'^(?:鍵|キーワード|数字|事実|根拠)\s*[:：]\s*(.+)$')
_NG_RE = re.compile(r'^(?:NG|注意|避ける)\s*[:：]\s*(.+)$')
_ARROW_SPLIT = re.compile(r'\s*(?:->|→|⇒|＞)\s*')
_CHIP_SPLIT = re.compile(r'\s*[/／、,・]\s*')


def parse_keyword_flow(text: str) -> dict | None:
    flows: list[list[str]] = []
    chips: list[str] = []
    ng = ''
    extras: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if m := _FLOW_RE.match(line):
            nodes = [n.strip() for n in _ARROW_SPLIT.split(m[1].strip()) if n.strip()]
            if nodes:
                flows.append(nodes)
        elif m := _KEY_RE.match(line):
            chips.extend(c.strip() for c in _CHIP_SPLIT.split(m[1].strip()) if c.strip())
        elif m := _NG_RE.match(line):
            ng = f'{ng} / {m[1].strip()}' if ng else m[1].strip()
        elif '->' in line or '→' in line:
            nodes = [n.strip() for n in _ARROW_SPLIT.split(line) if n.strip()]
            if len(nodes) >= 2:
                flows.append(nodes)
            else:
                extras.append(line)
        else:
            extras.append(line)
    if not (flows or chips or ng):
        return None
    return {'flows': flows, 'chips': list(dict.fromkeys(chips))[:8], 'ng': ng, 'extras': extras}


class KeywordFlowResponder:
    spec = KEYWORD_FLOW_SPEC

    def build_prompt(self, instruction: str, *, effort: str = 'fast') -> str:
        extra = ' 知識質問は「結論 -> 理由/手順」を短い語句で並べる。' if effort == 'detailed' else ''
        return _PROMPT_HEAD + instruction + extra

    def parse(self, text: str) -> dict | None:
        return parse_keyword_flow(text)


# Disabled per docs/answer-ux-design.md; kept for reference.
# register_responder(KeywordFlowResponder())
