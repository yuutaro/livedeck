"""Extensible intent tag taxonomy, type aliases, and routing registry (Single Source of Truth)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
import re
from typing import Any, Literal

# Type aliases (equivalent to TypeScript `type TagId = string` and union types)
TagId = str

BuiltinTagId = Literal[
    'opening',
    'closing',
    'self_intro',
    'experience',
    'motivation',
    'knowledge',
    'values',
    'reverse_question',
    'logistics',
    'no_action',
    'unknown',
]

ResponseMode = Literal[
    'no_action',
    'fixed_script',
    'strategy_card',
    'cue_card',
    'knowledge_card',
    'choice_cards',
]

RESPONSE_MODE_LABELS: dict[ResponseMode, str] = {
    'no_action': '応答不要（LLM非依存・スキップ）',
    'fixed_script': '固定台本（LLM非依存・即時表示）',
    'strategy_card': '回答骨子カード（LLM · コア方針）',
    'cue_card': 'カンペ生成（LLM · 話し出し）',
    'knowledge_card': '専門解説（LLM · 図解/比較）',
    'choice_cards': '選択候補カード（LLM · 逆質問向け）',
}

TAG_ID_RE = re.compile(r'^[a-z][a-z0-9_]{0,39}$')
HEX_COLOR_RE = re.compile(r'^#[0-9a-fA-F]{6}$')

BUILTIN_TAG_IDS: frozenset[str] = frozenset({
    'opening', 'closing', 'self_intro', 'experience', 'motivation',
    'knowledge', 'values', 'reverse_question', 'logistics', 'no_action', 'unknown',
})

NON_DISABLEABLE_TAG_IDS: frozenset[str] = frozenset({'no_action', 'unknown'})
NON_ACTIONABLE_TAG_IDS: frozenset[str] = frozenset({'opening', 'closing', 'no_action', 'unknown'})

TAG_COLOR_PALETTE: tuple[tuple[str, str], ...] = (
    ('スカイ', '#81d4fa'),
    ('ティール', '#7dd3c8'),
    ('インディゴ', '#a9baff'),
    ('ミント', '#71ddc1'),
    ('アンバー', '#ffc477'),
    ('ラベンダー', '#c9a7ff'),
    ('ローズ', '#ffa9cb'),
    ('ライム', '#c2db89'),
    ('イエロー', '#f5df83'),
    ('ピーチ', '#f5a97f'),
    ('スレート', '#aab7ca'),
    ('コーラル', '#ff9b91'),
)


@dataclass(frozen=True, slots=True)
class IntentTagSpec:
    """Definition of a single classification tag, its visual style, prompt rule, and routing policy."""

    id: TagId
    label: str
    description: str
    color: str = '#aab7ca'
    enabled: bool = True
    response_mode: ResponseMode = 'strategy_card'
    instruction: str = ''
    fixed: tuple[str, ...] = ()
    searchable: tuple[str, ...] = ()
    effort: str = 'fast'
    web_policy: str = 'disabled'
    isolate_context: bool = False
    include_full_history: bool = False

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip():
            raise ValueError('タグ ID は空にできません。')
        if not TAG_ID_RE.fullmatch(self.id):
            raise ValueError(f'タグ ID は半角小文字英数字とアンダースコアのみ使用できます: {self.id}')
        if not self.label or not self.label.strip():
            raise ValueError(f'タグ {self.id} には表示名が必要です。')
        if not self.description or not self.description.strip():
            raise ValueError(f'タグ {self.id} には判定ルール説明が必要です。')
        if not HEX_COLOR_RE.fullmatch(self.color):
            raise ValueError(f'タグ {self.id} の色は #RRGGBB 形式で指定してください: {self.color}')
        if self.response_mode == 'fixed_phrase':  # backwards-compatible alias
            object.__setattr__(self, 'response_mode', 'fixed_script')
        if self.response_mode not in RESPONSE_MODE_LABELS:
            raise ValueError(f'不明な回答方式です: {self.response_mode}')

    @property
    def actionable(self) -> bool:
        return (
            self.id not in NON_ACTIONABLE_TAG_IDS
            and self.response_mode in ('fixed_script', 'strategy_card', 'cue_card', 'knowledge_card', 'choice_cards')
        )

    @property
    def uses_llm(self) -> bool:
        return self.response_mode in ('fixed_script', 'strategy_card', 'cue_card', 'knowledge_card', 'choice_cards')

    @property
    def is_builtin(self) -> bool:
        return self.id in BUILTIN_TAG_IDS


class TagRegistry:
    """Mutable registry of IntentTagSpec allowing enable/disable/add/update without touching core code."""

    def __init__(self, specs: Iterable[IntentTagSpec] = ()) -> None:
        self._specs: dict[TagId, IntentTagSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: IntentTagSpec) -> None:
        if spec.id in self._specs:
            raise ValueError(f'タグ ID が重複しています: {spec.id}')
        self._specs[spec.id] = spec

    def replace(self, spec: IntentTagSpec) -> None:
        if spec.id not in self._specs:
            raise KeyError(f'更新対象のタグ ID が見つかりません: {spec.id}')
        self._specs[spec.id] = spec

    def unregister(self, tag_id: TagId) -> IntentTagSpec:
        if tag_id not in self._specs:
            raise KeyError(f'削除対象のタグ ID が見つかりません: {tag_id}')
        return self._specs.pop(tag_id)

    def get(self, tag_id: TagId) -> IntentTagSpec:
        if tag_id not in self._specs:
            raise KeyError(f'未登録のタグ ID です: {tag_id}')
        return self._specs[tag_id]

    def has(self, tag_id: TagId) -> bool:
        return tag_id in self._specs

    def clone(self) -> TagRegistry:
        return TagRegistry(self._specs.values())

    def active_registry(self) -> TagRegistry:
        """Return a TagRegistry containing only enabled tags (used by mid-stage analyzers)."""
        return TagRegistry(spec for spec in self._specs.values() if spec.enabled)

    def enabled_specs(self) -> tuple[IntentTagSpec, ...]:
        return tuple(spec for spec in self._specs.values() if spec.enabled)

    def style_for(self, tag_id: TagId) -> tuple[str, str]:
        spec = self._specs.get(tag_id)
        if spec is None:
            return (tag_id, '#aab7ca')
        return (spec.label, spec.color)

    def __len__(self) -> int:
        return len(self._specs)

    def __iter__(self) -> Iterator[IntentTagSpec]:
        return iter(self._specs.values())

    def tag_ids(self) -> tuple[TagId, ...]:
        return tuple(self._specs.keys())

    def actionable_ids(self) -> frozenset[TagId]:
        return frozenset(spec.id for spec in self._specs.values() if spec.actionable)

    def non_actionable_ids(self) -> frozenset[TagId]:
        return frozenset(spec.id for spec in self._specs.values() if not spec.actionable)

    def render_prompt_rules(self) -> str:
        """Render bullet-point tag boundary rules for classifier/analyzer system prompts."""
        return '\n'.join(f'- {spec.id}: {spec.description}' for spec in self._specs.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            'version': 1,
            'tags': [
                {
                    'id': spec.id,
                    'label': spec.label,
                    'description': spec.description,
                    'color': spec.color,
                    'enabled': spec.enabled,
                    'response_mode': spec.response_mode,
                    'instruction': spec.instruction,
                    'fixed': list(spec.fixed),
                    'searchable': list(spec.searchable),
                    'effort': spec.effort,
                    'web_policy': spec.web_policy,
                    'isolate_context': spec.isolate_context,
                    'include_full_history': spec.include_full_history,
                }
                for spec in self._specs.values()
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TagRegistry:
        rows = data.get('tags')
        if not isinstance(rows, list) or not rows:
            raise ValueError('タグ定義には 1 件以上の tags 配列が必要です。')
        specs = []
        for row in rows:
            specs.append(IntentTagSpec(
                id=str(row['id']),
                label=str(row.get('label') or row['id']),
                description=str(row['description']),
                color=str(row.get('color') or '#aab7ca'),
                enabled=bool(row.get('enabled', True)),
                response_mode=str(row.get('response_mode', 'cue_card')),  # type: ignore[arg-type]
                instruction=str(row.get('instruction', '')),
                fixed=tuple(row.get('fixed') or ()),
                searchable=tuple(row.get('searchable') or ()),
                effort=str(row.get('effort', 'fast')),
                web_policy=str(row.get('web_policy', 'disabled')),
                isolate_context=bool(row.get('isolate_context', False)),
                include_full_history=bool(row.get('include_full_history', False)),
            ))
        return cls(specs)


_EXPERIENCE_KINDS = ('experience', 'research', 'es')

DEFAULT_TAG_SPECS: tuple[IntentTagSpec, ...] = (
    IntentTagSpec(
        id='opening',
        label='オープニング',
        description=(
            '面接の開始の挨拶（「本日はお時間をいただきありがとうございます。どうぞよろしくお願いいたします」など）。'
            '会話途中の相づちや感謝（「なるほど、ありがとうございます」）は opening ではなく no_action。'
        ),
        color='#81d4fa',
        response_mode='fixed_script',
    ),
    IntentTagSpec(
        id='closing',
        label='クロージング',
        description=(
            '面接の終了案内・締めの挨拶（「本日は以上です。結果連絡は後日ご案内します。ありがとうございました」'
            'のようなクロージング全体）。'
        ),
        color='#7dd3c8',
        response_mode='fixed_script',
    ),
    IntentTagSpec(
        id='self_intro',
        label='自己紹介',
        description='自己紹介の依頼。',
        color='#a9baff',
        response_mode='fixed_script',
        instruction='所属・職歴や研究・アピール点を短くまとめる。指定された長さに合わせ、情報不足なら骨子だけ。',
        fixed=('profile', 'self_intro'),
    ),
    IntentTagSpec(
        id='experience',
        label='経験・実績・研究',
        description=(
            '応募者本人の過去の経験・実績・研究・アルバイト・課外活動・自分の実装や取り組みの深掘り。'
            '面接官自身の体験談や、資格・免許の有無・運転頻度などの条件確認は含めない。'
        ),
        color='#71ddc1',
        response_mode='strategy_card',
        instruction=(
            '聞かれた観点（状況・工夫・相談・数値根拠・失敗など）に直接応える回答の軸を1行で示し、'
            '本人の実話に基づく具体ファクトだけを時系列で2〜3点示す。深掘りでは直前の本人発言と重複させない。'
        ),
        searchable=_EXPERIENCE_KINDS,
    ),
    IntentTagSpec(
        id='motivation',
        label='志望動機・職種理解',
        description=(
            '応募先企業・業界・職種への志望理由、志望度、競合他社との違いや比較軸（「他社でもできるのでは？」）、'
            '募集職種の現場実務（泥臭さ・大変さを含む）に対するイメージ・理解の確認。'
        ),
        color='#ffc477',
        response_mode='strategy_card',
        instruction=(
            '聞かれた軸（業界・自社・職種実務・他社比較）に直接応える回答の軸を1行で示し、'
            '本人の原体験と企業・職種の具体点を2〜3点でつなぐ。根拠のない企業情報や動機は作らない。'
        ),
        fixed=('company', 'job', 'motivation'),
        searchable=('company', 'job', 'motivation'),
    ),
    IntentTagSpec(
        id='knowledge',
        label='専門質問',
        description=(
            '一般的な専門知識・技術概念・業界用語・仕組みの解説を問う質問（例：URL入力から表示までの仕組み、'
            'DNSやTCP、マーケティングの4P、P/LとB/Sの違い）。本人の実装経験は experience。'
        ),
        color='#c9a7ff',
        response_mode='knowledge_card',
        instruction='先に結論、次に主要な手順や理由。条件で異なる点は必要に応じて明記する。',
        searchable=('knowledge',),
        effort='detailed',
        isolate_context=True,
    ),
    IntentTagSpec(
        id='values',
        label='価値観・判断軸',
        description=(
            '仕事観・就活の判断軸・一般的な仮定状況での行動判断（「意見が対立したらどうするか」「希望外の配属ならどうするか」）。'
            '特定企業の職種イメージ確認は motivation。'
        ),
        color='#ffa9cb',
        response_mode='strategy_card',
        instruction='判断軸をコア方針に置き、その判断が表れた実体験を2〜3点で示す。仮定と実体験を区別する。',
        fixed=('values',),
        searchable=_EXPERIENCE_KINDS,
    ),
    IntentTagSpec(
        id='reverse_question',
        label='逆質問',
        description=(
            '応募者からの質問（逆質問）を求める発話。面接官が前の逆質問に回答した末尾で'
            '「他に質問はありますか？」と促す場合も reverse_question のみ。'
        ),
        color='#c2db89',
        response_mode='choice_cards',
        instruction=(
            '事前用意された逆質問候補（reverse_question 資料）があればそれを優先し、'
            '既に会話で説明された内容を避けて1〜3件に整える。候補が無ければ企業・職種資料から具体的な質問を1〜3件作る。'
        ),
        fixed=('company', 'job', 'reverse_question'),
        searchable=('company', 'job', 'reverse_question'),
        include_full_history=True,
    ),
    IntentTagSpec(
        id='logistics',
        label='勤務条件・事務確認',
        description=(
            '応募者に対して勤務条件や事務的事実を尋ねる質問（入社時期、転勤・配属地、通勤、資格・普通免許と運転状況、'
            '他社の選考状況・受けている業界や企業）。※音声/映像の接続確認、面接官からの一方的な説明予告・結果連絡案内は logistics ではない。'
        ),
        color='#f5df83',
        response_mode='strategy_card',
        instruction=(
            'Yes/Noや条件への結論・スタンスを回答の軸として1行で明示し、'
            'この質問に関係する条件・事実だけを1〜2点簡潔に示す。資料にない条件は本人の予定を答えるよう促す。'
        ),
        searchable=('constraints', 'profile', 'job'),
    ),
    IntentTagSpec(
        id='no_action',
        label='応答不要',
        description=(
            '応募者に実質的な回答を求めない完結した発話（音声/映像の接続確認・進行案内、'
            '応募者回答への要約・感想・称賛・フォロー、逆質問に対する面接官の回答・説明、'
            '面接官からの一方的な会社説明・説明予告）。'
        ),
        color='#aab7ca',
        response_mode='no_action',
    ),
    IntentTagSpec(
        id='unknown',
        label='不明',
        description='上記のいずれにも該当しない不明な要求。',
        color='#ff9b91',
        response_mode='fixed_script',
    ),
)


def default_tag_registry() -> TagRegistry:
    return TagRegistry(DEFAULT_TAG_SPECS)


DEFAULT_TAG_REGISTRY = default_tag_registry()
_DEFAULT_SPEC_BY_ID: dict[str, IntentTagSpec] = {spec.id: spec for spec in DEFAULT_TAG_SPECS}


def localized_tag_label(spec: IntentTagSpec, *, lang: str | None = None) -> str:
    """Return localized display label for unmodified builtin tags; preserve custom user labels."""
    from .i18n import tr

    builtin = _DEFAULT_SPEC_BY_ID.get(spec.id)
    if builtin is not None and spec.label == builtin.label:
        key = f'tags.{spec.id}.label'
        translated = tr(key, lang=lang)
        if translated != key:
            return translated
    return spec.label


def localized_tag_description(spec: IntentTagSpec, *, lang: str | None = None) -> str:
    """Return localized description for unmodified builtin tags; preserve custom user descriptions."""
    from .i18n import tr

    builtin = _DEFAULT_SPEC_BY_ID.get(spec.id)
    if builtin is not None and spec.description == builtin.description:
        key = f'tags.{spec.id}.description'
        translated = tr(key, lang=lang)
        if translated != key:
            return translated
    return spec.description
