"""Extensible intent tag taxonomy and routing registry (Single Source of Truth)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True, slots=True)
class IntentTagSpec:
    """Definition of a single classification tag, its prompt boundary rule, and routing policy."""

    id: str
    label: str
    description: str
    actionable: bool = True
    instruction: str = ''
    fixed: tuple[str, ...] = ()
    searchable: tuple[str, ...] = ()
    effort: str = 'fast'
    web_policy: str = 'disabled'
    isolate_context: bool = False
    fixed_response: str = ''
    response_format: str = 'cue_card'

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip():
            raise ValueError('タグ ID は空にできません。')
        if not self.description or not self.description.strip():
            raise ValueError(f'タグ {self.id} には境界ルール説明が必要です。')


class TagRegistry:
    """Mutable registry of IntentTagSpec allowing add/remove/update without touching classifier or router code."""

    def __init__(self, specs: Iterable[IntentTagSpec] = ()) -> None:
        self._specs: dict[str, IntentTagSpec] = {}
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

    def unregister(self, tag_id: str) -> IntentTagSpec:
        if tag_id not in self._specs:
            raise KeyError(f'削除対象のタグ ID が見つかりません: {tag_id}')
        return self._specs.pop(tag_id)

    def get(self, tag_id: str) -> IntentTagSpec:
        if tag_id not in self._specs:
            raise KeyError(f'未登録のタグ ID です: {tag_id}')
        return self._specs[tag_id]

    def has(self, tag_id: str) -> bool:
        return tag_id in self._specs

    def clone(self) -> TagRegistry:
        return TagRegistry(self._specs.values())

    def __len__(self) -> int:
        return len(self._specs)

    def __iter__(self) -> Iterator[IntentTagSpec]:
        return iter(self._specs.values())

    def tag_ids(self) -> tuple[str, ...]:
        return tuple(self._specs.keys())

    def actionable_ids(self) -> frozenset[str]:
        return frozenset(spec.id for spec in self._specs.values() if spec.actionable)

    def non_actionable_ids(self) -> frozenset[str]:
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
                    'actionable': spec.actionable,
                    'instruction': spec.instruction,
                    'fixed': list(spec.fixed),
                    'searchable': list(spec.searchable),
                    'effort': spec.effort,
                    'web_policy': spec.web_policy,
                    'isolate_context': spec.isolate_context,
                    'fixed_response': spec.fixed_response,
                    'response_format': spec.response_format,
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
                actionable=bool(row.get('actionable', True)),
                instruction=str(row.get('instruction', '')),
                fixed=tuple(row.get('fixed') or ()),
                searchable=tuple(row.get('searchable') or ()),
                effort=str(row.get('effort', 'fast')),
                web_policy=str(row.get('web_policy', 'disabled')),
                isolate_context=bool(row.get('isolate_context', False)),
                fixed_response=str(row.get('fixed_response', '')),
                response_format=str(row.get('response_format', 'cue_card')),
            ))
        return cls(specs)


_EXPERIENCE_KINDS = ('experience', 'research', 'es')

_DEFAULT_TAG_SPECS: tuple[IntentTagSpec, ...] = (
    IntentTagSpec(
        id='greeting',
        label='挨拶・クロージング',
        description=(
            '面接の開始・終了の挨拶。終了時の「本日は以上です。結果連絡は後日ご案内します。ありがとうございました」'
            'のようなクロージング全体も含む。会話途中の相づちや感謝（「なるほど、ありがとうございます」）は greeting ではなく no_action。'
        ),
        actionable=False,
        fixed_response='よろしくお願いいたします。',
    ),
    IntentTagSpec(
        id='self_intro',
        label='自己紹介',
        description='自己紹介の依頼。',
        actionable=True,
        instruction='所属・職歴や研究・アピール点を短くまとめる。指定された長さに合わせ、情報不足なら骨子だけ。',
        fixed=('profile', 'self_intro'),
        response_format='fixed_script',
    ),
    IntentTagSpec(
        id='experience',
        label='経験・実績・研究',
        description=(
            '応募者本人の過去の経験・実績・研究・アルバイト・課外活動・自分の実装や取り組みの深掘り。'
            '面接官自身の体験談や、資格・免許の有無・運転頻度などの条件確認は含めない。'
        ),
        actionable=True,
        instruction='本人の実話から使える事例と、話す順序・具体点を短く。深掘りでは直前の本人発言を優先。',
        searchable=_EXPERIENCE_KINDS,
    ),
    IntentTagSpec(
        id='motivation',
        label='志望動機・職種理解',
        description=(
            '応募先企業・業界・職種への志望理由、志望度、競合他社との違いや比較軸（「他社でもできるのでは？」）、'
            '募集職種の現場実務（泥臭さ・大変さを含む）に対するイメージ・理解の確認。'
        ),
        actionable=True,
        instruction='企業の具体点・本人の関心・接点を分ける。根拠のない企業情報や本人の動機を作らない。',
        fixed=('company', 'job', 'motivation'),
        searchable=('company', 'job', 'motivation'),
    ),
    IntentTagSpec(
        id='knowledge',
        label='専門知識試問',
        description='一般的な専門知識・技術概念の口頭試問（例：DNSやTCPの仕組み）。本人の実装経験は experience。',
        actionable=True,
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
        actionable=True,
        instruction='判断軸、その判断が表れた事例の順。仮定と実体験を区別する。',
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
        actionable=True,
        instruction='企業への具体的な質問候補を1〜3件。既に会話で説明された内容は避ける。',
        fixed=('company', 'job'),
        searchable=('company', 'job'),
    ),
    IntentTagSpec(
        id='logistics',
        label='勤務条件・事務確認',
        description=(
            '応募者に対して勤務条件や事務的事実を尋ねる質問（入社時期、転勤・配属地、通勤、資格・普通免許と運転状況、'
            '他社の選考状況・受けている業界や企業）。※音声/映像の接続確認、面接官からの一方的な説明予告・結果連絡案内は logistics ではない。'
        ),
        actionable=True,
        instruction='確認できる条件だけ答える。資料にない条件は、本人の実際の予定を答えるよう促す。',
        fixed=('constraints',),
        searchable=('job',),
    ),
    IntentTagSpec(
        id='no_action',
        label='応答不要',
        description=(
            '応募者に実質的な回答を求めない完結した発話（音声/映像の接続確認・進行案内、'
            '応募者回答への要約・感想・称賛・フォロー、逆質問に対する面接官の回答・説明、'
            '面接官からの一方的な会社説明・説明予告）。'
        ),
        actionable=False,
        fixed_response='',
    ),
    IntentTagSpec(
        id='unknown',
        label='不明',
        description='上記のいずれにも該当しない不明な要求。',
        actionable=False,
        fixed_response='質問の意図を確認してから答える。',
    ),
)


def default_tag_registry() -> TagRegistry:
    return TagRegistry(_DEFAULT_TAG_SPECS)


DEFAULT_TAG_REGISTRY = default_tag_registry()
