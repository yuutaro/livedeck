"""Topic-grouped transcript layout model and pluggable transcript layout registry."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import json
from pathlib import Path

from .core import Speaker
from .dialogue import DialogueState, is_backchannel
from .i18n import tr
from .taxonomy import DEFAULT_TAG_REGISTRY, TagRegistry
from .transcript_layout import Fragment


@dataclass(frozen=True, slots=True)
class TranscriptLayoutSpec:
    id: str
    label: str
    description: str


_LAYOUT_REGISTRY: dict[str, TranscriptLayoutSpec] = {}
DEFAULT_TRANSCRIPT_LAYOUT = 'topic_chat_a'


def register_transcript_layout(spec: TranscriptLayoutSpec) -> None:
    _LAYOUT_REGISTRY[spec.id] = spec


def list_transcript_layouts() -> tuple[TranscriptLayoutSpec, ...]:
    return tuple(_LAYOUT_REGISTRY.values())


def get_transcript_layout(layout_id: str) -> TranscriptLayoutSpec:
    if layout_id not in _LAYOUT_REGISTRY:
        raise ValueError(f'Unknown transcript layout: {layout_id}')
    return _LAYOUT_REGISTRY[layout_id]


register_transcript_layout(TranscriptLayoutSpec(
    id='timeline',
    label='タイムライン',
    description='左端のタイムライン軸と話者カラーで時系列表示する標準ビュー。',
))
register_transcript_layout(TranscriptLayoutSpec(
    id='topic_chat_a',
    label='話題チャット (案A)',
    description='話者で左右に分けた吹き出し（文章）と左太線（話題）を組み合わせ、相づちを相手と同じ高さに配置する二階層ビュー。',
))
register_transcript_layout(TranscriptLayoutSpec(
    id='log',
    label='ログ',
    description='時刻・話者・本文を3列で並べるシンプルなログビュー。',
))
register_transcript_layout(TranscriptLayoutSpec(
    id='blocks',
    label='見出し付き',
    description='発話ごとに見出し行を付けるテキストブロックビュー。',
))


# Neutral fallback color for topics that have no substantive intent tag yet (e.g. setup / no_action).
NEUTRAL_TOPIC_COLOR = '#64748b'

# Legacy palette retained for backwards compatibility if referenced externally.
TOPIC_PALETTE: tuple[str, ...] = (
    '#8f8dff',  # indigo
    '#5fd4e8',  # cyan
    '#71ddc1',  # mint
    '#ffc477',  # amber
    '#ffa9cb',  # rose
    '#c2db89',  # lime
    '#c9a7ff',  # lavender
    '#f5a97f',  # peach
)

_TOPIC_GROUP_LABELS: dict[str, str] = {
    'setup': '挨拶・接続確認・進行案内',
    'self_intro': '自己紹介',
    'commute_license': '通学・運転免許の確認',
    'festival': '学園祭受付の待機列分離',
    'supermarket_pop': 'スーパー無糖飲料POP提案',
    'supermarket_mistake': 'スーパーでの失敗とメモ習慣',
    'seminar': 'ゼミ・生協購買の飲料調査',
    'motivation_pb': '志望動機・PBとの兼ね合い',
    'sales_reality': '営業現場の泥臭さへの理解',
    'relocation': '全国転勤・地方配属の受け止め',
    'other_companies': '他社選考状況と比較軸',
    'reverse_q': '逆質問',
    'closing': 'クロージング・今後の案内',
}


@dataclass(frozen=True, slots=True)
class TopicMeta:
    topic_id: str
    label: str
    intents: tuple[str, ...] = ()
    waiting: bool = False


# Provisional initial topic shown before the first mid-stage TurnAnalysis completes.
INITIAL_SETUP_TOPIC = TopicMeta(
    topic_id='setup',
    label='挨拶・接続確認',
    intents=('opening',),
    waiting=False,
)


def initial_setup_topic() -> TopicMeta:
    """Return the localized provisional initial topic for the active UI language."""
    return TopicMeta(
        topic_id=INITIAL_SETUP_TOPIC.topic_id,
        label=tr('transcript.initial_setup_topic'),
        intents=INITIAL_SETUP_TOPIC.intents,
        waiting=False,
    )


@dataclass(frozen=True, slots=True)
class TopicInfo:
    topic_id: str
    label: str
    intents: tuple[str, ...]
    color: str


@dataclass(frozen=True, slots=True)
class PairedTurnRow:
    topic: TopicInfo
    is_topic_start: bool
    is_topic_end: bool
    turn_index: int
    fragment: Fragment
    answer_key: int | None
    side_backchannels: tuple[tuple[int, Fragment], ...] = ()
    waiting: bool = False


def topic_map_from_dialogue_state(state: DialogueState) -> dict[int, TopicMeta]:
    """Build an end_ns -> TopicMeta map directly from live/replay DialogueState Layer 2 SpeechUnits."""
    if not state.units:
        return {}
    topic_by_unit: dict[str, TopicMeta] = {}
    for topic in state.topics:
        meta = TopicMeta(
            topic_id=topic.topic_id,
            label=topic.label,
            intents=topic.intents,
            waiting=False,
        )
        for uid in topic.unit_ids:
            topic_by_unit[uid] = meta

    pending_ids = set(state.pending_interviewer_ids)
    result: dict[int, TopicMeta] = {}
    last_meta = initial_setup_topic()
    for unit in state.units:
        assigned = topic_by_unit.get(unit.unit_id)
        is_waiting = unit.unit_id in pending_ids
        if assigned is not None:
            last_meta = assigned
            result[unit.end_ns] = TopicMeta(
                topic_id=assigned.topic_id,
                label=assigned.label,
                intents=assigned.intents,
                waiting=is_waiting,
            )
        else:
            result[unit.end_ns] = TopicMeta(
                topic_id=last_meta.topic_id,
                label=last_meta.label,
                intents=last_meta.intents,
                waiting=is_waiting,
            )
    return result


def load_session_topic_map(workspace_root: Path | None, conversation) -> dict[int, TopicMeta]:
    """Build end_ns -> TopicMeta map from dialogue_checkpoints.json (if matching) or checkpoints.json."""
    if workspace_root is None or conversation is None:
        return {}
    turn_index_by_id = {t.id: idx for idx, t in enumerate(conversation.turns, 1)}

    # 1. Prefer dialogue_checkpoints.json when it targets this session.
    dc_path = workspace_root / 'dialogue_checkpoints.json'
    if dc_path.is_file():
        try:
            doc = json.loads(dc_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            doc = None
        if isinstance(doc, dict) and doc.get('session_id') == conversation.id:
            by_turn: dict[str, dict] = {
                row['turn_id']: row for row in doc.get('checkpoints', []) if isinstance(row, dict) and 'turn_id' in row
            }
            # Collect intents per topic_group so header badges reflect the topic's substantive intents.
            group_intents: dict[str, list[str]] = {}
            group_has_no_action: set[str] = set()
            for row in by_turn.values():
                grp = str(row.get('topic_group') or 'general')
                for intent in row.get('expected_intents') or ():
                    if intent == 'no_action':
                        group_has_no_action.add(grp)
                        continue
                    if intent not in group_intents.setdefault(grp, []):
                        group_intents[grp].append(intent)
            for grp in group_has_no_action:
                if not group_intents.get(grp):
                    group_intents[grp] = ['no_action']

            result: dict[int, TopicMeta] = {}
            current_group = 'setup'
            for idx, turn in enumerate(conversation.turns, 1):
                cp = by_turn.get(turn.id)
                waiting = False
                if cp is not None:
                    current_group = str(cp.get('topic_group') or current_group)
                    waiting = cp.get('expected_action') == 'wait'
                label = _TOPIC_GROUP_LABELS.get(current_group, current_group)
                result[idx] = TopicMeta(
                    topic_id=current_group,
                    label=label,
                    intents=tuple(group_intents.get(current_group, ())),
                    waiting=waiting,
                )
            return result

    # 2. Fallback to standard checkpoints.json (each interviewer checkpoint defines a topic segment).
    cp_path = workspace_root / 'checkpoints.json'
    if cp_path.is_file():
        try:
            doc = json.loads(cp_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            doc = None
        if isinstance(doc, dict):
            rows = [
                row for row in doc.get('checkpoints', [])
                if isinstance(row, dict) and row.get('session_id') == conversation.id
            ]
            if rows:
                by_idx = {
                    turn_index_by_id[row['turn_id']]: row
                    for row in rows if row.get('turn_id') in turn_index_by_id
                }
                result = {}
                cur_id = 'topic-0'
                cur_label = '会話'
                cur_intents: tuple[str, ...] = ()
                topic_num = 0
                for idx, turn in enumerate(conversation.turns, 1):
                    cp = by_idx.get(idx)
                    if cp is not None:
                        topic_num += 1
                        cur_intents = tuple(cp.get('intents') or ())
                        cur_id = f'topic-{topic_num:02d}'
                        cur_label = f'話題 {topic_num}'
                    result[idx] = TopicMeta(topic_id=cur_id, label=cur_label, intents=cur_intents, waiting=False)
                return result
    return {}


def topic_accent_color(
    intents: Iterable[str],
    tags: TagRegistry = DEFAULT_TAG_REGISTRY,
) -> str:
    """Resolve the TopicSegment accent color from its primary non-no_action intent tag."""
    primary = next((i for i in intents if i and i != 'no_action'), None)
    if primary is None:
        return NEUTRAL_TOPIC_COLOR
    _, color = tags.style_for(primary)
    return color


def build_topic_rows(
    fragments: Iterable[Fragment],
    *,
    topic_map: Mapping[int, TopicMeta] | None = None,
    answer_keys: frozenset[int] = frozenset(),
    tags: TagRegistry = DEFAULT_TAG_REGISTRY,
) -> list[PairedTurnRow]:
    """Group fragments into TopicInfo segments and pair intervening backchannels beside the speaker's bubble."""
    frags = list(fragments)
    if not frags:
        return []
    tmap = topic_map or {}

    info_by_topic: dict[str, TopicInfo] = {}
    fallback_topic_num = 0
    current_fallback_id = 'topic-01'
    last_meta: TopicMeta | None = None

    def resolve_meta(turn_num: int, frag: Fragment) -> TopicMeta:
        nonlocal fallback_topic_num, current_fallback_id, last_meta
        # Unfinalized (interim) fragments are never in topic_map (and their dummy end_ns == start_ns
        # can collide with an earlier finalized turn's end_ns on soft_pause splits), so always attach
        # them directly to the immediately preceding topic.
        if not frag.final:
            if last_meta is not None:
                return TopicMeta(
                    topic_id=last_meta.topic_id,
                    label=last_meta.label,
                    intents=last_meta.intents,
                    waiting=False,
                )
            last_meta = initial_setup_topic()
            return last_meta
        # Try matching by fragment.end_ns (replay uses 1-based end_ns == turn_num) or turn_num.
        meta = tmap.get(frag.end_ns) or tmap.get(turn_num)
        if meta is not None:
            last_meta = meta
            return meta
        # Utterances arriving while topic_map is active stay inside the preceding topic.
        if tmap:
            if last_meta is not None:
                return TopicMeta(
                    topic_id=last_meta.topic_id,
                    label=last_meta.label,
                    intents=last_meta.intents,
                    waiting=False,
                )
            last_meta = initial_setup_topic()
            return last_meta
        if frag.speaker == Speaker.INTERVIEWER and not is_backchannel(frag.text):
            fallback_topic_num += 1
            current_fallback_id = f'topic-{fallback_topic_num:02d}'
        elif fallback_topic_num == 0:
            fallback_topic_num = 1
            current_fallback_id = 'topic-01'
        fb = TopicMeta(topic_id=current_fallback_id, label=f"{tr('transcript.topic_prefix')} {fallback_topic_num}")
        last_meta = fb
        return fb

    def get_info(meta: TopicMeta) -> TopicInfo:
        existing = info_by_topic.get(meta.topic_id)
        if existing is None or (not existing.intents and meta.intents):
            info_by_topic[meta.topic_id] = TopicInfo(
                topic_id=meta.topic_id,
                label=meta.label,
                intents=meta.intents,
                color=topic_accent_color(meta.intents, tags),
            )
        return info_by_topic[meta.topic_id]

    raw_rows: list[dict] = []
    for idx, frag in enumerate(frags, 1):
        meta = resolve_meta(idx, frag)
        info = get_info(meta)
        bc = frag.final and is_backchannel(frag.text)
        # Attach finalized short backchannel beside the immediately preceding opposite-speaker bubble
        # so the primary speaker's topic flow stays visually unbroken without hijacking interim speech.
        if bc and raw_rows and raw_rows[-1]['fragment'].speaker != frag.speaker:
            raw_rows[-1]['side_backchannels'].append((idx, frag))
            continue

        key = (
            frag.end_ns
            if (frag.final and frag.speaker == Speaker.INTERVIEWER and frag.end_ns in answer_keys)
            else None
        )
        raw_rows.append({
            'topic': info,
            'turn_index': idx,
            'fragment': frag,
            'answer_key': key,
            'side_backchannels': [],
            'waiting': meta.waiting,
        })

    rows: list[PairedTurnRow] = []
    for i, item in enumerate(raw_rows):
        prev_tid = raw_rows[i - 1]['topic'].topic_id if i > 0 else None
        next_tid = raw_rows[i + 1]['topic'].topic_id if i + 1 < len(raw_rows) else None
        tid = item['topic'].topic_id
        rows.append(PairedTurnRow(
            topic=item['topic'],
            is_topic_start=(tid != prev_tid),
            is_topic_end=(tid != next_tid),
            turn_index=item['turn_index'],
            fragment=item['fragment'],
            answer_key=item['answer_key'],
            side_backchannels=tuple(item['side_backchannels']),
            waiting=item['waiting'],
        ))
    return rows
