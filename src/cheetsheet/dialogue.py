"""Two-layer dialogue state (Utterance / TopicSegment) and shared normalization utilities.

Pluggable mid-stage analyzers live under `cheetsheet.analyzers` and are re-exported here
for backwards compatibility.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
import re

from .core import Cutoff, Speaker, Utterance
from .taxonomy import TagRegistry


class TurnAction(StrEnum):
    WAIT = 'wait'
    CONTINUE = 'continue'
    SHIFT = 'shift'


class TopicStatus(StrEnum):
    ACTIVE = 'active'
    CLOSED = 'closed'


@dataclass(frozen=True, slots=True)
class AnalyzedPart:
    intent: str
    question: str = ''


@dataclass(frozen=True, slots=True)
class TurnAnalysis:
    action: TurnAction
    topic_label: str = ''
    resolved_question: str = ''
    parts: tuple[AnalyzedPart, ...] = ()
    utterance_ids: tuple[str, ...] = ()

    @property
    def intents(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(p.intent for p in self.parts))

    @property
    def is_no_action(self) -> bool:
        return bool(self.parts) and all(p.intent == 'no_action' for p in self.parts)


@dataclass(frozen=True, slots=True)
class TopicSegment:
    topic_id: str
    label: str
    status: TopicStatus
    utterance_ids: tuple[str, ...] = ()
    resolved_question: str = ''
    intents: tuple[str, ...] = ()
    spoken_points: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RecordedUtterance:
    turn_id: str
    utterance: Utterance
    backchannel: bool = False


# Layer 0 (0ms deterministic filter): short backchannels that must not break an interviewer's question
# or trigger answer generation when spoken by the interviewer during the applicant's answer.
_BACKCHANNEL_TOKEN = (
    r'(?:はい|はいはい|ええ|うん|うんうん|なるほど|なるほどですね|そうですね|そうなんですね|'
    r'ああ|あー|あ|ええと|えーと|承知しました|分かりました|わかりました|'
    r'ありがとうございます|ありがとうございました|よろしくお願いいたします|よろしくお願いします)'
)
_BACKCHANNEL_RE = re.compile(
    rf'^(?:{_BACKCHANNEL_TOKEN}(?:[、,\s]*{_BACKCHANNEL_TOKEN})*)[。！!？?\s]*$'
)


def is_backchannel(text: str) -> bool:
    """Return True only for short, content-free backchannels."""
    stripped = text.strip()
    if not stripped or len(stripped) > 28:
        return False
    return bool(_BACKCHANNEL_RE.fullmatch(stripped))


_SENTENCE_SPLIT_RE = re.compile(r'[。！？!?]+|\n+')
_LEAD_FILLER_RE = re.compile(
    r'^(?:(?:はい|ええ|あ|あー|えーと|ええと|あの|まあ|そうですね|ありがとうございます|よろしくお願いいたします)[、,\s]+)+'
)
_MAX_SPOKEN_POINTS = 12


def extract_spoken_points_local(text: str, *, max_points: int = 3) -> tuple[str, ...]:
    """0ms deterministic extraction of concise spoken points from an applicant's finalized utterance."""
    points: list[str] = []
    for raw in _SENTENCE_SPLIT_RE.split(text.strip()):
        segment = raw.strip()
        if not segment or is_backchannel(segment):
            continue
        cleaned = _LEAD_FILLER_RE.sub('', segment).strip('、, ')
        if not cleaned or len(cleaned) < 8 or is_backchannel(cleaned):
            continue
        compact = cleaned if len(cleaned) <= 42 else cleaned[:41].rstrip('、, ') + '…'
        if compact not in points:
            points.append(compact)
        if len(points) >= max_points:
            break
    return tuple(points)


class DialogueState:
    """Maintains Layer 1 (immutable raw utterances) and Layer 2 (structured TopicSegments)."""

    def __init__(self) -> None:
        self._utterances: list[RecordedUtterance] = []
        self._by_id: dict[str, RecordedUtterance] = {}
        self._topics: list[TopicSegment] = []
        self._pending_interviewer_ids: list[str] = []

    def clone(self) -> DialogueState:
        """Return an independent shallow copy safe to inspect/advance on a worker thread."""
        copied = DialogueState()
        copied._utterances = list(self._utterances)
        copied._by_id = dict(self._by_id)
        copied._topics = list(self._topics)
        copied._pending_interviewer_ids = list(self._pending_interviewer_ids)
        return copied

    @classmethod
    def from_cutoff(cls, cutoff: Cutoff) -> DialogueState:
        """Build a temporary single-turn/prefix DialogueState from a Cutoff."""
        state = cls()
        history = cutoff.history
        for idx, utt in enumerate(history, 1):
            state.record(f'c{idx:04d}', utt)
        q = cutoff.question.strip()
        if q and (not state.pending_interviewer_ids or state._by_id[state.pending_interviewer_ids[-1]].utterance.text.strip() != q):
            end_ns = max((u.end_ns for u in history), default=cutoff.time_ns)
            start_ns = min(end_ns, cutoff.time_ns)
            state.record(f'c{len(history) + 1:04d}', Utterance(Speaker.INTERVIEWER, start_ns, max(start_ns, end_ns), q))
        return state

    @property
    def utterances(self) -> tuple[RecordedUtterance, ...]:
        return tuple(self._utterances)

    @property
    def topics(self) -> tuple[TopicSegment, ...]:
        return tuple(self._topics)

    @property
    def active_topic(self) -> TopicSegment | None:
        for topic in reversed(self._topics):
            if topic.status == TopicStatus.ACTIVE:
                return topic
        return None

    @property
    def pending_interviewer_ids(self) -> tuple[str, ...]:
        return tuple(self._pending_interviewer_ids)

    def pending_interviewer_utterances(self) -> tuple[RecordedUtterance, ...]:
        return tuple(self._by_id[tid] for tid in self._pending_interviewer_ids if tid in self._by_id)

    def record(self, turn_id: str, utterance: Utterance) -> RecordedUtterance:
        """Append a finalized real utterance to Layer 1 without ever mutating raw text."""
        if turn_id in self._by_id:
            raise ValueError(f'重複した発話 ID です: {turn_id}')
        bc = is_backchannel(utterance.text)
        rec = RecordedUtterance(turn_id=turn_id, utterance=utterance, backchannel=bc)
        self._utterances.append(rec)
        self._by_id[turn_id] = rec

        if utterance.speaker == Speaker.INTERVIEWER:
            if not bc:
                self._pending_interviewer_ids.append(turn_id)
            # Default-attach every utterance (including backchannels and pending interviewer speech)
            # to the active topic immediately so UI only performs one action: creating a new topic on SHIFT.
            self._attach_to_active_topic((turn_id,))
        else:
            # Always attach applicant utterances (including backchannels) to the active topic;
            # substantive speech also clears any prior unanswered interviewer buffer and extracts spoken points.
            if not bc:
                self._pending_interviewer_ids.clear()
                self._attach_to_active_topic((turn_id,), spoken_points=extract_spoken_points_local(utterance.text))
            else:
                self._attach_to_active_topic((turn_id,))
        return rec

    def _attach_to_active_topic(self, turn_ids: Sequence[str], *, spoken_points: Sequence[str] = ()) -> None:
        if not turn_ids or not self._topics:
            return
        for idx in range(len(self._topics) - 1, -1, -1):
            if self._topics[idx].status == TopicStatus.ACTIVE:
                cur = self._topics[idx]
                merged = tuple(dict.fromkeys((*cur.utterance_ids, *turn_ids)))
                merged_points = tuple(dict.fromkeys((*cur.spoken_points, *(p.strip() for p in spoken_points if p.strip()))))[-_MAX_SPOKEN_POINTS:]
                self._topics[idx] = replace(cur, utterance_ids=merged, spoken_points=merged_points)
                return

    def record_spoken_points(
        self,
        points: Sequence[str],
        *,
        topic_id: str | None = None,
        replace_existing: bool = False,
    ) -> TopicSegment | None:
        """Append (or refine) concise applicant spoken points on a topic without blocking generation."""
        cleaned = tuple(dict.fromkeys(p.strip() for p in points if isinstance(p, str) and p.strip()))
        if not cleaned:
            return self.active_topic
        for idx in range(len(self._topics) - 1, -1, -1):
            cur = self._topics[idx]
            if (topic_id is not None and cur.topic_id == topic_id) or (topic_id is None and cur.status == TopicStatus.ACTIVE):
                merged = cleaned[-_MAX_SPOKEN_POINTS:] if replace_existing else tuple(
                    dict.fromkeys((*cur.spoken_points, *cleaned))
                )[-_MAX_SPOKEN_POINTS:]
                updated = replace(cur, spoken_points=merged)
                self._topics[idx] = updated
                return updated
        return None

    def active_spoken_points(self) -> tuple[str, ...]:
        topic = self.active_topic
        return topic.spoken_points if topic is not None else ()

    def _has_substantive_user_utterance(self, topic: TopicSegment) -> bool:
        return any(
            tid in self._by_id
            and self._by_id[tid].utterance.speaker == Speaker.USER
            and not self._by_id[tid].backchannel
            for tid in topic.utterance_ids
        )

    def _should_absorb_consecutive_shift(self, cur: TopicSegment, analysis: TurnAnalysis) -> bool:
        """Prevent duplicate SHIFT when an interviewer splits one topic intro + question without an applicant answer."""
        if self._has_substantive_user_utterance(cur):
            return False
        if analysis.topic_label and cur.label and analysis.topic_label == cur.label:
            return True
        if not cur.intents or cur.intents == ('no_action',):
            return True
        if analysis.intents and set(cur.intents) == set(analysis.intents):
            return True
        return False

    def apply_analysis(self, analysis: TurnAnalysis) -> TopicSegment | None:
        """Apply a mid-stage analyzer decision to Layer 2 TopicSegments."""
        if analysis.action == TurnAction.WAIT:
            return self.active_topic

        consumed_ids = tuple(analysis.utterance_ids or self._pending_interviewer_ids)
        self._pending_interviewer_ids.clear()

        active = self.active_topic
        effective_continue = (
            active is not None
            and (
                analysis.action == TurnAction.CONTINUE
                or (analysis.action == TurnAction.SHIFT and self._should_absorb_consecutive_shift(active, analysis))
            )
        )
        if effective_continue:
            for idx in range(len(self._topics) - 1, -1, -1):
                if self._topics[idx].status == TopicStatus.ACTIVE:
                    cur = self._topics[idx]
                    merged_ids = tuple(dict.fromkeys((*cur.utterance_ids, *consumed_ids)))
                    if analysis.is_no_action:
                        updated = replace(cur, utterance_ids=merged_ids)
                    else:
                        updated = replace(
                            cur,
                            label=analysis.topic_label or cur.label,
                            utterance_ids=merged_ids,
                            resolved_question=analysis.resolved_question or cur.resolved_question,
                            intents=analysis.intents or cur.intents,
                        )
                    self._topics[idx] = updated
                    return updated

        # SHIFT (or first topic creation): detach consumed_ids AND any subsequent utterances that arrived
        # while the async analyzer was in-flight from the tail of the previous active topic, and move
        # them together into the newly created TopicSegment.
        consumed_set = set(consumed_ids)
        moved_ids: list[str] = []
        for idx in range(len(self._topics)):
            if self._topics[idx].status == TopicStatus.ACTIVE:
                cur = self._topics[idx]
                cut_positions = [i for i, tid in enumerate(cur.utterance_ids) if tid in consumed_set]
                if cut_positions:
                    cut_idx = min(cut_positions)
                    remaining = cur.utterance_ids[:cut_idx]
                    moved_ids.extend(cur.utterance_ids[cut_idx:])
                else:
                    remaining = cur.utterance_ids
                self._topics[idx] = replace(cur, status=TopicStatus.CLOSED, utterance_ids=remaining)

        new_ids = tuple(dict.fromkeys((*moved_ids, *consumed_ids)))
        moved_points: list[str] = []
        for tid in new_ids:
            rec = self._by_id.get(tid)
            if rec is not None and rec.utterance.speaker == Speaker.USER and not rec.backchannel:
                for p in extract_spoken_points_local(rec.utterance.text):
                    if p not in moved_points:
                        moved_points.append(p)

        new_topic = TopicSegment(
            topic_id=f'topic-{len(self._topics) + 1:03d}',
            label=analysis.topic_label or f'話題 {len(self._topics) + 1}',
            status=TopicStatus.ACTIVE,
            utterance_ids=new_ids,
            resolved_question=analysis.resolved_question,
            intents=analysis.intents,
            spoken_points=tuple(moved_points[-_MAX_SPOKEN_POINTS:]),
        )
        self._topics.append(new_topic)
        return new_topic

    def cutoff_for_active_topic(self, *, include_full_history: bool = False, max_history_turns: int = 24) -> Cutoff | None:
        """Build a Cutoff scoped to the active TopicSegment (or full cross-topic history when requested)."""
        topic = self.active_topic
        if topic is None or not topic.resolved_question.strip():
            return None
        if include_full_history:
            all_utts = tuple(turn.utterance for turn in self._utterances[-max_history_turns:])
            if not all_utts:
                return None
            time_ns = max(u.end_ns for u in all_utts)
            return Cutoff(time_ns=time_ns, history=all_utts, question=topic.resolved_question)
        topic_utts = tuple(
            self._by_id[tid].utterance
            for tid in topic.utterance_ids
            if tid in self._by_id and not self._by_id[tid].backchannel
        )
        if not topic_utts:
            return None
        time_ns = max(u.end_ns for u in topic_utts)
        return Cutoff(time_ns=time_ns, history=topic_utts, question=topic.resolved_question)


def _normalize_analysis(
    raw: dict,
    *,
    pending_ids: tuple[str, ...],
    pending_text: str,
    has_active_topic: bool,
    tags: TagRegistry,
) -> TurnAnalysis:
    action_str = str(raw.get('action') or 'wait').strip()
    try:
        action = TurnAction(action_str)
    except ValueError:
        action = TurnAction.WAIT

    topic_label = str(raw.get('topic_label') or '').strip()
    resolved_question = str(raw.get('resolved_question') or '').strip()

    raw_parts = raw.get('parts') or []
    parsed: list[AnalyzedPart] = []
    for row in raw_parts:
        if not isinstance(row, dict):
            continue
        intent_id = str(row.get('intent') or '').strip()
        if not tags.has(intent_id):
            continue
        q = str(row.get('question') or '').strip()
        parsed.append(AnalyzedPart(intent=intent_id, question=q))

    actionable_ids = tags.actionable_ids()
    has_actionable = any(p.intent in actionable_ids for p in parsed)
    if has_actionable:
        parsed = [p for p in parsed if p.intent in actionable_ids]

    # Deduplicate intents while keeping order.
    deduped: list[AnalyzedPart] = []
    seen: set[str] = set()
    for part in parsed:
        if part.intent not in seen:
            seen.add(part.intent)
            deduped.append(part)

    # If the analyzer emitted WAIT or no valid parts, keep utterances buffered without state transition.
    if action == TurnAction.WAIT or not deduped:
        return TurnAnalysis(action=TurnAction.WAIT, topic_label='', resolved_question='', parts=(), utterance_ids=())

    if action == TurnAction.CONTINUE and not has_active_topic:
        action = TurnAction.SHIFT

    is_no_action = all(p.intent == 'no_action' for p in deduped)
    if is_no_action:
        resolved_question = ''
    elif not resolved_question:
        resolved_question = pending_text

    return TurnAnalysis(
        action=action,
        topic_label=topic_label,
        resolved_question=resolved_question,
        parts=tuple(deduped[:4]),
        utterance_ids=pending_ids,
    )


_ANALYZER_EXPORTS = frozenset({
    'DEFAULT_ANALYZER',
    'AnalyzerSpec',
    'DialogueAnalyzer',
    'build_analyzer',
    'get_analyzer_spec',
    'list_analyzers',
    'register_analyzer',
    'run_analyzers_parallel',
    'unregister_analyzer',
    'HEURISTIC_ANALYZER_SPEC',
    'HeuristicDialogueAnalyzer',
    'LLM_ANALYZER_SPEC',
    'LLMDialogueAnalyzer',
    '_build_llm_instructions',
    '_build_llm_schema',
})


def __getattr__(name: str):
    """Lazily re-export pluggable analyzer symbols without introducing circular imports."""
    if name not in _ANALYZER_EXPORTS:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    from . import analyzers
    if hasattr(analyzers, name):
        return getattr(analyzers, name)
    from .analyzers import heuristic_offline, llm_stateful_v1
    for mod in (llm_stateful_v1, heuristic_offline):
        if hasattr(mod, name):
            return getattr(mod, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
