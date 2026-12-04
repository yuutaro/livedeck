"""Three-layer dialogue state (Raw STTChunk -> SpeechUnit -> TopicSegment) and shared utilities.

Pluggable mid-stage analyzers live under `livedeck.analyzers` and pluggable Stage 1.5
refiners live under `livedeck.refiners`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from enum import StrEnum
from itertools import count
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
    shift_start_unit_id: str = ''

    @property
    def intents(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(p.intent for p in self.parts))

    @property
    def is_no_action(self) -> bool:
        return bool(self.parts) and all(p.intent == 'no_action' for p in self.parts)


@dataclass(frozen=True, slots=True)
class ChunkSpan:
    """Half-open character range [start_char, end_char) within a Layer 1 raw STT chunk."""

    chunk_id: str
    start_char: int
    end_char: int


def align_source_spans(
    chunks: Sequence[tuple[str, str]],
    refined_texts: Sequence[str],
) -> tuple[tuple[ChunkSpan, ...], ...]:
    """Compute ChunkSpan tuples mapping each refined text back to raw chunk character ranges.

    Handles 1->1, N->1 (merge), 1->N (split), and N->M (re-segment) uniformly with 0ms
    standard-library sequence alignment and proportional fallback when text is heavily rewritten.
    """
    n_out = len(refined_texts)
    if n_out == 0:
        return ()
    valid_chunks = [(str(cid), str(txt)) for cid, txt in chunks if str(cid)]
    if not valid_chunks:
        return tuple(() for _ in range(n_out))
    if n_out == 1:
        return (tuple(ChunkSpan(cid, 0, len(txt)) for cid, txt in valid_chunks),)

    # Build concatenated coordinate space over source raw chunks.
    chunk_ranges: list[tuple[str, int, int]] = []
    raw_parts: list[str] = []
    offset = 0
    for cid, txt in valid_chunks:
        end = offset + len(txt)
        chunk_ranges.append((cid, offset, end))
        raw_parts.append(txt)
        offset = end
    raw_joined = ''.join(raw_parts)
    raw_len = len(raw_joined)

    ref_bounds: list[int] = [0]
    for txt in refined_texts:
        ref_bounds.append(ref_bounds[-1] + len(txt))
    ref_joined = ''.join(refined_texts)
    ref_len = len(ref_joined)

    if raw_len == 0 or ref_len == 0:
        first_cid, first_txt = valid_chunks[0]
        return tuple((ChunkSpan(first_cid, 0, len(first_txt)),) for _ in range(n_out))

    opcodes = SequenceMatcher(None, raw_joined, ref_joined, autojunk=False).get_opcodes()

    def _map_ref_pos(pos: int) -> int:
        if pos <= 0:
            return 0
        if pos >= ref_len:
            return raw_len
        for tag, i1, i2, j1, j2 in opcodes:
            if j1 <= pos <= j2:
                if tag == 'equal':
                    return i1 + (pos - j1)
                if j2 == j1:
                    return i1
                ratio = (pos - j1) / (j2 - j1)
                return i1 + round((i2 - i1) * ratio)
        return round(raw_len * (pos / ref_len))

    raw_bounds: list[int] = [0]
    for b in ref_bounds[1:-1]:
        mapped = max(raw_bounds[-1], min(raw_len, _map_ref_pos(b)))
        raw_bounds.append(mapped)
    raw_bounds.append(raw_len)

    results: list[tuple[ChunkSpan, ...]] = []
    for idx in range(n_out):
        a = raw_bounds[idx]
        b = raw_bounds[idx + 1]
        spans: list[ChunkSpan] = []
        for cid, c_start, c_end in chunk_ranges:
            lo = max(a, c_start)
            hi = min(b, c_end)
            if hi > lo:
                spans.append(ChunkSpan(cid, lo - c_start, hi - c_start))
        if not spans:
            # Degenerate zero-width boundary: anchor to the chunk covering `a` so provenance is never lost.
            anchor_cid, anchor_start, anchor_end = chunk_ranges[-1]
            for cid, c_start, c_end in chunk_ranges:
                if c_start <= a <= c_end:
                    anchor_cid, anchor_start, anchor_end = cid, c_start, c_end
                    break
            pos = max(0, min(anchor_end - anchor_start, a - anchor_start))
            spans.append(ChunkSpan(anchor_cid, pos, pos))
        results.append(tuple(spans))
    return tuple(results)


@dataclass(frozen=True, slots=True)
class SpeechUnit:
    """Layer 2 semantic utterance entity (1:1 with GUI transcript bubble and TopicSegment member)."""

    unit_id: str
    speaker: Speaker
    start_ns: int
    end_ns: int
    text: str
    source_chunk_ids: tuple[str, ...] = ()
    backchannel: bool = False
    refined: bool = False
    uncertain_spans: tuple[tuple[str, float], ...] = ()
    first_token_prob: float | None = None
    source_spans: tuple[ChunkSpan, ...] = ()

    def __post_init__(self) -> None:
        if not self.source_chunk_ids and self.source_spans:
            object.__setattr__(
                self,
                'source_chunk_ids',
                tuple(dict.fromkeys(s.chunk_id for s in self.source_spans)),
            )

    def to_utterance(self) -> Utterance:
        return Utterance(self.speaker, self.start_ns, self.end_ns, self.text)


@dataclass(frozen=True, slots=True)
class RefinementResult:
    """Atomic Layer 2 replacement produced by a Stage 1.5 TranscriptRefiner.

    Supports 1->1 (typo fix), N->1 (merge), 1->N (split), and N->M (re-segment) edits.
    """

    replace_unit_ids: tuple[str, ...] = ()
    new_units: tuple[SpeechUnit, ...] = ()
    refiner_id: str = ''
    changed: bool = False
    latency_ms: int = 0
    warning: str = ''


@dataclass(frozen=True, slots=True)
class TopicSegment:
    """Layer 3 topic segment defined over Layer 2 SpeechUnit IDs."""

    topic_id: str
    label: str
    status: TopicStatus
    unit_ids: tuple[str, ...] = ()
    resolved_question: str = ''
    intents: tuple[str, ...] = ()
    spoken_points: tuple[str, ...] = ()

    @property
    def utterance_ids(self) -> tuple[str, ...]:
        """Backwards-compatible alias for `unit_ids`."""
        return self.unit_ids


@dataclass(frozen=True, slots=True)
class RecordedUtterance:
    """Layer 1 immutable raw STT chunk."""

    turn_id: str
    utterance: Utterance
    backchannel: bool = False
    uncertain_spans: tuple[tuple[str, float], ...] = ()
    first_token_prob: float | None = None


# Layer 0 (0ms deterministic filter): short backchannels that must not break an interviewer's question
# or trigger answer generation when spoken by the interviewer during the applicant's answer.
_BACKCHANNEL_LEAD = r'(?:ああ|あー|あ)'
_BACKCHANNEL_TOKEN = (
    r'(?:はい|はいはい|ええ|うんうん|なるほど|なるほどですね|そうですね|そうなんですね|'
    r'承知しました|分かりました|わかりました|'
    r'ありがとうございます|ありがとうございました|よろしくお願いいたします|よろしくお願いします)'
)
_BACKCHANNEL_RE = re.compile(
    rf'^(?:{_BACKCHANNEL_LEAD}[、,\s]*)?(?:{_BACKCHANNEL_TOKEN}(?:[、,\s]*{_BACKCHANNEL_TOKEN})*)[。！!？?\s]*$'
)
_EN_BACKCHANNEL_LEAD = r'(?:oh|ah|uh|mm|well)'
_EN_BACKCHANNEL_TOKEN = (
    r'(?:uh[\-\s]?huh|mm[\-\s]?hmm|mhm|yeah|yep|yes|of course|right|sure|okay|ok|'
    r'got it|i see|makes sense|that makes sense|totally|great|nice|'
    r'thank you|thanks|sounds good|sounds great)'
)
_EN_BACKCHANNEL_RE = re.compile(
    rf'^(?:{_EN_BACKCHANNEL_LEAD}[,.\s]+)?(?:{_EN_BACKCHANNEL_TOKEN}(?:[,.\s]+{_EN_BACKCHANNEL_TOKEN})*)[.,!?\s]*$',
    re.IGNORECASE,
)


def is_backchannel(text: str) -> bool:
    """Return True only for short, content-free backchannels."""
    stripped = text.strip()
    if not stripped or len(stripped) > 28:
        return False
    return bool(_BACKCHANNEL_RE.fullmatch(stripped) or _EN_BACKCHANNEL_RE.fullmatch(stripped))


_SENTENCE_SPLIT_RE = re.compile(r'[。！？!?]+|\n+|(?<!\d)\.(?!\d)(?=\s|$)')
_LEAD_FILLER_RE = re.compile(
    r'^(?:'
    r'(?:はい|ええ|あ|あー|えーと|ええと|あの|まあ|そうですね|ありがとうございます|よろしくお願いいたします)[、,\s]+'
    r'|(?:sure|well|um|uh|yes|yeah|actually|honestly|oh|so|right)[,\s]+'
    r')+',
    re.IGNORECASE,
)
_MAX_SPOKEN_POINTS = 12


def _compact_spoken_point(text: str) -> str:
    """Shorten a spoken point using a language-appropriate character limit."""
    is_ascii_like = text.isascii()
    limit = 84 if is_ascii_like else 42
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    if is_ascii_like and ' ' in cut:
        word_cut = cut.rsplit(' ', 1)[0]
        if len(word_cut) >= limit // 2:
            cut = word_cut
    return cut.rstrip('、, ') + '…'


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
        compact = _compact_spoken_point(cleaned)
        if compact not in points:
            points.append(compact)
        if len(points) >= max_points:
            break
    return tuple(points)


class DialogueState:
    """Maintains 3-layer dialogue state:

    - Layer 1 (`raw_chunks` / `utterances`): immutable raw STT chunks
    - Layer 2 (`units`): refined semantic SpeechUnits (1:1 with GUI bubbles)
    - Layer 3 (`topics`): TopicSegments defined over Layer 2 SpeechUnit IDs
    """

    def __init__(self) -> None:
        self._raw_chunks: list[RecordedUtterance] = []
        self._raw_by_id: dict[str, RecordedUtterance] = {}
        self._units: list[SpeechUnit] = []
        self._units_by_id: dict[str, SpeechUnit] = {}
        self._topics: list[TopicSegment] = []
        self._pending_interviewer_ids: list[str] = []
        self._consumed_interviewer_ids: set[str] = set()
        self._consumed_unit_texts: dict[str, str] = {}
        self._unit_seq = count(1)
        self._replaced_by: dict[str, tuple[str, ...]] = {}

    def set_next_unit_seq(self, next_seq: int) -> None:
        """Reset the monotonic unit ID counter (used when restoring a saved session)."""
        self._unit_seq = count(max(1, int(next_seq)))

    def allocate_unit_id(self) -> str:
        """Allocate a unique monotonic Layer 2 SpeechUnit ID (`u0001`, `u0002`, ...)."""
        while True:
            uid = f'u{next(self._unit_seq):04d}'
            if uid not in self._units_by_id and uid not in self._replaced_by:
                return uid

    def clone(self) -> DialogueState:
        """Return an independent shallow copy safe to inspect/advance on a worker thread.

        Shares `_unit_seq` (`itertools.count`) with the parent so IDs allocated on a worker
        thread never collide or drift when applied back to the main thread.
        """
        copied = DialogueState()
        copied._raw_chunks = list(self._raw_chunks)
        copied._raw_by_id = dict(self._raw_by_id)
        copied._units = list(self._units)
        copied._units_by_id = dict(self._units_by_id)
        copied._topics = list(self._topics)
        copied._pending_interviewer_ids = list(self._pending_interviewer_ids)
        copied._consumed_interviewer_ids = set(self._consumed_interviewer_ids)
        copied._consumed_unit_texts = dict(self._consumed_unit_texts)
        copied._unit_seq = self._unit_seq
        copied._replaced_by = dict(self._replaced_by)
        return copied

    @classmethod
    def from_cutoff(cls, cutoff: Cutoff) -> DialogueState:
        """Build a temporary single-turn/prefix DialogueState from a Cutoff."""
        state = cls()
        history = cutoff.history
        for idx, utt in enumerate(history, 1):
            state.record(f'c{idx:04d}', utt)
        q = cutoff.question.strip()
        if q and (
            not state.pending_interviewer_ids
            or state._units_by_id[state.pending_interviewer_ids[-1]].text.strip() != q
        ):
            end_ns = max((u.end_ns for u in history), default=cutoff.time_ns)
            start_ns = min(end_ns, cutoff.time_ns)
            state.record(f'c{len(history) + 1:04d}', Utterance(Speaker.INTERVIEWER, start_ns, max(start_ns, end_ns), q))
        return state

    @property
    def raw_chunks(self) -> tuple[RecordedUtterance, ...]:
        """Layer 1: immutable raw STT chunks."""
        return tuple(self._raw_chunks)

    @property
    def utterances(self) -> tuple[RecordedUtterance, ...]:
        """Backwards-compatible alias for Layer 1 `raw_chunks`."""
        return tuple(self._raw_chunks)

    @property
    def units(self) -> tuple[SpeechUnit, ...]:
        """Layer 2: semantic SpeechUnits (1:1 with GUI transcript bubbles)."""
        return tuple(self._units)

    def raw_chunk_by_id(self, chunk_id: str) -> RecordedUtterance | None:
        return self._raw_by_id.get(chunk_id)

    def unit_by_id(self, unit_id: str) -> SpeechUnit | None:
        return self._units_by_id.get(unit_id)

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
        """Pending interviewer Layer 2 SpeechUnit IDs."""
        return tuple(self._pending_interviewer_ids)

    def pending_interviewer_units(self) -> tuple[SpeechUnit, ...]:
        """Return pending interviewer Layer 2 SpeechUnits."""
        return tuple(self._units_by_id[uid] for uid in self._pending_interviewer_ids if uid in self._units_by_id)

    def resolve_unit_ids(self, unit_ids: Sequence[str]) -> tuple[str, ...]:
        """Resolve unit IDs (or raw chunk IDs) to current Layer 2 unit IDs across merges/splits."""
        if not unit_ids:
            return ()
        resolved: list[str] = []
        for uid in unit_ids:
            if uid in self._units_by_id:
                resolved.append(uid)
                continue
            # Follow replacement provenance graph (handles multi-step splits/re-segments).
            if uid in self._replaced_by:
                stack = list(reversed(self._replaced_by[uid]))
                visited: set[str] = {uid}
                found_via_graph = False
                while stack:
                    cur = stack.pop()
                    if cur in visited:
                        continue
                    visited.add(cur)
                    if cur in self._units_by_id:
                        resolved.append(cur)
                        found_via_graph = True
                    elif cur in self._replaced_by:
                        stack.extend(reversed(self._replaced_by[cur]))
                if found_via_graph:
                    continue
            # Fallback: resolve Layer 1 raw chunk IDs via source_chunk_ids.
            for unit in self._units:
                if uid in unit.source_chunk_ids:
                    resolved.append(unit.unit_id)
        return tuple(dict.fromkeys(resolved))

    def resolve_unconsumed_interviewer_ids(self, unit_ids: Sequence[str]) -> tuple[str, ...]:
        """Return current non-backchannel interviewer unit IDs from `unit_ids` not yet consumed by apply_analysis."""
        out: list[str] = []
        for uid in self.resolve_unit_ids(unit_ids):
            unit = self._units_by_id.get(uid)
            if (
                unit is not None
                and unit.speaker == Speaker.INTERVIEWER
                and not unit.backchannel
                and uid not in self._consumed_interviewer_ids
            ):
                out.append(uid)
        return tuple(out)

    def restore_pending_ids(self, unit_ids: Sequence[str]) -> tuple[str, ...]:
        """Restore unconsumed interviewer unit IDs into pending buffer when cleared before analysis ran."""
        if self._pending_interviewer_ids:
            return tuple(self._pending_interviewer_ids)
        restored = self.resolve_unconsumed_interviewer_ids(unit_ids)
        if restored:
            self._pending_interviewer_ids = list(restored)
        return restored

    def pending_interviewer_utterances(self) -> tuple[RecordedUtterance, ...]:
        """Backwards-compatible view of pending interviewer SpeechUnits as RecordedUtterance."""
        return tuple(
            RecordedUtterance(
                turn_id=unit.unit_id,
                utterance=unit.to_utterance(),
                backchannel=unit.backchannel,
            )
            for unit in self.pending_interviewer_units()
        )

    def units_for_topic(self, topic: TopicSegment) -> tuple[SpeechUnit, ...]:
        return tuple(self._units_by_id[uid] for uid in topic.unit_ids if uid in self._units_by_id)

    def topic_id_for_unit(self, unit_id: str) -> str | None:
        for topic in reversed(self._topics):
            if unit_id in topic.unit_ids:
                return topic.topic_id
        return None

    def record(
        self,
        turn_id: str,
        utterance: Utterance,
        *,
        uncertain_spans: Sequence[tuple[str, float]] = (),
        first_token_prob: float | None = None,
    ) -> RecordedUtterance:
        """Append a finalized STT chunk to Layer 1 and project a provisional 1:1 SpeechUnit to Layer 2."""
        if turn_id in self._raw_by_id:
            raise ValueError(f'重複した発話 ID です: {turn_id}')
        bc = is_backchannel(utterance.text)
        norm_spans = tuple((str(s), float(p)) for s, p in uncertain_spans if isinstance(s, str) and s.strip())
        rec = RecordedUtterance(
            turn_id=turn_id,
            utterance=utterance,
            backchannel=bc,
            uncertain_spans=norm_spans,
            first_token_prob=first_token_prob,
        )
        self._raw_chunks.append(rec)
        self._raw_by_id[turn_id] = rec

        unit_id = self.allocate_unit_id()
        unit = SpeechUnit(
            unit_id=unit_id,
            speaker=utterance.speaker,
            start_ns=utterance.start_ns,
            end_ns=utterance.end_ns,
            text=utterance.text,
            source_chunk_ids=(turn_id,),
            backchannel=bc,
            refined=False,
            uncertain_spans=norm_spans,
            first_token_prob=first_token_prob,
            source_spans=(ChunkSpan(turn_id, 0, len(utterance.text)),),
        )
        self._units.append(unit)
        self._units_by_id[unit.unit_id] = unit

        if utterance.speaker == Speaker.INTERVIEWER:
            if not bc:
                self._pending_interviewer_ids.append(unit.unit_id)
            # Default-attach every unit (including backchannels and pending interviewer speech)
            # to the active topic immediately so UI only performs one action: creating a new topic on SHIFT.
            self._attach_to_active_topic((unit.unit_id,))
        else:
            # Always attach applicant units (including backchannels) to the active topic;
            # substantive speech also clears any prior unanswered interviewer buffer and extracts spoken points.
            if not bc:
                self._pending_interviewer_ids.clear()
                self._attach_to_active_topic((unit.unit_id,), spoken_points=extract_spoken_points_local(utterance.text))
            else:
                self._attach_to_active_topic((unit.unit_id,))
        return rec

    def apply_refinement(self, result: RefinementResult) -> tuple[SpeechUnit, ...]:
        """Atomically replace Layer 2 SpeechUnits and propagate ID updates to pending buffer & Layer 3 topics."""
        if not result.changed or not result.replace_unit_ids:
            return ()
        replace_set = set(result.replace_unit_ids)
        matched_positions = [i for i, u in enumerate(self._units) if u.unit_id in replace_set]
        if not matched_positions:
            return ()

        first_idx = min(matched_positions)
        surviving_ids = {u.unit_id for u in self._units if u.unit_id not in replace_set}

        # Assign unique Layer 2 IDs (`uXXXX`) for unallocated or colliding new units.
        allocated_new: list[SpeechUnit] = []
        seen_new_ids: set[str] = set()
        for u in result.new_units:
            uid = u.unit_id
            if not uid or uid in surviving_ids or uid in seen_new_ids:
                uid = self.allocate_unit_id()
            seen_new_ids.add(uid)
            allocated_new.append(replace(u, unit_id=uid) if uid != u.unit_id else u)

        new_units = tuple(allocated_new)
        new_unit_ids = tuple(u.unit_id for u in new_units)
        new_unit_id_set = set(new_unit_ids)

        # Record provenance graph so stale IDs (from async workers/analysis) resolve accurately.
        for old_id in result.replace_unit_ids:
            if old_id not in new_unit_id_set:
                self._replaced_by[old_id] = new_unit_ids

        # 1. Replace in Layer 2 `_units` and `_units_by_id`.
        is_contiguous = (matched_positions[-1] - matched_positions[0] + 1 == len(matched_positions))
        if is_contiguous or len(new_units) <= 1:
            updated_units: list[SpeechUnit] = []
            inserted = False
            for i, u in enumerate(self._units):
                if i == first_idx and not inserted:
                    updated_units.extend(new_units)
                    inserted = True
                if u.unit_id in replace_set:
                    self._units_by_id.pop(u.unit_id, None)
                    continue
                updated_units.append(u)
            if not inserted:
                updated_units.extend(new_units)
            self._units = updated_units
        else:
            # Non-contiguous replacement with multiple outputs (e.g. an opposite-speaker backchannel
            # sits between `prev_unit` and `target`): place each new unit at its source chunk's slot
            # so interleaved backchannels keep their natural chronological position.
            chunk_pos: dict[str, int] = {}
            for i, u in enumerate(self._units):
                for cid in u.source_chunk_ids:
                    chunk_pos.setdefault(cid, i)
            survivors: list[tuple[int, int, SpeechUnit]] = []
            for i, u in enumerate(self._units):
                if u.unit_id in replace_set:
                    self._units_by_id.pop(u.unit_id, None)
                    continue
                survivors.append((i, 0, u))
            placed_new: list[tuple[int, int, SpeechUnit]] = []
            prev_slot = first_idx
            for order_idx, u in enumerate(new_units):
                slot = prev_slot
                cids = tuple(s.chunk_id for s in u.source_spans) or u.source_chunk_ids
                for cid in cids:
                    if cid in chunk_pos:
                        slot = max(prev_slot, chunk_pos[cid])
                        break
                prev_slot = slot
                placed_new.append((slot, 1 + order_idx, u))
            merged_entries = sorted((*survivors, *placed_new), key=lambda item: (item[0], item[1]))
            self._units = [item[2] for item in merged_entries]

        for u in new_units:
            self._units_by_id[u.unit_id] = u

        # 2. Replace in `_pending_interviewer_ids`, avoiding re-queuing an already-consumed unit
        #    whose text did not actually change.
        if any(uid in replace_set for uid in self._pending_interviewer_ids):
            pending_new = [
                u.unit_id for u in new_units
                if u.speaker == Speaker.INTERVIEWER
                and not u.backchannel
                and self._consumed_unit_texts.get(u.unit_id) != u.text
            ]
            new_pending: list[str] = []
            pending_inserted = False
            for uid in self._pending_interviewer_ids:
                if uid in replace_set:
                    if not pending_inserted:
                        new_pending.extend(pending_new)
                        pending_inserted = True
                    continue
                new_pending.append(uid)
            self._pending_interviewer_ids = list(dict.fromkeys(new_pending))

        if any(uid in replace_set for uid in self._consumed_interviewer_ids):
            self._consumed_interviewer_ids.difference_update(replace_set)
            for uid in replace_set:
                self._consumed_unit_texts.pop(uid, None)
            for u in new_units:
                if u.speaker == Speaker.INTERVIEWER and not u.backchannel:
                    self._consumed_interviewer_ids.add(u.unit_id)
                    self._consumed_unit_texts[u.unit_id] = u.text

        # 3. Replace in Layer 3 `TopicSegment.unit_ids` and refresh applicant `spoken_points`.
        for idx, cur in enumerate(self._topics):
            if not any(uid in replace_set for uid in cur.unit_ids):
                continue
            replaced_ids: list[str] = []
            topic_inserted = False
            for uid in cur.unit_ids:
                if uid in replace_set:
                    if not topic_inserted:
                        replaced_ids.extend(new_unit_ids)
                        topic_inserted = True
                    continue
                replaced_ids.append(uid)
            deduped_ids = tuple(dict.fromkeys(replaced_ids))
            extra_points: list[str] = []
            for u in new_units:
                if u.speaker == Speaker.USER and not u.backchannel:
                    for p in extract_spoken_points_local(u.text):
                        if p not in extra_points:
                            extra_points.append(p)
            merged_points = (
                tuple(dict.fromkeys((*cur.spoken_points, *extra_points)))[-_MAX_SPOKEN_POINTS:]
                if extra_points else cur.spoken_points
            )
            self._topics[idx] = replace(cur, unit_ids=deduped_ids, spoken_points=merged_points)

        return new_units

    def _attach_to_active_topic(self, unit_ids: Sequence[str], *, spoken_points: Sequence[str] = ()) -> None:
        if not unit_ids or not self._topics:
            return
        for idx in range(len(self._topics) - 1, -1, -1):
            if self._topics[idx].status == TopicStatus.ACTIVE:
                cur = self._topics[idx]
                merged = tuple(dict.fromkeys((*cur.unit_ids, *unit_ids)))
                merged_points = tuple(dict.fromkeys((*cur.spoken_points, *(p.strip() for p in spoken_points if p.strip()))))[-_MAX_SPOKEN_POINTS:]
                self._topics[idx] = replace(cur, unit_ids=merged, spoken_points=merged_points)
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

    def closed_topic_summaries(self, *, max_topics: int = 8) -> tuple[str, ...]:
        """Return compact summaries of closed topics (label + key spoken points) for reverse-question context."""
        summaries: list[str] = []
        for topic in self._topics:
            if topic.status != TopicStatus.CLOSED:
                continue
            if topic.intents and all(i in ('opening', 'closing', 'no_action') for i in topic.intents):
                continue
            if topic.spoken_points:
                pts = ' / '.join(topic.spoken_points[:2])
                summaries.append(f'{topic.label}: {pts}')
            elif topic.label:
                summaries.append(topic.label)
        return tuple(summaries[-max_topics:])

    def _has_substantive_user_utterance(self, topic: TopicSegment) -> bool:
        return any(
            uid in self._units_by_id
            and self._units_by_id[uid].speaker == Speaker.USER
            and not self._units_by_id[uid].backchannel
            for uid in topic.unit_ids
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
        """Apply a mid-stage analyzer decision to Layer 3 TopicSegments."""
        if analysis.action == TurnAction.WAIT:
            return self.active_topic

        raw_consumed = tuple(analysis.utterance_ids or self._pending_interviewer_ids)
        consumed_ids = self.resolve_unit_ids(raw_consumed) or raw_consumed
        self._consumed_interviewer_ids.update(consumed_ids)
        for uid in consumed_ids:
            unit = self._units_by_id.get(uid)
            if unit is not None:
                self._consumed_unit_texts[uid] = unit.text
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
                    merged_ids = tuple(dict.fromkeys((*cur.unit_ids, *consumed_ids)))
                    if analysis.is_no_action:
                        updated = replace(cur, unit_ids=merged_ids)
                    else:
                        updated = replace(
                            cur,
                            label=analysis.topic_label or cur.label,
                            unit_ids=merged_ids,
                            resolved_question=analysis.resolved_question or cur.resolved_question,
                            intents=analysis.intents or cur.intents,
                        )
                    self._topics[idx] = updated
                    return updated

        # SHIFT (or first topic creation): when `shift_start_unit_id` splits `consumed_ids`,
        # keep leading reaction units in the previous active topic and only move from `shift_start_unit_id`
        # onward (plus any subsequent units that arrived while async analysis was in-flight) into the new topic.
        keep_ids: tuple[str, ...] = ()
        shift_ids: tuple[str, ...] = consumed_ids
        resolved_shift_start = ''
        if active is not None and analysis.shift_start_unit_id:
            if analysis.shift_start_unit_id in consumed_ids:
                resolved_shift_start = analysis.shift_start_unit_id
            else:
                candidates = self.resolve_unit_ids((analysis.shift_start_unit_id,))
                resolved_shift_start = next((cid for cid in candidates if cid in consumed_ids), '')
        if active is not None and resolved_shift_start:
            split_idx = consumed_ids.index(resolved_shift_start)
            if split_idx > 0:
                keep_ids = consumed_ids[:split_idx]
                shift_ids = consumed_ids[split_idx:]

        shift_set = set(shift_ids)
        moved_ids: list[str] = []
        had_active = False
        for idx in range(len(self._topics)):
            if self._topics[idx].status == TopicStatus.ACTIVE:
                had_active = True
                cur = self._topics[idx]
                cut_positions = [i for i, uid in enumerate(cur.unit_ids) if uid in shift_set]
                if cut_positions:
                    cut_idx = min(cut_positions)
                    remaining = cur.unit_ids[:cut_idx]
                    moved_ids.extend(cur.unit_ids[cut_idx:])
                else:
                    remaining = cur.unit_ids
                if keep_ids:
                    remaining = tuple(dict.fromkeys((*remaining, *keep_ids)))
                self._topics[idx] = replace(cur, status=TopicStatus.CLOSED, unit_ids=remaining)

        if not had_active and shift_set:
            # First topic creation: include any substantive units that arrived *after* the last
            # shifted unit while async analysis was in-flight (preserving existing backchannel exclusion).
            unit_positions = [i for i, u in enumerate(self._units) if u.unit_id in shift_set]
            if unit_positions:
                last_pos = max(unit_positions)
                moved_ids.extend(
                    u.unit_id for u in self._units[last_pos + 1:]
                    if not u.backchannel
                )

        new_ids = tuple(dict.fromkeys((*shift_ids, *moved_ids))) if not had_active else tuple(dict.fromkeys((*moved_ids, *shift_ids)))
        moved_points: list[str] = []
        for uid in new_ids:
            unit = self._units_by_id.get(uid)
            if unit is not None and unit.speaker == Speaker.USER and not unit.backchannel:
                for p in extract_spoken_points_local(unit.text):
                    if p not in moved_points:
                        moved_points.append(p)

        new_topic = TopicSegment(
            topic_id=f'topic-{len(self._topics) + 1:03d}',
            label=analysis.topic_label or f'話題 {len(self._topics) + 1}',
            status=TopicStatus.ACTIVE,
            unit_ids=new_ids,
            resolved_question=analysis.resolved_question,
            intents=analysis.intents,
            spoken_points=tuple(moved_points[-_MAX_SPOKEN_POINTS:]),
        )
        self._topics.append(new_topic)
        return new_topic

    def cutoff_for_active_topic(self, *, include_full_history: bool = False, max_history_turns: int = 24) -> Cutoff | None:
        """Build a Cutoff from Layer 2 SpeechUnits scoped to the active TopicSegment (or full history)."""
        topic = self.active_topic
        if topic is None or not topic.resolved_question.strip():
            return None
        if include_full_history:
            all_utts = tuple(unit.to_utterance() for unit in self._units[-max_history_turns:])
            if not all_utts:
                return None
            time_ns = max(u.end_ns for u in all_utts)
            return Cutoff(time_ns=time_ns, history=all_utts, question=topic.resolved_question)
        topic_utts = tuple(
            self._units_by_id[uid].to_utterance()
            for uid in topic.unit_ids
            if uid in self._units_by_id and not self._units_by_id[uid].backchannel
        )
        if not topic_utts:
            return None
        time_ns = max(u.end_ns for u in topic_utts)
        return Cutoff(time_ns=time_ns, history=topic_utts, question=topic.resolved_question)


_DISTINCT_PHASE_INTENTS = frozenset({
    'opening',
    'self_intro',
    'experience',
    'motivation',
    'logistics',
    'reverse_question',
    'closing',
})


def _normalize_analysis(
    raw: dict,
    *,
    pending_ids: tuple[str, ...],
    pending_text: str,
    has_active_topic: bool,
    tags: TagRegistry,
    active_topic_intents: Sequence[str] = (),
    pending_texts: Sequence[str] = (),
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
    if action == TurnAction.CONTINUE and not is_no_action and active_topic_intents:
        active_phases = {i for i in active_topic_intents if i in _DISTINCT_PHASE_INTENTS}
        new_phases = {p.intent for p in deduped if p.intent in _DISTINCT_PHASE_INTENTS}
        if active_phases and new_phases and not (active_phases & new_phases):
            action = TurnAction.SHIFT

    shift_start_raw = str(raw.get('shift_start_unit_id') or '').strip()
    shift_start_unit_id = ''
    if action == TurnAction.SHIFT and shift_start_raw and shift_start_raw in pending_ids:
        if pending_ids.index(shift_start_raw) > 0:
            shift_start_unit_id = shift_start_raw

    if is_no_action:
        resolved_question = ''
    elif not resolved_question:
        if shift_start_unit_id and pending_texts and len(pending_texts) == len(pending_ids):
            split_idx = pending_ids.index(shift_start_unit_id)
            resolved_question = '\n'.join(t.strip() for t in pending_texts[split_idx:] if t.strip()) or pending_text
        else:
            resolved_question = pending_text

    return TurnAnalysis(
        action=action,
        topic_label=topic_label,
        resolved_question=resolved_question,
        parts=tuple(deduped[:4]),
        utterance_ids=pending_ids,
        shift_start_unit_id=shift_start_unit_id,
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
