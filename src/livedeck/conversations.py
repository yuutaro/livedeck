"""Entity-separated JSONL storage for live interview, practice, and evaluation sessions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import secrets
import shutil
import string
from typing import Any, Literal, Self

from pydantic import Field, model_validator

from .core import Cutoff, Proposal, Source, Speaker, Utterance
from .dialogue import (
    ChunkSpan,
    DialogueState,
    RecordedUtterance,
    SpeechUnit,
    TopicSegment,
    TopicStatus,
    is_backchannel,
)
from .workspace import Strict, atomic_json

_SESSION_ID = re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{2}-[0-9]{2}-[0-9]{2}-[a-z0-9]{5}(?:-[a-z0-9]+)*')
_ALPHABET = string.ascii_lowercase + string.digits

SESSION_INFO_FILE = 'session.json'
RAW_CHUNKS_FILE = 'raw_chunks.jsonl'
SPEECH_UNITS_FILE = 'speech_units.jsonl'
TOPICS_FILE = 'topics.jsonl'
ANSWERS_FILE = 'answers.jsonl'
SESSION_FILES = (
    SESSION_INFO_FILE,
    RAW_CHUNKS_FILE,
    SPEECH_UNITS_FILE,
    TOPICS_FILE,
    ANSWERS_FILE,
)


class SessionInfo(Strict):
    version: Literal[1] = 1
    name: str = Field(min_length=1)
    kind: Literal['practice', 'interview', 'example'] = 'practice'
    started_at: datetime
    variant: Literal['clean', 'live', 'live_stt'] = 'clean'
    base_session_id: str | None = None

    @model_validator(mode='after')
    def require_timezone(self) -> Self:
        if self.started_at.utcoffset() is None or not self.name.strip():
            raise ValueError('Session requires a non-empty name and a timezone-aware timestamp.')
        if self.base_session_id is not None and not _SESSION_ID.fullmatch(self.base_session_id):
            raise ValueError('Invalid base_session_id.')
        return self


class Turn(Strict):
    id: str = Field(pattern=r'^(?:u|t)[0-9]{4,}(?:#[0-9]+)?$')
    speaker: Literal['i', 'u']
    text: str = Field(min_length=1)
    start_ns: int | None = Field(default=None, ge=0)
    end_ns: int | None = Field(default=None, ge=0)

    @model_validator(mode='after')
    def check_turn(self) -> Self:
        if (not self.text.strip() or (self.start_ns is None) != (self.end_ns is None)
                or (self.start_ns is not None and self.start_ns > self.end_ns)):
            raise ValueError('Invalid turn text or start/end timestamps.')
        return self


class SavedRawChunk(Strict):
    chunk_id: str = Field(min_length=1)
    speaker: Literal['i', 'u']
    text: str = Field(min_length=1)
    start_ns: int | None = Field(default=None, ge=0)
    end_ns: int | None = Field(default=None, ge=0)
    backchannel: bool = False
    uncertain_spans: list[tuple[str, float]] = Field(default_factory=list)
    first_token_prob: float | None = None

    @model_validator(mode='after')
    def check_chunk(self) -> Self:
        if (not self.text.strip() or (self.start_ns is None) != (self.end_ns is None)
                or (self.start_ns is not None and self.start_ns > self.end_ns)):
            raise ValueError('Invalid raw chunk text or start/end timestamps.')
        return self


class SavedChunkSpan(Strict):
    chunk_id: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)

    @model_validator(mode='after')
    def check_span(self) -> Self:
        if self.start_char > self.end_char:
            raise ValueError('Invalid chunk span character offsets.')
        return self


class SavedSpeechUnit(Strict):
    unit_id: str = Field(pattern=r'^(?:u|t)[0-9]{4,}(?:#[0-9]+)?$')
    speaker: Literal['i', 'u']
    text: str = Field(min_length=1)
    start_ns: int | None = Field(default=None, ge=0)
    end_ns: int | None = Field(default=None, ge=0)
    source_chunk_ids: list[str] = Field(default_factory=list)
    source_spans: list[SavedChunkSpan] = Field(default_factory=list)
    backchannel: bool = False
    refined: bool = False

    @model_validator(mode='after')
    def check_unit(self) -> Self:
        if (not self.text.strip() or (self.start_ns is None) != (self.end_ns is None)
                or (self.start_ns is not None and self.start_ns > self.end_ns)):
            raise ValueError('Invalid speech unit text or start/end timestamps.')
        return self

    def to_turn(self) -> Turn:
        return Turn(
            id=self.unit_id,
            speaker=self.speaker,
            text=self.text,
            start_ns=self.start_ns,
            end_ns=self.end_ns,
        )


class SavedTopicSegment(Strict):
    topic_id: str = Field(min_length=1)
    label: str = ''
    status: Literal['active', 'closed'] = 'closed'
    unit_ids: list[str] = Field(default_factory=list)
    resolved_question: str = ''
    intents: list[str] = Field(default_factory=list)
    spoken_points: list[str] = Field(default_factory=list)


class SavedCitation(Strict):
    id: str = ''
    path: str = ''
    first_line: int = 1
    last_line: int = 1
    title: str = ''
    summary: str = ''
    text: str = ''
    kind: str = 'experience'
    mode: str = 'searchable'

    def to_source(self) -> Source:
        return Source(
            id=self.id or 'S1',
            path=self.path,
            first_line=max(1, self.first_line),
            last_line=max(max(1, self.first_line), self.last_line),
            text=self.text,
            title=self.title,
            summary=self.summary,
            kind=self.kind,
            mode=self.mode,
        )


class SavedAnswer(Strict):
    answer_key: int = Field(ge=0)
    unit_id: str = ''
    question: str = ''
    text: str = ''
    format_id: str = ''
    intents: list[str] = Field(default_factory=list)
    citations: list[SavedCitation] = Field(default_factory=list)

    def to_proposal(self) -> Proposal:
        cutoff = Cutoff(self.answer_key, (), self.question)
        return Proposal(
            cutoff=cutoff,
            text=self.text,
            citations=tuple(c.to_source() for c in self.citations),
            intents=tuple(self.intents),
            format_id=self.format_id,
        )


def _unit_sort_key(unit_id: str) -> tuple[int, int]:
    base, _, suffix = unit_id.partition('#')
    return int(base[1:]), int(suffix) if suffix else 0


def _validate_turns(turns):
    turns = tuple(turns)
    if not turns:
        raise ValueError('Conversation contains no turns.')
    if any(t.id.startswith('u') for t in turns):
        seen: set[str] = set()
        for t in turns:
            if t.id in seen:
                raise ValueError(f'Duplicate turn ID: {t.id}.')
            seen.add(t.id)
        return turns
    keys = [_unit_sort_key(t.id) for t in turns]
    if keys[0][0] < 1 or any(b <= a for a, b in zip(keys, keys[1:])):
        raise ValueError('Turn IDs must be strictly ascending starting from t0001.')
    return turns


def _validate_speech_units(units: Iterable[SavedSpeechUnit]) -> tuple[SavedSpeechUnit, ...]:
    items = tuple(units)
    if not items:
        raise ValueError('Conversation contains no speech units.')
    seen: set[str] = set()
    for u in items:
        if u.unit_id in seen:
            raise ValueError(f'Duplicate speech unit ID: {u.unit_id}.')
        seen.add(u.unit_id)
    return items


def _read_jsonl(path: Path, model_cls, label: str):
    if not path.exists():
        return ()
    items = []
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if line.strip():
            try:
                items.append(model_cls.model_validate_json(line))
            except ValueError:
                raise ValueError(f'Invalid JSONL record in {label} at line {number}.') from None
    return tuple(items)


def _write_jsonl(path: Path, items: Iterable[Strict]) -> None:
    content = ''.join(item.model_dump_json(exclude_none=True) + '\n' for item in items)
    path.write_text(content, encoding='utf-8')


def read_turns(path: Path) -> tuple[Turn, ...]:
    """Read Turn records from a `speech_units.jsonl` (or Turn-formatted JSONL) file."""
    turns = []
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if line.strip():
            try:
                turns.append(SavedSpeechUnit.model_validate_json(line).to_turn())
            except ValueError:
                try:
                    turns.append(Turn.model_validate_json(line))
                except ValueError:
                    raise ValueError(f'Invalid conversation record at line {number}.') from None
    return _validate_turns(turns)


def _prefix(when):
    return when.astimezone(timezone.utc).strftime('%Y-%m-%d_%H-%M-%S')


def _suffix():
    return ''.join(secrets.choice(_ALPHABET) for _ in range(5))


@dataclass(frozen=True, slots=True)
class SavedConversation:
    id: str
    info: SessionInfo
    turns: tuple[Turn, ...]
    raw_chunks: tuple[SavedRawChunk, ...] = ()
    speech_units: tuple[SavedSpeechUnit, ...] = ()
    topics: tuple[SavedTopicSegment, ...] = ()
    answers: tuple[SavedAnswer, ...] = ()

    def to_dialogue_state(self) -> DialogueState:
        """Reconstruct a DialogueState identical to live memory state for TranscriptView rendering."""
        state = DialogueState()
        for idx, rc in enumerate(self.raw_chunks, 1):
            start_ns = rc.start_ns if rc.start_ns is not None else idx
            end_ns = rc.end_ns if rc.end_ns is not None else start_ns
            rec = RecordedUtterance(
                turn_id=rc.chunk_id,
                utterance=Utterance(Speaker(rc.speaker), start_ns, end_ns, rc.text),
                backchannel=rc.backchannel,
                uncertain_spans=tuple((str(s), float(p)) for s, p in rc.uncertain_spans),
                first_token_prob=rc.first_token_prob,
            )
            state._raw_chunks.append(rec)
            state._raw_by_id[rec.turn_id] = rec

        max_u_seq = 0
        for idx, su in enumerate(self.speech_units, 1):
            start_ns = su.start_ns if su.start_ns is not None else idx
            end_ns = su.end_ns if su.end_ns is not None else start_ns
            spans = tuple(
                ChunkSpan(s.chunk_id, s.start_char, s.end_char)
                for s in su.source_spans
            )
            chunk_ids = tuple(su.source_chunk_ids) or tuple(dict.fromkeys(s.chunk_id for s in spans)) or (su.unit_id,)
            unit = SpeechUnit(
                unit_id=su.unit_id,
                speaker=Speaker(su.speaker),
                start_ns=start_ns,
                end_ns=end_ns,
                text=su.text,
                source_chunk_ids=chunk_ids,
                backchannel=su.backchannel,
                refined=su.refined,
                source_spans=spans,
            )
            state._units.append(unit)
            state._units_by_id[unit.unit_id] = unit
            if su.unit_id.startswith('u') and su.unit_id[1:].isdigit():
                max_u_seq = max(max_u_seq, int(su.unit_id[1:]))
        state.set_next_unit_seq(max(max_u_seq + 1, len(self.speech_units) + 1))

        for tp in self.topics:
            state._topics.append(TopicSegment(
                topic_id=tp.topic_id,
                label=tp.label,
                status=TopicStatus(tp.status),
                unit_ids=tuple(tp.unit_ids),
                resolved_question=tp.resolved_question,
                intents=tuple(tp.intents),
                spoken_points=tuple(tp.spoken_points),
            ))
        return state

    def display_fragments(self):
        """Return TranscriptView-ready Fragment tuple from saved SpeechUnits."""
        from .transcript_layout import Fragment

        return tuple(
            Fragment(
                Speaker(u.speaker),
                u.start_ns if u.start_ns is not None else idx,
                u.end_ns if u.end_ns is not None else (u.start_ns if u.start_ns is not None else idx),
                u.text,
                final=True,
                # Backchannels intentionally skip Stage 1.5 refinement; style standalone bubbles as finalized.
                stage='refined' if (u.refined or u.backchannel) else 'stt_final',
            )
            for idx, u in enumerate(self.speech_units, 1)
        )

    def answers_map(self) -> dict[int, tuple[str, Proposal, None]]:
        """Build `{answer_key: (question, Proposal, None)}` for TranscriptView + AnswerViewHost."""
        return {
            ans.answer_key: (ans.question, ans.to_proposal(), None)
            for ans in self.answers
        }


class ConversationStore:
    def __init__(self, workspace_root: Path):
        self.root = workspace_root / 'sessions'

    def list_ids(self) -> tuple[str, ...]:
        if self.root.is_symlink():
            raise ValueError('sessions/ must be a regular directory.')
        if not self.root.exists():
            return ()
        return tuple(sorted(
            (
                p.name for p in self.root.iterdir()
                if _SESSION_ID.fullmatch(p.name) and p.is_dir() and not p.is_symlink()
            ),
            reverse=True,
        ))

    def _session_dir(self, session_id: str) -> Path:
        if not _SESSION_ID.fullmatch(session_id) or self.root.is_symlink():
            raise ValueError('Invalid session ID.')
        path = self.root / session_id
        if path.is_symlink():
            raise ValueError('Session paths must not be symlinks.')
        return path

    def load(self, session_id: str) -> SavedConversation:
        path = self._session_dir(session_id)
        info_path = path / SESSION_INFO_FILE
        units_path = path / SPEECH_UNITS_FILE
        raw_path = path / RAW_CHUNKS_FILE
        topics_path = path / TOPICS_FILE
        answers_path = path / ANSWERS_FILE
        for p in (info_path, units_path, raw_path, topics_path, answers_path):
            if p.is_symlink():
                raise ValueError('Session files must not be symlinks.')
        info = SessionInfo.model_validate_json(info_path.read_bytes())
        if not session_id.startswith(f'{_prefix(info.started_at)}-'):
            raise ValueError('Session ID does not match started_at timestamp.')
        speech_units = _validate_speech_units(_read_jsonl(units_path, SavedSpeechUnit, SPEECH_UNITS_FILE))
        raw_chunks = _read_jsonl(raw_path, SavedRawChunk, RAW_CHUNKS_FILE)
        topics = _read_jsonl(topics_path, SavedTopicSegment, TOPICS_FILE)
        answers = _read_jsonl(answers_path, SavedAnswer, ANSWERS_FILE)
        turns = tuple(u.to_turn() for u in speech_units)
        return SavedConversation(
            id=session_id,
            info=info,
            turns=turns,
            raw_chunks=raw_chunks,
            speech_units=speech_units,
            topics=topics,
            answers=answers,
        )

    def _write_session(
        self,
        info: SessionInfo,
        *,
        raw_chunks: Iterable[SavedRawChunk],
        speech_units: Iterable[SavedSpeechUnit],
        topics: Iterable[SavedTopicSegment],
        answers: Iterable[SavedAnswer],
        overwrite_session_id: str | None = None,
    ) -> SavedConversation:
        validated_units = _validate_speech_units(speech_units)
        raw_tuple = tuple(raw_chunks)
        topics_tuple = tuple(topics)
        answers_tuple = tuple(answers)
        self.root.mkdir(exist_ok=True)
        if self.root.is_symlink():
            raise ValueError('sessions/ must be a regular directory.')
        if overwrite_session_id is not None:
            path = self._session_dir(overwrite_session_id)
            if not overwrite_session_id.startswith(f'{_prefix(info.started_at)}-'):
                raise ValueError('Session ID does not match started_at timestamp.')
            if path.exists():
                if not path.is_dir():
                    raise ValueError('Invalid session directory.')
                shutil.rmtree(path)
            path.mkdir(exist_ok=False)
            try:
                _write_jsonl(path / RAW_CHUNKS_FILE, raw_tuple)
                _write_jsonl(path / SPEECH_UNITS_FILE, validated_units)
                _write_jsonl(path / TOPICS_FILE, topics_tuple)
                _write_jsonl(path / ANSWERS_FILE, answers_tuple)
                atomic_json(path / SESSION_INFO_FILE, info)
            except OSError:
                shutil.rmtree(path, ignore_errors=True)
                raise
            return SavedConversation(
                id=overwrite_session_id,
                info=info,
                turns=tuple(u.to_turn() for u in validated_units),
                raw_chunks=raw_tuple,
                speech_units=validated_units,
                topics=topics_tuple,
                answers=answers_tuple,
            )
        for _ in range(20):
            session_id = f'{_prefix(info.started_at)}-{_suffix()}'
            path = self.root / session_id
            try:
                path.mkdir(exist_ok=False)
            except FileExistsError:
                continue
            try:
                _write_jsonl(path / RAW_CHUNKS_FILE, raw_tuple)
                _write_jsonl(path / SPEECH_UNITS_FILE, validated_units)
                _write_jsonl(path / TOPICS_FILE, topics_tuple)
                _write_jsonl(path / ANSWERS_FILE, answers_tuple)
                atomic_json(path / SESSION_INFO_FILE, info)
            except OSError:
                shutil.rmtree(path, ignore_errors=True)
                raise
            return SavedConversation(
                id=session_id,
                info=info,
                turns=tuple(u.to_turn() for u in validated_units),
                raw_chunks=raw_tuple,
                speech_units=validated_units,
                topics=topics_tuple,
                answers=answers_tuple,
            )
        raise FileExistsError('Failed to allocate a unique session ID.')

    def create(self, info: SessionInfo, turns) -> SavedConversation:
        """Create a session from plain Turn objects (used by evaluation/STT export)."""
        validated = _validate_turns(turns)
        raw_chunks = [
            SavedRawChunk(
                chunk_id=t.id,
                speaker=t.speaker,
                text=t.text,
                start_ns=t.start_ns,
                end_ns=t.end_ns,
                backchannel=is_backchannel(t.text),
            )
            for t in validated
        ]
        speech_units = [
            SavedSpeechUnit(
                unit_id=t.id,
                speaker=t.speaker,
                text=t.text,
                start_ns=t.start_ns,
                end_ns=t.end_ns,
                source_chunk_ids=[t.id],
                source_spans=[SavedChunkSpan(chunk_id=t.id, start_char=0, end_char=len(t.text))],
                backchannel=is_backchannel(t.text),
                refined=False,
            )
            for t in validated
        ]
        return self._write_session(
            info,
            raw_chunks=raw_chunks,
            speech_units=speech_units,
            topics=(),
            answers=(),
        )

    def save_dialogue(
        self,
        info: SessionInfo,
        state: DialogueState,
        answers: Mapping[int, tuple[str, Proposal | None, Any]] | None = None,
        *,
        overwrite_session_id: str | None = None,
    ) -> SavedConversation:
        """Persist a live DialogueState (raw chunks, speech units, topics) and generated answers."""
        raw_chunks = [
            SavedRawChunk(
                chunk_id=r.turn_id,
                speaker=r.utterance.speaker.value,
                text=r.utterance.text,
                start_ns=r.utterance.start_ns,
                end_ns=r.utterance.end_ns,
                backchannel=r.backchannel,
                uncertain_spans=[(s, p) for s, p in r.uncertain_spans],
                first_token_prob=r.first_token_prob,
            )
            for r in state.raw_chunks
        ]
        unit_id_by_end_ns: dict[int, str] = {}
        speech_units = []
        for u in state.units:
            if u.speaker == Speaker.INTERVIEWER:
                unit_id_by_end_ns[u.end_ns] = u.unit_id
            speech_units.append(SavedSpeechUnit(
                unit_id=u.unit_id,
                speaker=u.speaker.value,
                text=u.text,
                start_ns=u.start_ns,
                end_ns=u.end_ns,
                source_chunk_ids=list(u.source_chunk_ids),
                source_spans=[
                    SavedChunkSpan(chunk_id=s.chunk_id, start_char=s.start_char, end_char=s.end_char)
                    for s in u.source_spans
                ],
                backchannel=u.backchannel,
                refined=u.refined,
            ))
        topics = [
            SavedTopicSegment(
                topic_id=t.topic_id,
                label=t.label,
                status=t.status.value,
                unit_ids=list(t.unit_ids),
                resolved_question=t.resolved_question,
                intents=list(t.intents),
                spoken_points=list(t.spoken_points),
            )
            for t in state.topics
        ]
        saved_answers: list[SavedAnswer] = []
        for key, (question, proposal, _timing) in sorted((answers or {}).items()):
            if proposal is None or not (proposal.text.strip() or proposal.intents):
                continue
            saved_answers.append(SavedAnswer(
                answer_key=int(key),
                unit_id=unit_id_by_end_ns.get(int(key), ''),
                question=question or proposal.cutoff.question,
                text=proposal.text,
                format_id=proposal.format_id,
                intents=list(proposal.intents),
                citations=[
                    SavedCitation(
                        id=c.id,
                        path=c.path,
                        first_line=c.first_line,
                        last_line=c.last_line,
                        title=c.title,
                        summary=c.summary,
                        text=c.text,
                        kind=c.kind,
                        mode=c.mode,
                    )
                    for c in proposal.citations
                ],
            ))
        return self._write_session(
            info,
            raw_chunks=raw_chunks,
            speech_units=speech_units,
            topics=topics,
            answers=saved_answers,
            overwrite_session_id=overwrite_session_id,
        )

    def delete(self, session_id: str) -> None:
        path = self._session_dir(session_id)
        if not path.exists():
            return
        if not path.is_dir():
            raise ValueError('Invalid session directory.')
        shutil.rmtree(path)
