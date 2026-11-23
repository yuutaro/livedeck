"""Interview state and answer workflow; independent of GUI, STT and LLM SDKs."""

from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Protocol


class Speaker(StrEnum):
    INTERVIEWER = "i"
    USER = "u"


@dataclass(frozen=True, slots=True)
class Utterance:
    speaker: Speaker
    start_ns: int
    end_ns: int
    text: str

    def __post_init__(self) -> None:
        if not 0 <= self.start_ns <= self.end_ns or not self.text.strip():
            raise ValueError("Final utterances require text and a valid time range")


@dataclass(frozen=True, slots=True)
class Cutoff:
    time_ns: int
    history: tuple[Utterance, ...]
    question: str


@dataclass(frozen=True, slots=True)
class InterviewSettings:
    situation: str = ""
    answer_policy: str = ""


@dataclass(frozen=True, slots=True)
class Source:
    id: str
    path: str
    first_line: int
    last_line: int
    text: str


@dataclass(frozen=True, slots=True)
class AnswerRequest:
    cutoff: Cutoff
    settings: InterviewSettings
    evidence: tuple[Source, ...]


@dataclass(frozen=True, slots=True)
class AnswerDelta:
    text: str = ""
    citation_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Proposal:
    cutoff: Cutoff
    text: str = ""
    citations: tuple[Source, ...] = ()


class Search(Protocol):
    def search(self, cutoff: Cutoff) -> tuple[Source, ...]: ...


class AnswerModel(Protocol):
    def stream(self, request: AnswerRequest) -> AsyncIterator[AnswerDelta]: ...


class Interview:
    def __init__(self) -> None:
        self._history: list[Utterance] = []
        self._proposals: list[Proposal] = []

    @property
    def history(self) -> tuple[Utterance, ...]:
        return tuple(sorted(self._history, key=lambda turn: (turn.start_ns, turn.end_ns)))

    @property
    def proposals(self) -> tuple[Proposal, ...]:
        return tuple(self._proposals)

    def record(self, turn: Utterance) -> None:
        """Accept only finalized real speech from the app's input adapter."""
        self._history.append(turn)

    def snapshot(self, time_ns: int, *, after_ns: int | None = None) -> Cutoff | None:
        """Call after STT has finished flushing both speakers through time_ns."""
        history = tuple(turn for turn in self.history if turn.end_ns <= time_ns)
        fragments: list[str] = []
        for turn in reversed(history):
            if after_ns is not None and turn.end_ns <= after_ns:
                continue
            if turn.speaker == Speaker.INTERVIEWER:
                fragments.append(turn.text.strip())
            elif fragments:
                break
        if not fragments:
            return None
        return Cutoff(time_ns, history, "\n".join(reversed(fragments)))

    async def propose(
        self, cutoff: Cutoff, settings: InterviewSettings, search: Search, model: AnswerModel
    ) -> AsyncIterator[Proposal]:
        evidence = search.search(cutoff)
        allowed = {source.id: source for source in evidence}
        proposal = Proposal(cutoff)
        citations: dict[str, Source] = {}
        stream = model.stream(AnswerRequest(cutoff, settings, evidence))
        try:
            async for delta in stream:
                for key in delta.citation_ids:
                    if key in allowed:
                        citations[key] = allowed[key]
                updated = replace(proposal, text=proposal.text + delta.text,
                                  citations=tuple(citations.values()))
                if updated != proposal:
                    proposal = updated
                    if proposal.text.strip():
                        yield proposal
        finally:
            # The OpenAI implementation is an async generator owning the HTTP stream.
            close = getattr(stream, "aclose", None)
            if close is not None:
                await close()
        if proposal.text.strip():
            self._proposals.append(proposal)
