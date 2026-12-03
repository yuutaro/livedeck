"""Interview state and answer workflow; independent of GUI, STT and LLM SDKs."""

from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Protocol, runtime_checkable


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
    target_id: str = ""


@dataclass(frozen=True, slots=True)
class Source:
    id: str
    path: str
    first_line: int
    last_line: int
    text: str
    document_id: str = ""
    kind: str = "experience"
    target_id: str = ""
    headings: tuple[str, ...] = ()
    title: str = ""
    summary: str = ""
    mode: str = "auto"
    cautions: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AnswerRequest:
    cutoff: Cutoff
    settings: InterviewSettings
    evidence: tuple[Source, ...]
    spoken_points: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AnswerDelta:
    text: str = ""
    citation_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Proposal:
    cutoff: Cutoff
    text: str = ""
    citations: tuple[Source, ...] = ()
    intents: tuple[str, ...] = ()
    ranked_record_ids: tuple[str, ...] = ()
    format_id: str = "plain"
    payload: dict | None = None


class Search(Protocol):
    def search(self, cutoff: Cutoff) -> tuple[Source, ...]: ...


class AnswerModel(Protocol):
    def stream(self, request: AnswerRequest) -> AsyncIterator[AnswerDelta]: ...


@dataclass(frozen=True, slots=True)
class AnswerJob:
    request: AnswerRequest
    model: AnswerModel | None = None
    text: str = ""
    ranked: tuple[Source, ...] = ()
    format_id: str = ""
    fixed_citations: tuple[Source, ...] = ()


@dataclass(frozen=True, slots=True)
class AnswerPlan:
    jobs: tuple[AnswerJob, ...]
    intents: tuple[str, ...]


@runtime_checkable
class AnswerPlanner(Protocol):
    async def prepare(self, cutoff: Cutoff, settings: InterviewSettings, search: Search
                      ) -> AnswerPlan: ...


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
        self, cutoff: Cutoff, settings: InterviewSettings, search: Search, model: AnswerModel | AnswerPlanner
    ) -> AsyncIterator[Proposal]:
        if isinstance(model, AnswerPlanner):
            plan = await model.prepare(cutoff, settings, search)
        else:
            ranked = search.search(cutoff)
            plan = AnswerPlan((AnswerJob(AnswerRequest(cutoff, settings, ranked), model, ranked=ranked),), ())
        # Compound turns concatenate per-route results in question order, deduplicating record IDs.
        ranked_ids = tuple(dict.fromkeys(source.document_id for job in plan.jobs
                                        for source in job.ranked if source.document_id))
        proposal = Proposal(cutoff, intents=plan.intents, ranked_record_ids=ranked_ids)
        citations: dict[str, Source] = {}
        if plan.intents:
            yield proposal  # Show the classifier result before the answer arrives.
        for job in plan.jobs:
            allowed = {source.id: source for source in job.request.evidence}
            prefix = "\n\n" if proposal.text.strip() else ""
            if job.model is None:
                for src in job.fixed_citations:
                    citations[src.id] = src
                next_fmt = job.format_id or proposal.format_id
                proposal = replace(
                    proposal,
                    text=proposal.text + prefix + job.text,
                    citations=tuple(citations.values()),
                    format_id=next_fmt,
                )
                yield proposal
                continue
            next_fmt = job.format_id or proposal.format_id
            stream = job.model.stream(job.request)
            try:
                async for delta in stream:
                    for key in delta.citation_ids:
                        if key in allowed:
                            citations[key] = allowed[key]
                    text = prefix + delta.text if delta.text else ""
                    if text:
                        prefix = ""
                    updated = replace(
                        proposal,
                        text=proposal.text + text,
                        citations=tuple(citations.values()),
                        format_id=next_fmt,
                    )
                    if updated != proposal:
                        proposal = updated
                        if proposal.text.strip():
                            yield proposal
            finally:
                close = getattr(stream, "aclose", None)
                if close is not None:
                    await close()
        if proposal.text.strip():
            self._proposals.append(proposal)
