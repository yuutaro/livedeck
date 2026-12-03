"""Qt session orchestration; STT and LLM adapters can be replaced in tests."""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean
from time import monotonic_ns

from PySide6.QtCore import QObject, QThread, Signal, Slot

from .audio import REPLAY_EOF_ID
from .core import AnswerModel, AnswerPlanner, Cutoff, Interview, InterviewSettings, Proposal, Search, Speaker, Utterance
from .cue_card_eval import evaluate_cue_card
from .dialogue import DialogueAnalyzer, DialogueState, RefinementResult, TurnAction, TurnAnalysis
from .generation import Timing, analyze_and_generate, generate_answer
from .i18n import tr
from .llm import LLMConfig, extract_spoken_points_llm
from .refiners import TranscriptRefiner
from .scheduler import TurnPipelineScheduler
from .stt_engine import FRAME_NS


@dataclass(frozen=True, slots=True)
class _Request:
    id: int
    frame: int
    started_ns: int
    force: bool = True
    pending_unit_ids: tuple[str, ...] = ()


class AnswerGeneration(QThread):
    update = Signal(object)
    outcome = Signal(object, str)

    def __init__(self, interview, cutoff, settings, search, model, started_ns, parent):
        super().__init__(parent)
        self.interview = interview
        self.cutoff = cutoff
        self.settings = settings
        self.search = search
        self.model = model
        self.started_ns = started_ns
        self.flush_ns = monotonic_ns()
        self._loop = None
        self._task = None
        self.has_answer = False

    def cancel(self):
        self.requestInterruption()
        loop, task = self._loop, self._task
        if loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:  # loop already closed
                pass

    async def _generate(self):
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.current_task()
        if self.isInterruptionRequested():
            return

        def update(proposal):
            self.has_answer |= bool(proposal.text.strip())
            self.update.emit(proposal)

        timing, error = await generate_answer(self.interview, self.cutoff, self.settings, self.search,
                                              self.model, self.started_ns, self.flush_ns, update)
        self.outcome.emit(timing, error)

    def run(self):
        try:
            asyncio.run(self._generate())
        except asyncio.CancelledError:
            pass
        finally:
            self._task = self._loop = None


class DialogueAnswerGeneration(QThread):
    refinement_ready = Signal(int, object)
    analysis_ready = Signal(int, object)
    question_ready = Signal(int, str)
    update = Signal(int, object)
    outcome = Signal(int, object, str)

    def __init__(
        self,
        interview: Interview,
        dialogue: DialogueState,
        cutoff_fallback: Cutoff | None,
        settings: InterviewSettings,
        search: Search,
        analyzer: DialogueAnalyzer,
        planner,
        started_ns: int,
        parent,
        *,
        revision: int = 0,
        refiner: TranscriptRefiner | None = None,
        force: bool = False,
        avoid_repetition: bool = True,
        fallback_pending_ids: tuple[str, ...] = (),
    ):
        super().__init__(parent)
        self.interview = interview
        self.dialogue = dialogue.clone()
        if not self.dialogue.pending_interviewer_ids and fallback_pending_ids:
            self.dialogue.restore_pending_ids(fallback_pending_ids)
        self.cutoff_fallback = cutoff_fallback
        self.settings = settings
        self.search = search
        self.analyzer = analyzer
        self.planner = planner
        self.started_ns = started_ns
        self.flush_ns = monotonic_ns()
        self.revision = revision
        self.refiner = refiner
        self.force = force
        self.avoid_repetition = avoid_repetition
        self._loop = None
        self._task = None
        self.has_answer = False
        self.analysis: TurnAnalysis | None = None
        self.resolved_cutoff: Cutoff | None = None

    @property
    def cutoff(self) -> Cutoff | None:
        return self.resolved_cutoff or self.cutoff_fallback

    def cancel(self):
        self.requestInterruption()
        loop, task = self._loop, self._task
        if loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:  # loop already closed
                pass

    async def _generate(self):
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.current_task()
        if self.isInterruptionRequested():
            return

        def on_refinement(result: RefinementResult):
            if not self.isInterruptionRequested():
                self.refinement_ready.emit(self.revision, result)

        def on_analysis(analysis: TurnAnalysis):
            self.analysis = analysis
            if not self.isInterruptionRequested():
                self.analysis_ready.emit(self.revision, analysis)

        def on_question(question: str):
            if not self.isInterruptionRequested():
                self.question_ready.emit(self.revision, question)

        def update(proposal):
            self.has_answer |= bool(proposal.text.strip())
            self.resolved_cutoff = proposal.cutoff
            if not self.isInterruptionRequested():
                self.update.emit(self.revision, proposal)

        _, timing, error = await analyze_and_generate(
            self.interview,
            self.dialogue,
            self.cutoff_fallback,
            self.settings,
            self.search,
            self.analyzer,
            self.planner,
            self.started_ns,
            self.flush_ns,
            update,
            force=self.force,
            avoid_repetition=self.avoid_repetition,
            refiner=self.refiner,
            on_refinement=on_refinement,
            on_analysis=on_analysis,
            on_question=on_question,
        )
        if not self.isInterruptionRequested():
            self.outcome.emit(self.revision, timing, error)

    def run(self):
        try:
            asyncio.run(self._generate())
        except asyncio.CancelledError:
            pass
        finally:
            self._task = self._loop = None


class SpokenPointsExtraction(QThread):
    """Non-blocking background worker distilling finalized applicant utterances into spoken_points."""
    extracted = Signal(str, tuple)

    def __init__(self, llm_config: LLMConfig, topic_id: str, topic_label: str,
                 existing_points: tuple[str, ...], utterance_text: str, parent=None):
        super().__init__(parent)
        self.llm_config = llm_config
        self.topic_id = topic_id
        self.topic_label = topic_label
        self.existing_points = existing_points
        self.utterance_text = utterance_text
        self._loop = None
        self._task = None

    def cancel(self):
        self.requestInterruption()
        loop, task = self._loop, self._task
        if loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass

    async def _run(self):
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.current_task()
        if self.isInterruptionRequested():
            return
        points = await extract_spoken_points_llm(
            self.llm_config,
            self.utterance_text,
            topic_label=self.topic_label,
            existing_points=self.existing_points,
        )
        if points and not self.isInterruptionRequested():
            self.extracted.emit(self.topic_id, points)

    def run(self):
        try:
            asyncio.run(self._run())
        except asyncio.CancelledError:
            pass
        finally:
            self._task = self._loop = None


class Session(QObject):
    status_changed = Signal(str)
    capabilities_changed = Signal()
    transcript_changed = Signal()
    topics_changed = Signal()
    question_changed = Signal(str)
    proposal_changed = Signal(object)
    timing_changed = Signal(object)
    replay_progress = Signal(int, int)
    pipeline_state_changed = Signal(dict)

    def __init__(self, stt, capture, parent=None):
        super().__init__(parent)
        self.stt, self.capture = stt, capture
        self.interview = Interview()
        self.dialogue = DialogueState()
        self._turn_seq = 0
        self.interims: dict[Speaker, str] = {}
        self.interim_starts: dict[Speaker, int] = {}
        self.status = tr('session.preparing_stt')
        self.status_severity = "normal"
        self._capture_ready = False
        self._auto_answer = False
        self._avoid_repetition = True
        self._replay_mode = False
        self._replay_finished = False
        self._replay_eof_pending = False
        self._replay_speed = 1.0
        self._e2e_snapshot_path: Path | None = None
        self._e2e_meta: dict = {}
        self._e2e_turns: list[dict] = []
        self._e2e_last_proposal: Proposal | None = None
        self._closing = False
        self._previous_cut_ns = None
        self._pending = None
        self._generation = None
        self._spoken_workers: list[SpokenPointsExtraction] = []
        self._reask_after_cancel = False
        self._reask_pending_ids: tuple[str, ...] = ()
        self._seen_requests = 0
        self._settings: InterviewSettings | None = None
        self._search: Search | None = None
        self._model: AnswerModel | None = None
        self._analyzer: DialogueAnalyzer | None = None
        self._refiner: TranscriptRefiner | None = None
        self._refining_interviewer_ids: frozenset[str] = frozenset()
        self._pipeline_state: dict[str, object] = {
            'stt': 'booting',
            'refiner_u': 'idle',
            'refiner_i': 'idle',
            'analyzer': 'idle',
            'responder': 'idle',
            'scheduler': 'idle',
            'rev': 0,
        }
        self.scheduler = TurnPipelineScheduler(self)
        self.scheduler.applicant_refined.connect(self._on_applicant_refined)
        self.scheduler.interviewer_refined.connect(self._on_interviewer_refined)
        self.scheduler.applicant_state_changed.connect(self._on_applicant_refiner_state)
        self.scheduler.interviewer_refiner_state_changed.connect(self._on_interviewer_refiner_state)
        stt.ready.connect(self._stt_ready)
        stt.failed.connect(self._input_failed)
        stt.transcript.connect(self._transcript)
        stt.flushed.connect(self._flushed)
        capture.ready.connect(self._audio_ready)
        capture.failed.connect(self._input_failed)
        if hasattr(capture, 'progress'):
            capture.progress.connect(self._on_replay_progress)

    @property
    def can_start(self):
        return not self._closing and self.stt.is_ready and not self.capture.running and self._generation is None

    @property
    def replay_running(self):
        return self._replay_mode and self.capture.running

    @property
    def can_ask(self):
        return (not self._closing and self._capture_ready and self._pending is None
                and self._generation is None)

    @property
    def pipeline_state(self) -> dict[str, object]:
        return dict(self._pipeline_state)

    @property
    def refining_unit_ids(self) -> frozenset[str]:
        return self._refining_interviewer_ids | self.scheduler.active_refining_unit_ids

    def _emit_pipeline(self, **updates: object) -> None:
        changed = False
        for k, v in updates.items():
            if self._pipeline_state.get(k) != v:
                self._pipeline_state[k] = v
                changed = True
        if changed:
            self.pipeline_state_changed.emit(dict(self._pipeline_state))

    @Slot(bool, tuple)
    def _on_applicant_refiner_state(self, running: bool, _unit_ids: tuple) -> None:
        self._emit_pipeline(refiner_u='running' if running else 'idle')
        if not self._closing:
            self.transcript_changed.emit()

    @Slot(bool, tuple)
    def _on_interviewer_refiner_state(self, running: bool, _unit_ids: tuple) -> None:
        if not self._refining_interviewer_ids:
            self._emit_pipeline(refiner_i='running' if running else 'idle')
        if not self._closing:
            self.transcript_changed.emit()

    @Slot(object)
    def _on_interviewer_refined(self, result: RefinementResult) -> None:
        if self._closing or not self._capture_ready:
            return
        if self.dialogue.apply_refinement(result):
            self.transcript_changed.emit()
            self.topics_changed.emit()

    def _status(self, label, severity="normal"):
        self.status = label
        self.status_severity = severity
        self.status_changed.emit(label)
        self.capabilities_changed.emit()

    def set_stt_initial_prompt(self, prompt: str):
        setter = getattr(self.stt, 'set_initial_prompt', None)
        if setter is None:
            return
        changed = setter(prompt)
        if changed and not self._closing and not self.capture.running and self.stt.is_ready:
            self.stt.stop()
            self._status(tr('session.restarting_glossary'))
            self.boot()

    def set_stt_options(
        self,
        *,
        backend: str = '',
        segmenter: str = 'auto',
        interviewer_silence_ms: int | None = None,
        language: str | None = None,
        local_model: str | None = None,
        api_base_url: str | None = None,
        api_model: str | None = None,
        api_key: str | None = None,
    ):
        setter = getattr(self.stt, 'set_stt_options', None)
        if setter is None:
            return
        kwargs: dict = {
            'backend': backend,
            'segmenter': segmenter,
            'interviewer_silence_ms': interviewer_silence_ms,
            'language': language,
        }
        if local_model is not None:
            kwargs['local_model'] = local_model
        if api_base_url is not None:
            kwargs['api_base_url'] = api_base_url
        if api_model is not None:
            kwargs['api_model'] = api_model
        if api_key is not None:
            kwargs['api_key'] = api_key
        try:
            changed = setter(**kwargs)
        except TypeError:
            changed = setter(
                backend=backend,
                segmenter=segmenter,
                interviewer_silence_ms=interviewer_silence_ms,
                language=language,
            )
        if changed and not self._closing and not self.capture.running and self.stt.is_ready:
            self.stt.stop()
            self._status(tr('session.restarting_stt_options'))
            self.boot()

    def boot(self):
        self.stt.start()

    def start(self, monitor: str, microphone: str, settings: InterviewSettings, search: Search,
              model: AnswerModel | AnswerPlanner, *, auto_answer: bool = False,
              avoid_repetition: bool = True, analyzer: DialogueAnalyzer | None = None,
              refiner: TranscriptRefiner | None = None):
        if not self.can_start:
            return
        self._replay_mode = False
        self._replay_finished = False
        self._replay_eof_pending = False
        self._e2e_snapshot_path = None
        self._e2e_meta = {}
        self._e2e_turns = []
        self._e2e_last_proposal = None
        self._reset_transcript()
        self._settings, self._search, self._model, self._analyzer = settings, search, model, analyzer
        self._refiner = refiner
        self._auto_answer = auto_answer
        self._avoid_repetition = avoid_repetition
        self._status(tr('session.starting_audio'))
        try:
            self.capture.start(monitor, microphone)
        except (ValueError, RuntimeError) as exc:
            self._status(str(exc), "error")
        self.capabilities_changed.emit()

    def start_replay_e2e(
        self,
        paths: tuple[Path, Path],
        settings: InterviewSettings,
        search: Search,
        model: AnswerModel | AnswerPlanner,
        *,
        auto_answer: bool = True,
        avoid_repetition: bool = True,
        analyzer: DialogueAnalyzer | None = None,
        refiner: TranscriptRefiner | None = None,
        speed: float = 1.0,
        monitor_audio: Path | None = None,
        snapshot_path: Path | None = None,
        meta: dict | None = None,
    ):
        if not self.can_start:
            return
        self._replay_mode = True
        self._replay_finished = False
        self._replay_eof_pending = False
        self._replay_speed = max(0.5, min(8.0, float(speed)))
        self._e2e_snapshot_path = snapshot_path
        self._e2e_meta = dict(meta or {})
        self._e2e_turns = []
        self._e2e_last_proposal = None
        self._reset_transcript()
        self._settings, self._search, self._model, self._analyzer = settings, search, model, analyzer
        self._refiner = refiner
        self._auto_answer = auto_answer
        self._avoid_repetition = avoid_repetition
        try:
            self.capture.start_replay(paths, speed=self._replay_speed, monitor_audio=monitor_audio)
        except (FileNotFoundError, EOFError, OSError, ValueError, RuntimeError) as exc:
            self._replay_mode = False
            self._status(tr('session.replay_start_error', error=exc), "error")
        self.capabilities_changed.emit()

    def set_replay_muted(self, muted: bool) -> None:
        if hasattr(self.capture, 'set_monitor_muted'):
            self.capture.set_monitor_muted(muted)

    def _reset_transcript(self):
        self.scheduler.reset(wait=False)
        self._refining_interviewer_ids = frozenset()
        self.interview = Interview()
        self.dialogue = DialogueState()
        self._turn_seq = 0
        self.interims.clear()
        self.interim_starts.clear()
        self._previous_cut_ns = None
        self._reask_after_cancel = False
        self._reask_pending_ids = ()
        self._emit_pipeline(
            refiner_u='idle', refiner_i='idle', analyzer='idle', responder='idle', scheduler='idle',
            rev=self.scheduler.interviewer_revision,
        )
        self.transcript_changed.emit()
        self.topics_changed.emit()
        self.question_changed.emit("")
        self.proposal_changed.emit(None)
        self.timing_changed.emit(None)

    def ask(
        self,
        *,
        force: bool = True,
        pending_unit_ids: tuple[str, ...] = (),
        cutoff_frame: int | None = None,
    ):
        if not self.can_ask:
            return
        self._seen_requests += 1
        started = monotonic_ns()
        snapshot_pending = self.dialogue.pending_interviewer_ids or tuple(pending_unit_ids)
        if not force:
            # Auto-triggered analysis already runs on a finalized `pause=True` segment.
            # Never force-flush the STT capture here, or a long ASR decode delay will
            # mid-word clip the head of the interviewer's next utterance.
            frame = (
                int(cutoff_frame)
                if cutoff_frame is not None
                else max((u.end_ns for u in self.dialogue.units), default=0) // FRAME_NS
            )
            req = _Request(
                self._seen_requests,
                frame,
                started,
                force=False,
                pending_unit_ids=snapshot_pending,
            )
            self._status(tr('session.analyzing_utterance'))
            self._start_generation_for_request(req)
            return
        try:
            frame = self.capture.request_cut(self._seen_requests, speakers=None)
        except RuntimeError as exc:
            self._status(str(exc), "error")
            return
        self._pending = _Request(
            self._seen_requests,
            frame,
            started,
            force=True,
            pending_unit_ids=snapshot_pending,
        )
        self.question_changed.emit("")
        self.proposal_changed.emit(None)
        self.timing_changed.emit(None)
        self._status(tr('session.flushing_stt'))

    @Slot()
    def _stt_ready(self):
        self._emit_pipeline(stt='idle')
        if self._replay_finished:
            snap_note = f" ({self._e2e_snapshot_path.name})" if self._e2e_snapshot_path else ""
            self._status(tr('session.replay_done', snap_note=snap_note))
        else:
            self._status(tr('session.stt_ready'))

    @Slot()
    def _audio_ready(self):
        self._capture_ready = True
        self._emit_pipeline(stt='listening')
        if self._replay_mode:
            self._status(tr('session.replay_running', speed=self._replay_speed))
            return
        self._status(tr('session.listening_auto') if self._auto_answer else tr('session.listening_manual'))

    @Slot(int, int)
    def _on_replay_progress(self, cur_ms: int, total_ms: int):
        if not self._closing and self._replay_mode:
            self.replay_progress.emit(cur_ms, total_ms)

    @Slot(str)
    def _input_failed(self, message):
        if self._closing:
            return
        self._emit_pipeline(stt='error', refiner_u='idle', refiner_i='idle', analyzer='idle', responder='idle', scheduler='idle')
        self._pending = None
        self._capture_ready = False
        self.capture.stop()
        self.stt.stop()  # a fresh capture clock cannot reuse an old STT stream
        if self._generation is not None:
            self._generation.cancel()
        self._status(tr('session.stt_failed_restart', message=message), "error")

    @Slot(object)
    def _transcript(self, event):
        if not self.capture.running or self._closing:
            return
        speaker = Speaker(event["speaker"])
        text = event["text"].strip()
        recorded = None
        if event["type"] == "interim":
            self.interims[speaker] = text
            self.interim_starts[speaker] = event["start_frame"] * FRAME_NS
            self._emit_pipeline(stt='decoding' if text else 'listening')
        else:
            self.interims.pop(speaker, None)
            self.interim_starts.pop(speaker, None)
            self._emit_pipeline(stt='decoding' if self.interims else 'listening')
            if text:
                utterance = Utterance(speaker, event["start_frame"] * FRAME_NS,
                                      event["end_frame"] * FRAME_NS, text)
                self.interview.record(utterance)
                self._turn_seq += 1
                chunk_id = f"t{self._turn_seq:04d}"
                raw_spans = event.get("uncertain_spans") or ()
                first_prob = event.get("first_token_prob")
                recorded = self.dialogue.record(
                    chunk_id,
                    utterance,
                    uncertain_spans=tuple((str(s), float(p)) for s, p in raw_spans if isinstance(s, str)),
                    first_token_prob=float(first_prob) if first_prob is not None else None,
                )
                unit_id = self.dialogue.units[-1].unit_id
                glossary = self._search.glossary_hints() if (self._search is not None and hasattr(self._search, 'glossary_hints')) else ()
                products = self._search.product_readings() if (self._search is not None and hasattr(self._search, 'product_readings')) else ()
                self.scheduler.handle_final_unit(
                    self.dialogue,
                    speaker,
                    unit_id,
                    backchannel=recorded.backchannel,
                    refiner=self._refiner,
                    glossary=glossary,
                    products=products,
                )
                if self._avoid_repetition and speaker is Speaker.USER and not recorded.backchannel:
                    # When LLM refiner is active, spoken_points will also be refreshed after refinement completes.
                    if self._refiner is None or not self._refiner.spec.requires_llm:
                        self._schedule_spoken_points(text)
                self.topics_changed.emit()
        self.transcript_changed.emit()
        if (self._auto_answer and speaker is Speaker.INTERVIEWER
                and text and event["type"] == "final" and event.get("pause") is True):
            if self._analyzer is not None:
                # Layer 0 (0ms): ignore interviewer backchannels during applicant's answer.
                if recorded is not None and recorded.backchannel:
                    return
                if self.can_ask:
                    self.ask(force=False, cutoff_frame=event.get("end_frame"))
                elif self._generation is not None and not self._closing:
                    # Preempt in-flight analysis/generation when the interviewer keeps speaking.
                    self._reask_after_cancel = True
                    self._reask_pending_ids = self.dialogue.pending_interviewer_ids
                    self._emit_pipeline(scheduler='queued')
                    self._generation.cancel()
            elif self.can_ask:
                self.ask()

    @Slot(object)
    def _flushed(self, event):
        if not self._closing and self._replay_mode and event["request_id"] == REPLAY_EOF_ID:
            if self._generation is not None:
                self._replay_eof_pending = True
            else:
                self._complete_replay_e2e()
            return
        pending = self._pending
        if self._closing or pending is None or (event["request_id"], event["end_frame"]) != (pending.id, pending.frame):
            return
        self._pending = None
        self._start_generation_for_request(pending)

    def _start_generation_for_request(self, pending: _Request):
        cutoff = self.interview.snapshot(pending.frame * FRAME_NS, after_ns=self._previous_cut_ns)
        if self._analyzer is not None:
            effective_pending_ids = (
                self.dialogue.pending_interviewer_ids
                or self.dialogue.resolve_unconsumed_interviewer_ids(pending.pending_unit_ids)
            )
            if not effective_pending_ids and not pending.force:
                self._emit_pipeline(scheduler='idle')
                return
            if not effective_pending_ids and cutoff is None:
                self._status(tr('session.no_new_question'), "warning")
                return
            rev = self.scheduler.next_interviewer_revision()
            has_unrefined_pending = any(
                (unit := self.dialogue.unit_by_id(uid)) is not None and not unit.refined
                for uid in effective_pending_ids
            )
            inline_refiner = (
                self._refiner
                if (self._refiner is not None and self._refiner.spec.requires_llm and has_unrefined_pending)
                else None
            )
            if inline_refiner is not None and effective_pending_ids:
                # Cancel any in-flight background interviewer refiner so the same unit is never refined twice.
                self.scheduler.cancel_bg_refiner(Speaker.INTERVIEWER)
            generation = DialogueAnswerGeneration(
                self.interview,
                self.dialogue,
                cutoff,
                self._settings,
                self._search,
                self._analyzer,
                self._model,
                pending.started_ns,
                self,
                revision=rev,
                refiner=inline_refiner,
                force=pending.force,
                avoid_repetition=self._avoid_repetition,
                fallback_pending_ids=effective_pending_ids,
            )
            self._generation = generation
            generation.refinement_ready.connect(self._refinement_ready)
            generation.analysis_ready.connect(self._analysis_ready)
            generation.question_ready.connect(self._question_ready)
            generation.update.connect(self._proposal)
            generation.outcome.connect(self._outcome)
            generation.finished.connect(self._finished)
            if inline_refiner is not None and effective_pending_ids:
                self._refining_interviewer_ids = frozenset(effective_pending_ids)
                self._emit_pipeline(refiner_i='running', analyzer='idle', responder='idle', scheduler='running', rev=rev)
                self.transcript_changed.emit()
            else:
                self._refining_interviewer_ids = frozenset()
                self._emit_pipeline(
                    refiner_i='bypass' if (self._refiner is not None and not self._refiner.spec.requires_llm) else 'idle',
                    analyzer='running', responder='idle', scheduler='running', rev=rev,
                )
            self._status(tr('session.analyzing_utterance'))
            generation.start()
            return
        if cutoff is None:
            self._status(tr('session.no_new_question'), "warning")
            return
        self.question_changed.emit(cutoff.question)
        generation = AnswerGeneration(self.interview, cutoff, self._settings, self._search, self._model, pending.started_ns, self)
        self._generation = generation
        generation.update.connect(self._proposal_unrev)
        generation.outcome.connect(self._outcome_unrev)
        generation.finished.connect(self._finished)
        self._emit_pipeline(responder='streaming', scheduler='running')
        self._status(tr('session.generating_answer'))
        generation.start()

    @Slot(object)
    def _on_applicant_refined(self, result: RefinementResult):
        if self._closing or not self._capture_ready:
            return
        updated = self.dialogue.apply_refinement(result)
        if not updated:
            return
        self.transcript_changed.emit()
        self.topics_changed.emit()
        if self._avoid_repetition:
            combined = ' '.join(u.text for u in updated if u.speaker is Speaker.USER and not u.backchannel).strip()
            if combined:
                self._schedule_spoken_points(combined)

    @Slot(int, object)
    def _refinement_ready(self, rev: int, result: RefinementResult):
        if self._closing or not self._capture_ready or not self.scheduler.is_current_interviewer_revision(rev):
            return
        self._refining_interviewer_ids = frozenset()
        self._emit_pipeline(refiner_i='idle', analyzer='running')
        if self.dialogue.apply_refinement(result):
            self.transcript_changed.emit()
            self.topics_changed.emit()
        else:
            self.transcript_changed.emit()

    @Slot(int, object)
    def _analysis_ready(self, rev: int, analysis: TurnAnalysis):
        if self._closing or not self._capture_ready or not self.scheduler.is_current_interviewer_revision(rev):
            return
        if self._refining_interviewer_ids:
            self._refining_interviewer_ids = frozenset()
            self.transcript_changed.emit()
        if analysis.action != TurnAction.WAIT:
            self.dialogue.apply_analysis(analysis)
            self._emit_pipeline(refiner_i='idle', analyzer='idle')
        else:
            self._emit_pipeline(refiner_i='idle', analyzer='waiting')
        self.topics_changed.emit()

    @Slot(int, str)
    def _question_ready(self, rev: int, question: str):
        if self._closing or not self._capture_ready or not self.scheduler.is_current_interviewer_revision(rev):
            return
        self.question_changed.emit(question)
        self._emit_pipeline(responder='streaming')
        self._status(tr('session.generating_answer'))

    @Slot(object)
    def _proposal_unrev(self, proposal):
        if not self._closing and self._capture_ready:
            self._e2e_last_proposal = proposal
            self.proposal_changed.emit(proposal)

    @Slot(int, object)
    def _proposal(self, rev: int, proposal):
        if not self._closing and self._capture_ready and self.scheduler.is_current_interviewer_revision(rev):
            self._e2e_last_proposal = proposal
            self.proposal_changed.emit(proposal)

    @Slot(object, str)
    def _outcome_unrev(self, timing, error):
        self._handle_outcome(timing, error)

    @Slot(int, object, str)
    def _outcome(self, rev: int, timing, error):
        if not self.scheduler.is_current_interviewer_revision(rev):
            return
        self._handle_outcome(timing, error)

    def _handle_outcome(self, timing, error):
        if not self._closing and self._capture_ready:
            gen = self._generation
            waited = (isinstance(gen, DialogueAnswerGeneration)
                      and gen.analysis is not None
                      and gen.analysis.action == TurnAction.WAIT
                      and not gen.force
                      and not error
                      and timing is None)
            if self._replay_mode and self._e2e_snapshot_path is not None:
                self._record_e2e_turn(gen, timing, error, waited=waited)
            if waited:
                self._status(tr('session.listening_waiting'))
                return
            if not error and gen is not None and gen.cutoff is not None:
                self._previous_cut_ns = gen.cutoff.time_ns
            self.timing_changed.emit(timing)
            if error:
                self._status(error, "error")
            elif (isinstance(gen, DialogueAnswerGeneration)
                  and gen.analysis is not None
                  and gen.analysis.is_no_action):
                self._status(tr('session.no_action_listening'))
            elif gen is not None and gen.has_answer:
                self._status(tr('session.answer_shown_listening'))
            else:
                self._status(tr('session.listening'))

    @Slot()
    def _finished(self):
        generation, self._generation = self._generation, None
        if generation is not None:
            generation.deleteLater()
        if self._refining_interviewer_ids:
            self._refining_interviewer_ids = frozenset()
            self.transcript_changed.emit()
        self._e2e_last_proposal = None
        next_sched = 'queued' if self._reask_after_cancel else 'idle'
        self._emit_pipeline(
            refiner_i='idle',
            analyzer='waiting' if (
                isinstance(generation, DialogueAnswerGeneration)
                and generation.analysis is not None
                and generation.analysis.action == TurnAction.WAIT
            ) else 'idle',
            responder='idle',
            scheduler=next_sched,
        )
        self.capabilities_changed.emit()
        if self._replay_eof_pending and not self._closing:
            self._replay_eof_pending = False
            self._complete_replay_e2e()
            return
        if self._reask_after_cancel and not self._closing and self._capture_ready and self.can_ask:
            self._reask_after_cancel = False
            reask_ids, self._reask_pending_ids = self._reask_pending_ids, ()
            self.ask(force=False, pending_unit_ids=reask_ids)

    def _record_e2e_turn(self, gen, timing, error: str, *, waited: bool):
        analysis = gen.analysis if isinstance(gen, DialogueAnswerGeneration) else None
        prop = self._e2e_last_proposal
        quality = None
        if not waited and prop is not None:
            quality = evaluate_cue_card(
                prop.text,
                intents=prop.intents,
                format_id=prop.format_id or 'cue_card',
                error=error,
            )
        self._e2e_turns.append({
            'index': len(self._e2e_turns) + 1,
            'waited': waited,
            'analysis': (
                {
                    'action': analysis.action.value,
                    'topic_label': analysis.topic_label,
                    'resolved_question': analysis.resolved_question,
                    'intents': list(analysis.intents),
                    'utterance_ids': list(analysis.utterance_ids),
                    'shift_start_unit_id': analysis.shift_start_unit_id,
                }
                if analysis is not None else None
            ),
            'question': prop.cutoff.question if prop is not None else (gen.cutoff.question if gen and gen.cutoff else ''),
            'intents': list(prop.intents) if prop is not None else [],
            'format_id': prop.format_id if prop is not None else '',
            'answer': prop.text if prop is not None else '',
            'parsed': prop.payload if prop is not None else None,
            'citations': [s.document_id or s.path for s in prop.citations] if prop is not None else [],
            'timing': (
                {
                    'flush_ms': timing.flush_ms,
                    'first_sentence_ms': timing.first_sentence_ms,
                    'completion_ms': timing.completion_ms,
                }
                if timing is not None else None
            ),
            'quality': quality.model_dump(mode='json') if quality is not None else None,
            'warnings': list(quality.warnings) if quality is not None else [],
            'error': error,
        })
        self._write_e2e_snapshot(completed=False)

    def _write_e2e_snapshot(self, *, completed: bool):
        path = self._e2e_snapshot_path
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            answered = [t for t in self._e2e_turns if not t['waited']]
            app_q = [t['quality'] for t in answered if t['quality'] and t['quality'].get('applicable')]
            first_ms = [t['timing']['first_sentence_ms'] for t in answered
                        if t['timing'] and t['timing'].get('first_sentence_ms') is not None]
            comp_ms = [t['timing']['completion_ms'] for t in answered
                       if t['timing'] and t['timing'].get('completion_ms') is not None]
            doc = {
                'version': 1,
                'description': 'GUI「面接 → 音声リプレイ（E2E）」の最新実行スナップショット（常に上書き・Git 管理外）。2ch WAV 入力からの STT 確定発話・中段アナライザ判定・回答案・レイテンシ・警告を含む。',
                'generated_by': 'src/cheetsheet/session.py',
                'updated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                'completed': completed,
                'speed': self._replay_speed,
                'workspace': self._e2e_meta.get('workspace', ''),
                'audio_set': self._e2e_meta.get('audio_set', ''),
                'model': self._e2e_meta.get('model', ''),
                'refiner': self._e2e_meta.get('refiner', getattr(getattr(self._refiner, 'spec', None), 'id', 'passthrough')),
                'analyzer': self._e2e_meta.get('analyzer', ''),
                'stt_initial_prompt': self._e2e_meta.get('stt_initial_prompt', ''),
                'summary': {
                    'utterance_count': len(self.interview.history),
                    'speech_unit_count': len(self.dialogue.units),
                    'trigger_count': len(self._e2e_turns),
                    'wait_count': sum(1 for t in self._e2e_turns if t['waited']),
                    'answer_count': len(answered),
                    'error_count': sum(1 for t in answered if t['error']),
                    'structure_rate': round(mean(int(bool(q['structure_ok'])) for q in app_q), 4) if app_q else None,
                    'glanceable_rate': round(mean(int(bool(q['glanceable_ok'])) for q in app_q), 4) if app_q else None,
                    'warning_count': sum(len(t['warnings']) for t in answered),
                    'avg_first_sentence_ms': round(mean(first_ms)) if first_ms else None,
                    'avg_completion_ms': round(mean(comp_ms)) if comp_ms else None,
                },
                'transcript': [
                    {
                        'speaker': u.speaker.value,
                        'start_ms': u.start_ns // 1_000_000,
                        'end_ms': u.end_ns // 1_000_000,
                        'text': u.text,
                    }
                    for u in self.interview.history
                ],
                'speech_units': [
                    {
                        'unit_id': u.unit_id,
                        'speaker': u.speaker.value,
                        'start_ms': u.start_ns // 1_000_000,
                        'end_ms': u.end_ns // 1_000_000,
                        'text': u.text,
                        'source_chunk_ids': list(u.source_chunk_ids),
                        'source_spans': [
                            {'chunk_id': s.chunk_id, 'start_char': s.start_char, 'end_char': s.end_char}
                            for s in u.source_spans
                        ],
                        'backchannel': u.backchannel,
                        'refined': u.refined,
                    }
                    for u in self.dialogue.units
                ],
                'turns': self._e2e_turns,
            }
            tmp = path.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            tmp.replace(path)
        except OSError:
            pass

    def _complete_replay_e2e(self):
        self._replay_finished = True
        self._write_e2e_snapshot(completed=True)
        self.end()

    def _schedule_spoken_points(self, utterance_text: str):
        topic = self.dialogue.active_topic
        config = getattr(self._analyzer, 'config', None)
        if topic is None or not isinstance(config, LLMConfig) or self._closing:
            return
        worker = SpokenPointsExtraction(
            config, topic.topic_id, topic.label, topic.spoken_points, utterance_text, self,
        )
        worker.extracted.connect(self._on_spoken_points_extracted)
        worker.finished.connect(lambda w=worker: self._cleanup_spoken_worker(w))
        self._spoken_workers.append(worker)
        worker.start()

    @Slot(str, tuple)
    def _on_spoken_points_extracted(self, topic_id: str, points: tuple):
        if self._closing:
            return
        self.dialogue.record_spoken_points(points, topic_id=topic_id)
        self.topics_changed.emit()

    def _cleanup_spoken_worker(self, worker: SpokenPointsExtraction):
        if worker in self._spoken_workers:
            self._spoken_workers.remove(worker)
        worker.deleteLater()

    def _cancel_spoken_workers(self, *, wait: bool = False):
        for worker in list(self._spoken_workers):
            worker.cancel()
            if wait:
                worker.wait()
        if wait:
            self._spoken_workers.clear()

    @Slot()
    def end(self):
        if self._closing or not self.capture.running:
            return
        self._capture_ready = False
        self._pending = None
        self._refining_interviewer_ids = frozenset()
        self._emit_pipeline(stt='idle', refiner_u='idle', refiner_i='idle', analyzer='idle', responder='idle', scheduler='idle')
        self.capture.stop()
        self.stt.stop()
        if self._generation is not None:
            self._generation.cancel()
        self.scheduler.reset(wait=False)
        self._cancel_spoken_workers(wait=False)
        self.interims.clear()
        self.interim_starts.clear()
        if self._replay_mode and self._e2e_snapshot_path is not None:
            self._write_e2e_snapshot(completed=self._replay_finished)
        self.transcript_changed.emit()
        if self._replay_finished:
            snap_note = f" ({self._e2e_snapshot_path.name})" if self._e2e_snapshot_path else ""
            self._status(tr('session.replay_done', snap_note=snap_note))
        elif self._replay_mode:
            self._status(tr('session.replay_stopped'))
        else:
            self._status(tr('session.interview_ended'))
        self.boot()  # the new worker uses a fresh capture time base, but opens no devices

    def close(self):
        if self._closing:
            return
        self._closing = True
        self._pending = None
        self.capture.stop()
        self.stt.stop()
        if self._generation is not None:
            self._generation.cancel()
            self._generation.wait()
        self.scheduler.reset(wait=True)
        self._cancel_spoken_workers(wait=True)
