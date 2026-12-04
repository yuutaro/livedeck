"""Revision-aware TurnPipelineScheduler coordinating Refiner, Analyzer, and Responder."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from PySide6.QtCore import QObject, QThread, Signal

from .core import Speaker
from .dialogue import DialogueState, RefinementResult
from .refiners import TranscriptRefiner, invoke_refiner, refine_sync_if_local


class BackgroundRefinementWorker(QThread):
    """Non-blocking background worker refining finalized SpeechUnits via LLM for a given speaker."""

    refined = Signal(object, int, object)  # (Speaker, revision, RefinementResult)

    def __init__(
        self,
        speaker: Speaker,
        revision: int,
        refiner: TranscriptRefiner,
        state: DialogueState,
        *,
        glossary: Sequence[str] = (),
        products: Sequence[tuple[str, str]] = (),
        target_unit_ids: tuple[str, ...] = (),
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.speaker = speaker
        self.revision = revision
        self.refiner = refiner
        self.state = state.clone()
        self.glossary = tuple(glossary)
        self.products = tuple(products)
        self.target_unit_ids = tuple(target_unit_ids)
        self._loop = None
        self._task = None

    def cancel(self) -> None:
        self.requestInterruption()
        loop, task = self._loop, self._task
        if loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass

    async def _run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.current_task()
        if self.isInterruptionRequested():
            return
        timeout_s = getattr(getattr(self.refiner, 'spec', None), 'timeout_s', 8.0)
        try:
            async with asyncio.timeout(timeout_s):
                result = await invoke_refiner(
                    self.refiner,
                    self.state,
                    self.speaker,
                    glossary=self.glossary,
                    products=self.products,
                    target_unit_ids=self.target_unit_ids,
                )
        except Exception:
            return
        if not self.isInterruptionRequested():
            self.refined.emit(self.speaker, self.revision, result)

    def run(self) -> None:
        try:
            asyncio.run(self._run())
        except asyncio.CancelledError:
            pass
        finally:
            self._task = self._loop = None


# Backwards-compatible alias
ApplicantRefinementWorker = BackgroundRefinementWorker


class TurnPipelineScheduler(QObject):
    """Coordinates 3 LLM stages with revision guards and zero-ms bypass for non-LLM refiners.

    - Proactive background LLM refinement: runs on independent speaker lanes (USER & INTERVIEWER)
      as soon as each finalized STT chunk arrives so GUI bubbles update continuously and
      interviewer pauses can proceed straight to Analyzer -> Responder.
    - Interviewer pipeline lane: tracks `interviewer_revision` so stale in-flight pipeline results
      (Refiner -> Analyzer -> Responder) are cleanly discarded on preemption/cancellation.
    - Non-LLM refiners (`requires_llm is False`): executed synchronously in 0ms with zero thread overhead.
    """

    applicant_refined = Signal(object)  # RefinementResult (USER lane; backwards-compatible)
    interviewer_refined = Signal(object)  # RefinementResult (INTERVIEWER lane)
    applicant_state_changed = Signal(bool, tuple)  # (running, target_unit_ids)
    interviewer_refiner_state_changed = Signal(bool, tuple)  # (running, target_unit_ids)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._interviewer_rev = 0
        self._bg_rev: dict[Speaker, int] = {Speaker.USER: 0, Speaker.INTERVIEWER: 0}
        self._bg_workers: dict[Speaker, list[BackgroundRefinementWorker]] = {
            Speaker.USER: [],
            Speaker.INTERVIEWER: [],
        }
        self._active_unit_ids: dict[Speaker, tuple[str, ...]] = {
            Speaker.USER: (),
            Speaker.INTERVIEWER: (),
        }

    @property
    def active_applicant_unit_ids(self) -> tuple[str, ...]:
        return self._active_unit_ids[Speaker.USER]

    @property
    def active_interviewer_unit_ids(self) -> tuple[str, ...]:
        return self._active_unit_ids[Speaker.INTERVIEWER]

    @property
    def active_refining_unit_ids(self) -> frozenset[str]:
        return frozenset(self._active_unit_ids[Speaker.USER]) | frozenset(self._active_unit_ids[Speaker.INTERVIEWER])

    @property
    def applicant_running(self) -> bool:
        return bool(self._active_unit_ids[Speaker.USER])

    @property
    def interviewer_revision(self) -> int:
        return self._interviewer_rev

    @property
    def applicant_revision(self) -> int:
        return self._bg_rev[Speaker.USER]

    def next_interviewer_revision(self) -> int:
        self._interviewer_rev += 1
        return self._interviewer_rev

    def is_current_interviewer_revision(self, rev: int) -> bool:
        return rev == self._interviewer_rev

    def reset(self, *, wait: bool = False) -> None:
        self._interviewer_rev += 1
        self._bg_rev[Speaker.USER] += 1
        self._bg_rev[Speaker.INTERVIEWER] += 1
        self.cancel_all(wait=wait)

    def handle_final_unit(
        self,
        state: DialogueState,
        speaker: Speaker,
        unit_id: str,
        *,
        backchannel: bool,
        refiner: TranscriptRefiner | None,
        glossary: Sequence[str] = (),
        products: Sequence[tuple[str, str]] = (),
    ) -> bool:
        """Apply 0ms local refinement synchronously or proactively schedule async LLM refinement.

        Returns True if `state` was mutated synchronously.
        """
        if refiner is None or backchannel:
            return False
        if not refiner.spec.requires_llm:
            result = refine_sync_if_local(
                refiner,
                state,
                speaker,
                glossary=glossary,
                target_unit_ids=(unit_id,),
            )
            if result is not None and result.changed:
                state.apply_refinement(result)
                return True
            return False

        # Proactively refine every finalized substantive chunk in the background (both USER & INTERVIEWER).
        # Include any contiguous trailing unrefined same-speaker units so preempting an in-flight worker
        # never strands an earlier long utterance in `refined=False`.
        target_ids = self._collect_unrefined_targets(state, speaker, unit_id)
        self._schedule_bg_refinement(
            speaker,
            state,
            refiner,
            glossary=glossary,
            products=products,
            target_unit_ids=target_ids,
        )
        return False

    @staticmethod
    def _collect_unrefined_targets(
        state: DialogueState,
        speaker: Speaker,
        unit_id: str,
        *,
        max_units: int = 4,
    ) -> tuple[str, ...]:
        collected: list[str] = []
        for u in reversed(state.units):
            if u.speaker == speaker:
                if u.backchannel:
                    continue
                if u.refined:
                    if collected:
                        break
                    continue
                collected.append(u.unit_id)
                if len(collected) >= max_units:
                    break
            elif not u.backchannel:
                break
        if not collected:
            return (unit_id,)
        collected.reverse()
        if unit_id not in collected and any(u.unit_id == unit_id for u in state.units):
            collected.append(unit_id)
        return tuple(collected[-max_units:])

    def _emit_lane_state(self, speaker: Speaker, running: bool, unit_ids: tuple[str, ...]) -> None:
        if speaker == Speaker.USER:
            self.applicant_state_changed.emit(running, unit_ids)
        else:
            self.interviewer_refiner_state_changed.emit(running, unit_ids)

    def _schedule_bg_refinement(
        self,
        speaker: Speaker,
        state: DialogueState,
        refiner: TranscriptRefiner,
        *,
        glossary: Sequence[str] = (),
        products: Sequence[tuple[str, str]] = (),
        target_unit_ids: tuple[str, ...] = (),
    ) -> None:
        self._bg_rev[speaker] += 1
        rev = self._bg_rev[speaker]
        for worker in list(self._bg_workers[speaker]):
            worker.cancel()
        worker = BackgroundRefinementWorker(
            speaker,
            rev,
            refiner,
            state,
            glossary=glossary,
            products=products,
            target_unit_ids=target_unit_ids,
            parent=self,
        )
        self._active_unit_ids[speaker] = tuple(target_unit_ids)
        self._emit_lane_state(speaker, True, self._active_unit_ids[speaker])
        worker.refined.connect(self._on_bg_refined)
        worker.finished.connect(lambda w=worker, spk=speaker: self._cleanup_worker(spk, w))
        self._bg_workers[speaker].append(worker)
        worker.start()

    def _on_bg_refined(self, speaker: Speaker, rev: int, result: RefinementResult) -> None:
        if rev != self._bg_rev[speaker]:
            return
        if result is not None and result.changed:
            if speaker == Speaker.USER:
                self.applicant_refined.emit(result)
            else:
                self.interviewer_refined.emit(result)

    def _cleanup_worker(self, speaker: Speaker, worker: BackgroundRefinementWorker) -> None:
        if worker in self._bg_workers[speaker]:
            self._bg_workers[speaker].remove(worker)
        if not self._bg_workers[speaker] and self._active_unit_ids[speaker]:
            self._active_unit_ids[speaker] = ()
            self._emit_lane_state(speaker, False, ())
        worker.deleteLater()

    def cancel_bg_refiner(self, speaker: Speaker, *, wait: bool = False) -> None:
        """Cancel any in-flight background refiner workers for the given speaker lane."""
        self._bg_rev[speaker] += 1
        for worker in list(self._bg_workers[speaker]):
            worker.cancel()
            if wait:
                worker.wait()
        if wait:
            self._bg_workers[speaker].clear()
        if self._active_unit_ids[speaker]:
            self._active_unit_ids[speaker] = ()
            self._emit_lane_state(speaker, False, ())

    def cancel_all(self, *, wait: bool = False) -> None:
        for speaker in (Speaker.USER, Speaker.INTERVIEWER):
            self.cancel_bg_refiner(speaker, wait=wait)
