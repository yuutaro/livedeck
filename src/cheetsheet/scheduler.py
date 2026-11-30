"""Revision-aware TurnPipelineScheduler coordinating Refiner, Analyzer, and Responder."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from PySide6.QtCore import QObject, QThread, Signal

from .core import Speaker
from .dialogue import DialogueState, RefinementResult
from .refiners import TranscriptRefiner, invoke_refiner, refine_sync_if_local


class ApplicantRefinementWorker(QThread):
    """Non-blocking background worker refining finalized applicant SpeechUnits via LLM."""

    refined = Signal(int, object)  # (revision, RefinementResult)

    def __init__(
        self,
        revision: int,
        refiner: TranscriptRefiner,
        state: DialogueState,
        *,
        glossary: Sequence[str] = (),
        target_unit_ids: tuple[str, ...] = (),
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.revision = revision
        self.refiner = refiner
        self.state = state.clone()
        self.glossary = tuple(glossary)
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
                    Speaker.USER,
                    glossary=self.glossary,
                    target_unit_ids=self.target_unit_ids,
                )
        except Exception:
            return
        if not self.isInterruptionRequested():
            self.refined.emit(self.revision, result)

    def run(self) -> None:
        try:
            asyncio.run(self._run())
        except asyncio.CancelledError:
            pass
        finally:
            self._task = self._loop = None


class TurnPipelineScheduler(QObject):
    """Coordinates 3 LLM stages with revision guards and zero-ms bypass for non-LLM refiners.

    - Applicant lane: runs LLM refiner asynchronously on a background QThread so it never
      blocks interviewer turn analysis or answer generation.
    - Interviewer lane: tracks `interviewer_revision` so stale in-flight pipeline results
      (Refiner -> Analyzer -> Responder) are cleanly discarded on preemption/cancellation.
    - Non-LLM refiners (`requires_llm is False`): executed synchronously in 0ms with zero thread overhead.
    """

    applicant_refined = Signal(object)  # RefinementResult (only emitted for current revision)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._interviewer_rev = 0
        self._applicant_rev = 0
        self._applicant_workers: list[ApplicantRefinementWorker] = []

    @property
    def interviewer_revision(self) -> int:
        return self._interviewer_rev

    @property
    def applicant_revision(self) -> int:
        return self._applicant_rev

    def next_interviewer_revision(self) -> int:
        self._interviewer_rev += 1
        return self._interviewer_rev

    def is_current_interviewer_revision(self, rev: int) -> bool:
        return rev == self._interviewer_rev

    def reset(self, *, wait: bool = False) -> None:
        self._interviewer_rev += 1
        self._applicant_rev += 1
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
    ) -> bool:
        """Apply 0ms local refinement synchronously or schedule async LLM refinement for applicant speech.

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

        # For LLM refiners:
        # - Applicant speech is refined asynchronously in the background (UI updates smoothly when done).
        # - Interviewer speech is refined inline inside the revision-guarded Interviewer Pipeline
        #   right before Analyzer -> Responder so there is no redundant double-LLM call.
        if speaker == Speaker.USER:
            self._schedule_applicant_refinement(state, refiner, glossary=glossary, target_unit_ids=(unit_id,))
        return False

    def _schedule_applicant_refinement(
        self,
        state: DialogueState,
        refiner: TranscriptRefiner,
        *,
        glossary: Sequence[str] = (),
        target_unit_ids: tuple[str, ...] = (),
    ) -> None:
        self._applicant_rev += 1
        rev = self._applicant_rev
        # Preempt any stale in-flight applicant refiner worker.
        for worker in list(self._applicant_workers):
            worker.cancel()
        worker = ApplicantRefinementWorker(
            rev,
            refiner,
            state,
            glossary=glossary,
            target_unit_ids=target_unit_ids,
            parent=self,
        )
        worker.refined.connect(self._on_applicant_refined)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        self._applicant_workers.append(worker)
        worker.start()

    def _on_applicant_refined(self, rev: int, result: RefinementResult) -> None:
        if rev != self._applicant_rev:
            return
        if result is not None and result.changed:
            self.applicant_refined.emit(result)

    def _cleanup_worker(self, worker: ApplicantRefinementWorker) -> None:
        if worker in self._applicant_workers:
            self._applicant_workers.remove(worker)
        worker.deleteLater()

    def cancel_all(self, *, wait: bool = False) -> None:
        for worker in list(self._applicant_workers):
            worker.cancel()
            if wait:
                worker.wait()
        if wait:
            self._applicant_workers.clear()
