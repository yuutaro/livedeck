"""Unit tests for TurnPipelineScheduler revision guards, 0ms bypass, and async applicant refinement."""

from __future__ import annotations

import asyncio

from PySide6.QtWidgets import QApplication

from cheetsheet.core import Speaker, Utterance
from cheetsheet.dialogue import DialogueState, RefinementResult, SpeechUnit
from cheetsheet.refiners import RefinerSpec, build_refiner
from cheetsheet.scheduler import TurnPipelineScheduler


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_scheduler_zero_ms_bypass_mutates_synchronously(qt_app):
    scheduler = TurnPipelineScheduler()
    state = DialogueState()
    refiner = build_refiner('merge_bubbles_v1')

    state.record('t1', Utterance(Speaker.INTERVIEWER, 0, 1_000_000_000, '志望動機について'))
    u1 = state.units[-1].unit_id
    assert scheduler.handle_final_unit(state, Speaker.INTERVIEWER, u1, backchannel=False, refiner=refiner) is False

    state.record('t2', Utterance(Speaker.INTERVIEWER, 1_200_000_000, 2_500_000_000, '教えていただけますか？'))
    u2 = state.units[-1].unit_id
    changed = scheduler.handle_final_unit(state, Speaker.INTERVIEWER, u2, backchannel=False, refiner=refiner)
    assert changed is True
    assert len(state.units) == 1
    assert state.units[0].text == '志望動機について教えていただけますか？'
    scheduler.deleteLater()
    qt_app.processEvents()


def test_scheduler_interviewer_revision_guard(qt_app):
    scheduler = TurnPipelineScheduler()
    rev1 = scheduler.next_interviewer_revision()
    assert scheduler.is_current_interviewer_revision(rev1) is True

    rev2 = scheduler.next_interviewer_revision()
    assert scheduler.is_current_interviewer_revision(rev1) is False
    assert scheduler.is_current_interviewer_revision(rev2) is True

    scheduler.reset()
    assert scheduler.is_current_interviewer_revision(rev2) is False
    scheduler.deleteLater()
    qt_app.processEvents()


def test_scheduler_async_applicant_refinement_discards_stale_revision(qt_app):
    scheduler = TurnPipelineScheduler()
    state = DialogueState()
    state.record('t1', Utterance(Speaker.USER, 0, 2_000_000_000, 'にい浜飲料を志望します。'))

    class SlowMockLLMRefiner:
        spec = RefinerSpec(id='mock_llm', label='Mock', description='Mock', requires_llm=True, timeout_s=4.0)

        async def refine(self, st, speaker, *, glossary=(), target_unit_ids=()):
            await asyncio.sleep(0.05)
            u = st.units[-1]
            return RefinementResult(
                replace_unit_ids=(u.unit_id,),
                new_units=(SpeechUnit(u.unit_id, speaker, u.start_ns, u.end_ns, '新居浜飲料を志望します。', u.source_chunk_ids, False, True),),
                refiner_id=self.spec.id,
                changed=True,
            )

    received: list[RefinementResult] = []
    scheduler.applicant_refined.connect(lambda res: received.append(res))

    changed_sync = scheduler.handle_final_unit(
        state, Speaker.USER, 't1', backchannel=False, refiner=SlowMockLLMRefiner(),
    )
    assert changed_sync is False

    # Wait briefly for background worker to finish and deliver signal
    import time
    deadline = time.monotonic() + 2.0
    while not received and time.monotonic() < deadline:
        qt_app.processEvents()
        time.sleep(0.01)

    assert len(received) == 1
    assert received[0].new_units[0].text == '新居浜飲料を志望します。'
    scheduler.cancel_all(wait=True)
    scheduler.deleteLater()
    qt_app.processEvents()
