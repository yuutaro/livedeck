"""Unit tests for TurnPipelineScheduler revision guards, 0ms bypass, and async applicant refinement."""

from __future__ import annotations

import asyncio

from PySide6.QtWidgets import QApplication

from livedeck.core import Speaker, Utterance
from livedeck.dialogue import DialogueState, RefinementResult, SpeechUnit
from livedeck.refiners import RefinerSpec, build_refiner
from livedeck.scheduler import TurnPipelineScheduler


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


def test_scheduler_preemption_carries_forward_earlier_unrefined_units(qt_app):
    """Reproduces 12:15 bug (#88): a fast follow-up chunk must not strand an earlier unrefined long chunk."""
    import time

    scheduler = TurnPipelineScheduler()
    state = DialogueState()
    seen_targets: list[tuple[str, ...]] = []

    class TrackingMockLLMRefiner:
        spec = RefinerSpec(id='mock_llm', label='Mock', description='Mock', requires_llm=True, timeout_s=4.0)

        async def refine(self, st, speaker, *, glossary=(), products=(), target_unit_ids=()):
            seen_targets.append(tuple(target_unit_ids))
            await asyncio.sleep(0.06)
            by_id = {u.unit_id: u for u in st.units}
            new_units = tuple(
                SpeechUnit('', speaker, by_id[uid].start_ns, by_id[uid].end_ns, by_id[uid].text, by_id[uid].source_chunk_ids, False, True)
                for uid in target_unit_ids
                if uid in by_id
            )
            return RefinementResult(
                replace_unit_ids=tuple(target_unit_ids),
                new_units=new_units,
                refiner_id=self.spec.id,
                changed=bool(new_units),
            )

    received: list[RefinementResult] = []
    scheduler.applicant_refined.connect(lambda res: received.append(res))
    refiner = TrackingMockLLMRefiner()

    # 1. Long utterance arrives and starts background refinement (still unrefined while in flight).
    state.record('t1', Utterance(Speaker.USER, 0, 45_000_000_000, 'Long first utterance explaining field sales experience.'))
    u1 = state.units[-1].unit_id
    scheduler.handle_final_unit(state, Speaker.USER, u1, backchannel=False, refiner=refiner)

    # 2. Short follow-up utterance from same speaker arrives before u1 finishes, preempting worker 1.
    state.record('t2', Utterance(Speaker.USER, 45_000_000_000, 47_500_000_000, 'It suits my personality much better.'))
    u2 = state.units[-1].unit_id
    scheduler.handle_final_unit(state, Speaker.USER, u2, backchannel=False, refiner=refiner)

    assert scheduler.active_applicant_unit_ids == (u1, u2)

    deadline = time.monotonic() + 2.0
    while not received and time.monotonic() < deadline:
        qt_app.processEvents()
        time.sleep(0.01)

    assert len(received) == 1
    assert received[0].replace_unit_ids == (u1, u2)
    state.apply_refinement(received[0])
    assert all(u.refined for u in state.units)

    # 3. Once previous units are refined, a subsequent chunk only targets itself.
    state.record('t3', Utterance(Speaker.USER, 50_000_000_000, 52_000_000_000, 'Thank you.'))
    u3 = state.units[-1].unit_id
    assert scheduler._collect_unrefined_targets(state, Speaker.USER, u3) == (u3,)

    scheduler.cancel_all(wait=True)
    scheduler.deleteLater()
    qt_app.processEvents()
