"""Answer generation shared by the desktop worker and offline eval runner."""

import asyncio
from contextlib import aclosing
from dataclasses import replace
import logging
import re
from time import monotonic_ns
from typing import NamedTuple

_LOG = logging.getLogger(__name__)

from .analyzers import DEFAULT_ANALYZER, DialogueAnalyzer, build_analyzer, invoke_analyzer
from .core import AnswerPlan, Cutoff, Interview, Speaker
from .dialogue import AnalyzedPart, DialogueState, RefinementResult, TurnAction, TurnAnalysis
from .intent import IntentPlanner
from .llm import LLMError, OpenAIAnswerModel
from .refiners import TranscriptRefiner, invoke_refiner
from .responders import DEFAULT_RESPONDER, get_responder
from .taxonomy import DEFAULT_TAG_REGISTRY, TagRegistry

_SENTENCE = re.compile(r"[。！？!?]|(?<!\d)\.(?!\d)(?=\s|$)|[^\s]\n")


class Timing(NamedTuple):
    flush_ms: int
    first_sentence_ms: int | None
    completion_ms: int


def dialogue_analyzer(
    config,
    *,
    analyzer_name: str = DEFAULT_ANALYZER,
    tags: TagRegistry = DEFAULT_TAG_REGISTRY,
) -> DialogueAnalyzer:
    return build_analyzer(analyzer_name, config, tags=tags.active_registry())


def routed_model(
    config,
    *,
    analyzer_name: str = DEFAULT_ANALYZER,
    responder_name: str = DEFAULT_RESPONDER,
    tags: TagRegistry = DEFAULT_TAG_REGISTRY,
):
    analyzer = build_analyzer(analyzer_name, config, tags=tags.active_registry())
    responder = get_responder(responder_name)
    return IntentPlanner(analyzer, lambda prompt: OpenAIAnswerModel(config, prompt=prompt), responder=responder, tags=tags)


def _enrich_proposal(proposal, responder):
    fmt = proposal.format_id
    if fmt and fmt != 'plain':
        if responder is not None and fmt == responder.spec.format_id:
            return replace(proposal, payload=responder.parse(proposal.text))
        try:
            matched = get_responder(fmt)
            return replace(proposal, payload=matched.parse(proposal.text))
        except ValueError:
            return proposal
    if responder is None:
        return proposal
    return replace(proposal, format_id=responder.spec.format_id, payload=responder.parse(proposal.text))


async def generate_answer(interview, cutoff, settings, search, model, started_ns, flush_ns, update):
    first_sentence = None
    seen = False
    responder = getattr(model, 'responder', None)

    def elapsed(now):
        return (now - started_ns) // 1_000_000

    try:
        async with asyncio.timeout(30), aclosing(interview.propose(cutoff, settings, search, model)) as proposals:
            async for proposal in proposals:
                seen = True
                if first_sentence is None and _SENTENCE.search(proposal.text):
                    first_sentence = elapsed(monotonic_ns())
                update(_enrich_proposal(proposal, responder))
        if not seen:
            raise LLMError('No answer was returned.')
        return Timing(elapsed(flush_ns), first_sentence, elapsed(monotonic_ns())), ''
    except TimeoutError:
        return None, 'Answer generation timed out.'
    except LLMError as exc:
        return None, str(exc)
    except Exception:
        return None, 'Failed to generate answer. Check LLM settings and connection.'


class _StaticPlanner:
    def __init__(self, plan: AnswerPlan, responder):
        self._plan = plan
        self.responder = responder

    async def prepare(self, cutoff, settings, search):
        del cutoff, settings, search
        return self._plan


async def analyze_and_generate(
    interview: Interview,
    state: DialogueState,
    cutoff_fallback: Cutoff | None,
    settings,
    search,
    analyzer: DialogueAnalyzer,
    planner: IntentPlanner,
    started_ns: int,
    flush_ns: int,
    update,
    *,
    force: bool = False,
    avoid_repetition: bool = True,
    refiner: TranscriptRefiner | None = None,
    on_refinement=None,
    on_analysis=None,
    on_question=None,
) -> tuple[TurnAnalysis | None, Timing | None, str]:
    """3-stage pipeline: (1.5) optional TranscriptRefiner -> (2) DialogueAnalyzer -> (3) Responder stream.

    When `analyzer` returns WAIT and `force` is False, skips answer generation without error.
    When `force` is True (manual user trigger), forces answer generation using `cutoff_fallback`.
    Refiner errors safely fall back to unrefined provisional SpeechUnits so answer generation never stalls.
    """
    working = state.clone()
    catalog = search.catalog() if hasattr(search, 'catalog') else ()
    glossary = search.glossary_hints() if hasattr(search, 'glossary_hints') else ()
    products = search.product_readings() if hasattr(search, 'product_readings') else ()
    if refiner is not None and working.pending_interviewer_ids:
        try:
            ref_timeout = getattr(getattr(refiner, 'spec', None), 'timeout_s', 12.0)
            async with asyncio.timeout(ref_timeout):
                ref_result: RefinementResult = await invoke_refiner(
                    refiner,
                    working,
                    Speaker.INTERVIEWER,
                    glossary=glossary,
                    products=products,
                    target_unit_ids=working.pending_interviewer_ids,
                )
            if ref_result.changed:
                applied_units = working.apply_refinement(ref_result)
                if applied_units and on_refinement is not None:
                    # Forward the allocated unit IDs so worker & main thread stay 100% aligned.
                    on_refinement(replace(ref_result, new_units=applied_units))
            elif ref_result.warning:
                _LOG.warning(
                    'Inline refiner skipped (%s) for pending units %s',
                    ref_result.warning,
                    working.pending_interviewer_ids,
                )
        except TimeoutError:
            _LOG.warning(
                'Inline refiner timed out after %.1fs for pending units %s',
                getattr(getattr(refiner, 'spec', None), 'timeout_s', 12.0),
                working.pending_interviewer_ids,
            )
        except (LLMError, Exception) as exc:
            # Safe degradation: keep provisional SpeechUnits and continue to Analyzer.
            _LOG.warning(
                'Inline refiner failed (%s) for pending units %s',
                exc,
                working.pending_interviewer_ids,
            )
    try:
        timeout_s = getattr(getattr(analyzer, 'spec', None), 'timeout_s', 12.0)
        async with asyncio.timeout(timeout_s):
            analysis = await invoke_analyzer(analyzer, working, settings, catalog=catalog, glossary=glossary,
                                             products=products)
    except TimeoutError:
        return None, None, 'Dialogue state analysis timed out.'
    except LLMError as exc:
        return None, None, str(exc)
    except Exception:
        return None, None, 'Failed to analyze dialogue state. Check LLM settings and connection.'

    if on_analysis is not None:
        on_analysis(analysis)

    if analysis.action == TurnAction.WAIT:
        if not force:
            return analysis, None, ''
        if cutoff_fallback is None:
            return analysis, None, 'No new question detected. Check audio input.'
        if on_question is not None:
            on_question(cutoff_fallback.question)
        forced = TurnAnalysis(
            action=TurnAction.SHIFT,
            topic_label='',
            resolved_question=cutoff_fallback.question,
            parts=(AnalyzedPart('experience'),),
        )
        plan = planner.plan_from_analysis(cutoff_fallback, forced, settings, search)
        static_model = _StaticPlanner(plan, getattr(planner, 'responder', None))
        timing, error = await generate_answer(
            interview, cutoff_fallback, settings, search, static_model, started_ns, flush_ns, update,
        )
        return analysis, timing, error

    working.apply_analysis(analysis)
    if analysis.is_no_action:
        if cutoff_fallback is None:
            return analysis, Timing(0, None, 0), ''
        if on_question is not None:
            on_question(cutoff_fallback.question)
        plan = planner.plan_from_analysis(cutoff_fallback, analysis, settings, search)
        static_model = _StaticPlanner(plan, getattr(planner, 'responder', None))
        timing, error = await generate_answer(
            interview, cutoff_fallback, settings, search, static_model, started_ns, flush_ns, update,
        )
        return analysis, timing, error

    tags = getattr(planner, 'tags', DEFAULT_TAG_REGISTRY)
    use_full_history = any(
        tags.has(intent_id) and tags.get(intent_id).include_full_history
        for intent_id in analysis.intents
    )
    if use_full_history and working.closed_topic_summaries():
        # Compress prior closed topics into compact summaries and keep full dialogue only for the active topic.
        cutoff = working.cutoff_for_active_topic(include_full_history=False) or cutoff_fallback
        spoken_points = tuple(dict.fromkeys((
            *working.closed_topic_summaries(),
            *(working.active_spoken_points() if avoid_repetition else ()),
        )))
    else:
        cutoff = working.cutoff_for_active_topic(include_full_history=use_full_history) or cutoff_fallback
        spoken_points = working.active_spoken_points() if avoid_repetition else ()
    if cutoff is None:
        return analysis, None, 'No new question detected. Check audio input.'
    if on_question is not None:
        on_question(cutoff.question)

    plan = planner.plan_from_analysis(cutoff, analysis, settings, search, spoken_points=spoken_points)
    static_model = _StaticPlanner(plan, getattr(planner, 'responder', None))
    timing, error = await generate_answer(
        interview, cutoff, settings, search, static_model, started_ns, flush_ns, update,
    )
    return analysis, timing, error
