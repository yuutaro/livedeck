"""Answer generation shared by the desktop worker and offline eval runner."""

import asyncio
from collections.abc import Sequence
from contextlib import aclosing
from dataclasses import replace
import re
from time import monotonic_ns
from typing import NamedTuple

from .analyzers import DEFAULT_ANALYZER, DialogueAnalyzer, build_analyzer
from .core import AnswerPlan, Cutoff, Interview
from .dialogue import AnalyzedPart, DialogueState, TurnAction, TurnAnalysis
from .intent import IntentPlanner
from .llm import LLMError, OpenAIAnswerModel
from .responders import DEFAULT_RESPONDER, get_responder

_SENTENCE = re.compile(r"[。！？!?]|[^\s]\n")


class Timing(NamedTuple):
    flush_ms: int
    first_sentence_ms: int | None
    completion_ms: int


def dialogue_analyzer(config, *, analyzer_name: str = DEFAULT_ANALYZER) -> DialogueAnalyzer:
    return build_analyzer(analyzer_name, config)


def routed_model(config, *, analyzer_name: str = DEFAULT_ANALYZER,
                 responder_name: str = DEFAULT_RESPONDER):
    analyzer = build_analyzer(analyzer_name, config)
    responder = get_responder(responder_name)
    return IntentPlanner(analyzer, lambda prompt: OpenAIAnswerModel(config, prompt=prompt), responder=responder)


def _enrich_proposal(proposal, responder):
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
            raise LLMError('回答案が返りませんでした。')
        return Timing(elapsed(flush_ns), first_sentence, elapsed(monotonic_ns())), ''
    except TimeoutError:
        return None, '回答案の生成がタイムアウトしました。'
    except LLMError as exc:
        return None, str(exc)
    except Exception:
        return None, '回答案を生成できませんでした。設定と接続先を確認してください。'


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
    on_analysis=None,
    on_question=None,
) -> tuple[TurnAnalysis | None, Timing | None, str]:
    """2-hop pipeline: (1) mid-stage DialogueAnalyzer -> (2) topic-scoped search + responder stream.

    When `analyzer` returns WAIT and `force` is False, skips answer generation without error.
    When `force` is True (manual user trigger), forces answer generation using `cutoff_fallback`.
    """
    working = state.clone()
    catalog = search.catalog() if hasattr(search, 'catalog') else ()
    try:
        timeout_s = getattr(getattr(analyzer, 'spec', None), 'timeout_s', 12.0)
        async with asyncio.timeout(timeout_s):
            analysis = await analyzer.analyze(working, settings, catalog=catalog)
    except TimeoutError:
        return None, None, '対話状態の解析がタイムアウトしました。'
    except LLMError as exc:
        return None, None, str(exc)
    except Exception:
        return None, None, '対話状態を解析できませんでした。設定と接続先を確認してください。'

    if on_analysis is not None:
        on_analysis(analysis)

    if analysis.action == TurnAction.WAIT:
        if not force:
            return analysis, None, ''
        if cutoff_fallback is None:
            return analysis, None, '新しい質問が聞き取れませんでした。音声入力を確認してください。'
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
    cutoff = working.cutoff_for_active_topic() or cutoff_fallback
    if cutoff is None:
        return analysis, None, '新しい質問が聞き取れませんでした。音声入力を確認してください。'
    if on_question is not None:
        on_question(cutoff.question)

    plan = planner.plan_from_analysis(cutoff, analysis, settings, search)
    static_model = _StaticPlanner(plan, getattr(planner, 'responder', None))
    timing, error = await generate_answer(
        interview, cutoff, settings, search, static_model, started_ns, flush_ns, update,
    )
    return analysis, timing, error


async def generate_parallel_answers(
    cutoff,
    settings,
    search,
    llm_config,
    responder_names: Sequence[str],
    started_ns: int,
    flush_ns: int,
    on_update,
    on_outcome,
    *,
    analyzer_name: str = DEFAULT_ANALYZER,
    planner: IntentPlanner | None = None,
):
    """Run routing + retrieval once, then stream multiple responders concurrently."""
    active_planner = planner or routed_model(llm_config, analyzer_name=analyzer_name)
    routed, intents = await active_planner.plan_routes(cutoff, settings, search)

    async def _run_one(responder_id: str) -> None:
        responder = get_responder(responder_id)
        plan = active_planner.build_plan(routed, intents, responder=responder)
        static_model = _StaticPlanner(plan, responder)
        timing, error = await generate_answer(
            Interview(), cutoff, settings, search, static_model,
            started_ns, flush_ns, lambda proposal: on_update(responder_id, proposal),
        )
        on_outcome(responder_id, timing, error)

    await asyncio.gather(*(_run_one(rid) for rid in responder_names))
