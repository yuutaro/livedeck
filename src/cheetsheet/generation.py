"""Answer generation shared by the desktop worker and offline eval runner."""

import asyncio
from collections.abc import Sequence
from contextlib import aclosing
from dataclasses import replace
import re
from time import monotonic_ns
from typing import NamedTuple

from .classifiers import DEFAULT_CLASSIFIER, build_classifier
from .core import AnswerPlan, Interview
from .intent import IntentPlanner
from .llm import LLMError, OpenAIAnswerModel
from .responders import DEFAULT_RESPONDER, get_responder

_SENTENCE = re.compile(r"[。！？!?]|[^\s]\n")


class Timing(NamedTuple):
    flush_ms: int
    first_sentence_ms: int | None
    completion_ms: int


def routed_model(config, *, classifier_name: str = DEFAULT_CLASSIFIER,
                 responder_name: str = DEFAULT_RESPONDER):
    classifier = build_classifier(classifier_name, config)
    responder = get_responder(responder_name)
    return IntentPlanner(classifier, lambda prompt: OpenAIAnswerModel(config, prompt=prompt), responder=responder)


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
    classifier_name: str = DEFAULT_CLASSIFIER,
    planner: IntentPlanner | None = None,
):
    """Run intent routing + retrieval once, then stream multiple responders concurrently."""
    active_planner = planner or routed_model(llm_config, classifier_name=classifier_name)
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
