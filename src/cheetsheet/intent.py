"""Intent routing. The classifier proposes labels; only local policy selects data."""

import asyncio
import re
from dataclasses import dataclass, replace
from enum import StrEnum

from .core import AnswerJob, AnswerPlan, AnswerRequest, InterviewSettings
from .fixed_cues import strip_cue_markdown_heading
from .llm import LLMError
from .responders import DEFAULT_RESPONDER, Responder, get_responder
from .search import DocumentIndex
from .taxonomy import DEFAULT_TAG_REGISTRY


class Intent(StrEnum):
    GREETING = 'greeting'
    INTRO = 'self_intro'
    EXPERIENCE = 'experience'
    MOTIVATION = 'motivation'
    KNOWLEDGE = 'knowledge'
    VALUES = 'values'
    REVERSE = 'reverse_question'
    LOGISTICS = 'logistics'
    NO_ACTION = 'no_action'
    UNKNOWN = 'unknown'


@dataclass(frozen=True, slots=True)
class IntentPart:
    intent: Intent
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Route:
    instruction: str
    fixed: tuple[str, ...] = ()
    searchable: tuple[str, ...] = ()
    effort: str = 'fast'
    web_policy: str = 'disabled'
    response_format: str = 'cue_card'


ROUTES = {
    Intent(spec.id): Route(
        instruction=spec.instruction,
        fixed=spec.fixed,
        searchable=spec.searchable,
        effort=spec.effort,
        web_policy=spec.web_policy,
        response_format=spec.response_format,
    )
    for spec in DEFAULT_TAG_REGISTRY
    if spec.actionable
}

_GREETING = re.compile(r'(?:本日は)?(?:どうぞ)?よろしくお願い(?:いた)?します[。！!\s]*')


def is_pure_greeting(question: str) -> bool:
    return bool(_GREETING.fullmatch(question.strip()))


def validate_parts(question, parts):
    if not 1 <= len(parts) <= 4:
        raise ValueError('invalid intent count')
    # Allow label-only classifiers that return unique intents spanning the entire question.
    if (question.strip() and all(type(p.start) is int and type(p.end) is int
                                 and p.start == 0 and p.end == len(question) for p in parts)):
        if len({p.intent for p in parts}) != len(parts):
            raise ValueError('duplicate full-span intent')
        return tuple(parts)
    previous = 0
    for part in parts:
        if (type(part.start) is not int or type(part.end) is not int
                or not previous <= part.start < part.end <= len(question)
                or not question[part.start:part.end].strip()):
            raise ValueError('invalid intent span')
        previous = part.end
    return tuple(parts)


@dataclass(frozen=True, slots=True)
class RoutedPart:
    request: AnswerRequest
    route: Route | None = None
    fixed_text: str = ''
    ranked: tuple = ()
    fixed_format_id: str = ''
    fixed_citations: tuple = ()


class IntentPlanner:
    def __init__(self, classify, model_for_prompt, *, responder: Responder | None = None):
        self.classify = classify
        self.model_for_prompt = model_for_prompt
        self.responder = responder or get_responder(DEFAULT_RESPONDER)

    @property
    def classifier_id(self) -> str:
        spec = getattr(self.classify, 'spec', None)
        return spec.id if spec is not None else 'custom'

    @property
    def responder_id(self) -> str:
        return self.responder.spec.id

    def _route_parts(self, cutoff, items, settings, search, *, spoken_points: tuple[str, ...] = ()
                     ) -> tuple[tuple[RoutedPart, ...], tuple[str, ...]]:
        """Map (Intent, question_text) pairs to RoutedParts using local retrieval policy."""
        actionable = any(intent not in {Intent.GREETING, Intent.NO_ACTION} for intent, _ in items)
        routed: list[RoutedPart] = []
        for intent, part_question in items:
            sub = replace(cutoff, question=part_question.strip() or cutoff.question)
            empty = AnswerRequest(sub, InterviewSettings(), ())
            if intent == Intent.NO_ACTION or (intent == Intent.GREETING and actionable):
                continue
            if intent == Intent.GREETING:
                routed.append(RoutedPart(empty, fixed_text='よろしくお願いいたします。'))
                break
            if intent == Intent.UNKNOWN:
                routed.append(RoutedPart(empty, fixed_text='質問の意図を確認してから答える。'))
                continue
            route = ROUTES[intent]
            if intent == Intent.KNOWLEDGE:
                # Do not send personal settings, other portions of a compound question,
                # or the full interview history to the knowledge-answer request.
                sub = replace(sub, history=())
                answer_settings = InterviewSettings()
                part_spoken = ()
            else:
                answer_settings = settings
                part_spoken = spoken_points
            if isinstance(search, DocumentIndex):
                injected, ranked = search.route_sources(sub, route.fixed, route.searchable, settings.target_id)
                evidence = injected + ranked
            else:
                injected = ()
                evidence = ranked = search.search(sub)[:3] if intent == Intent.EXPERIENCE else ()
            if route.response_format == 'fixed_script' and intent == Intent.INTRO:
                cue_src = search.fixed_cue_for(intent.value) if hasattr(search, 'fixed_cue_for') else None
                if cue_src is not None:
                    script_text = strip_cue_markdown_heading(cue_src.text)
                    if script_text:
                        routed.append(RoutedPart(
                            AnswerRequest(sub, answer_settings, (cue_src,), spoken_points=part_spoken),
                            fixed_text=script_text,
                            fixed_format_id='fixed_script',
                            fixed_citations=(cue_src,),
                        ))
                        continue
            routed.append(RoutedPart(
                AnswerRequest(sub, answer_settings, evidence, spoken_points=part_spoken),
                route=route,
                ranked=ranked,
            ))
        intents = tuple(dict.fromkeys(intent.value for intent, _ in items
                                      if not (intent == Intent.GREETING and actionable)))
        return tuple(routed), intents

    async def plan_routes(self, cutoff, settings, search) -> tuple[tuple[RoutedPart, ...], tuple[str, ...]]:
        question = cutoff.question
        if hasattr(self.classify, 'analyze') and hasattr(self.classify, 'spec'):
            from .analyzers import invoke_analyzer
            from .dialogue import DialogueState, TurnAction

            timeout_s = getattr(self.classify.spec, 'timeout_s', 12.0)
            state = DialogueState.from_cutoff(cutoff)
            catalog = search.catalog() if hasattr(search, 'catalog') else ()
            glossary = search.glossary_hints() if hasattr(search, 'glossary_hints') else ()
            try:
                async with asyncio.timeout(timeout_s):
                    analysis = await invoke_analyzer(
                        self.classify, state, settings, catalog=catalog, glossary=glossary,
                        products=search.product_readings() if hasattr(search, 'product_readings') else (),
                    )
            except (LLMError, ValueError, TimeoutError):
                return self._route_parts(cutoff, ((Intent.UNKNOWN, question),), settings, search)
            if analysis.action == TurnAction.WAIT or not analysis.parts:
                return self._route_parts(cutoff, ((Intent.NO_ACTION, question),), settings, search)
            items = []
            for part in analysis.parts:
                try:
                    intent = Intent(part.intent)
                except ValueError:
                    intent = Intent.UNKNOWN
                items.append((intent, part.question or analysis.resolved_question or question))
            return self._route_parts(cutoff, tuple(items), settings, search)
        if is_pure_greeting(question):
            parts = (IntentPart(Intent.GREETING, 0, len(question)),)
        else:
            try:
                async with asyncio.timeout(5):
                    parts = validate_parts(question, await self.classify(question, cutoff.history[-6:]))
            except (LLMError, ValueError, TimeoutError):
                parts = (IntentPart(Intent.UNKNOWN, 0, len(question)),)
        items = tuple((part.intent, question[part.start:part.end].strip()) for part in parts)
        return self._route_parts(cutoff, items, settings, search)

    def plan_from_analysis(
        self,
        cutoff,
        analysis,
        settings,
        search,
        *,
        responder: Responder | None = None,
        spoken_points: tuple[str, ...] = (),
    ) -> AnswerPlan:
        """Build an AnswerPlan directly from a mid-stage TurnAnalysis (no second classifier hop)."""
        from .dialogue import TurnAction

        if analysis.action == TurnAction.WAIT or not analysis.parts:
            return AnswerPlan((), ())
        items = []
        for part in analysis.parts:
            try:
                intent = Intent(part.intent)
            except ValueError:
                intent = Intent.UNKNOWN
            items.append((intent, part.question or analysis.resolved_question or cutoff.question))
        routed, intents = self._route_parts(cutoff, tuple(items), settings, search, spoken_points=spoken_points)
        return self.build_plan(routed, intents, responder=responder)

    def build_plan(self, routed: tuple[RoutedPart, ...], intents: tuple[str, ...],
                   *, responder: Responder | None = None) -> AnswerPlan:
        active = responder or self.responder
        jobs = []
        for item in routed:
            if item.route is None:
                jobs.append(AnswerJob(
                    item.request,
                    text=item.fixed_text,
                    format_id=item.fixed_format_id,
                    fixed_citations=item.fixed_citations,
                ))
                continue
            prompt = active.build_prompt(item.route.instruction, effort=item.route.effort)
            jobs.append(AnswerJob(item.request, self.model_for_prompt(prompt), ranked=item.ranked))
        return AnswerPlan(tuple(jobs), intents)

    async def prepare(self, cutoff, settings, search):
        routed, intents = await self.plan_routes(cutoff, settings, search)
        return self.build_plan(routed, intents)
