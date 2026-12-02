"""Intent routing driven by TagRegistry (supports built-in and custom user-defined tags)."""

import asyncio
import re
from dataclasses import dataclass, replace

from .core import AnswerJob, AnswerPlan, AnswerRequest, InterviewSettings
from .fixed_cues import strip_cue_markdown_heading
from .llm import LLMError
from .responders import DEFAULT_RESPONDER, Responder, get_responder
from .search import DocumentIndex
from .taxonomy import DEFAULT_TAG_REGISTRY, ResponseMode, TagId, TagRegistry


@dataclass(frozen=True, slots=True)
class IntentPart:
    intent: TagId
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Route:
    instruction: str
    fixed: tuple[str, ...] = ()
    searchable: tuple[str, ...] = ()
    effort: str = 'fast'
    web_policy: str = 'disabled'
    response_mode: ResponseMode = 'strategy_card'
    isolate_context: bool = False


def routes_from_registry(tags: TagRegistry = DEFAULT_TAG_REGISTRY) -> dict[TagId, Route]:
    return {
        spec.id: Route(
            instruction=spec.instruction,
            fixed=spec.fixed,
            searchable=spec.searchable,
            effort=spec.effort,
            web_policy=spec.web_policy,
            response_mode=spec.response_mode,
            isolate_context=spec.isolate_context,
        )
        for spec in tags
        if spec.actionable
    }


ROUTES: dict[TagId, Route] = routes_from_registry(DEFAULT_TAG_REGISTRY)

_OPENING_RE = re.compile(r'(?:本日は)?(?:どうぞ)?よろしくお願い(?:いた)?します[。！!\s]*')


def is_pure_opening(question: str) -> bool:
    return bool(_OPENING_RE.fullmatch(question.strip()))


def validate_parts(question, parts):
    if not 1 <= len(parts) <= 4:
        raise ValueError('invalid intent count')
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


_BUILTIN_FALLBACK_TEXT: dict[str, str] = {
    'opening': 'よろしくお願いいたします。',
    'closing': '本日は貴重なお時間をいただきありがとうございました。引き続きよろしくお願いいたします。',
    'unknown': '質問の意図を確認してから答える。',
}


class IntentPlanner:
    def __init__(
        self,
        classify,
        model_for_prompt,
        *,
        responder: Responder | None = None,
        tags: TagRegistry = DEFAULT_TAG_REGISTRY,
    ):
        self.classify = classify
        self.model_for_prompt = model_for_prompt
        self.responder = responder or get_responder(DEFAULT_RESPONDER)
        self.tags = tags

    @property
    def classifier_id(self) -> str:
        spec = getattr(self.classify, 'spec', None)
        return spec.id if spec is not None else 'custom'

    @property
    def responder_id(self) -> str:
        return self.responder.spec.id

    def _spec_for(self, tag_id: TagId):
        if self.tags.has(tag_id):
            return self.tags.get(tag_id)
        if self.tags.has('unknown'):
            return self.tags.get('unknown')
        return DEFAULT_TAG_REGISTRY.get('unknown')

    def _route_parts(
        self,
        cutoff,
        items,
        settings,
        search,
        *,
        spoken_points: tuple[str, ...] = (),
    ) -> tuple[tuple[RoutedPart, ...], tuple[TagId, ...]]:
        """Map (tag_id, question_text) pairs to RoutedParts using TagRegistry policy."""
        resolved_items = [(str(tag_id), q) for tag_id, q in items]
        specs = [(self._spec_for(tag_id), q) for tag_id, q in resolved_items]
        has_actionable = any(spec.actionable for spec, _ in specs)

        routed: list[RoutedPart] = []
        emitted_ids: list[TagId] = []
        for spec, part_question in specs:
            sub = replace(cutoff, question=part_question.strip() or cutoff.question)
            empty = AnswerRequest(sub, InterviewSettings(), ())
            if has_actionable and not spec.actionable:
                continue
            if spec.id not in emitted_ids:
                emitted_ids.append(spec.id)
            if spec.response_mode == 'no_action':
                continue

            if spec.response_mode == 'fixed_script':
                cue_src = search.fixed_cue_for(spec.id) if hasattr(search, 'fixed_cue_for') else None
                if cue_src is not None:
                    script_text = strip_cue_markdown_heading(cue_src.text)
                    if script_text:
                        routed.append(RoutedPart(
                            AnswerRequest(sub, settings, (cue_src,), spoken_points=spoken_points),
                            fixed_text=script_text,
                            fixed_format_id='fixed_script',
                            fixed_citations=(cue_src,),
                        ))
                        if spec.id in ('opening', 'closing'):
                            break
                        continue
                fallback_text = _BUILTIN_FALLBACK_TEXT.get(spec.id, '')
                if fallback_text:
                    routed.append(RoutedPart(
                        empty,
                        fixed_text=fallback_text,
                        fixed_format_id='fixed_script',
                    ))
                    if spec.id in ('opening', 'closing'):
                        break
                    continue

            route = Route(
                instruction=spec.instruction,
                fixed=spec.fixed,
                searchable=spec.searchable,
                effort=spec.effort,
                web_policy=spec.web_policy,
                response_mode=spec.response_mode,
                isolate_context=spec.isolate_context,
            )
            if spec.isolate_context:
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
                evidence = ranked = search.search(sub)[:3] if route.searchable else ()

            routed.append(RoutedPart(
                AnswerRequest(sub, answer_settings, evidence, spoken_points=part_spoken),
                route=route,
                ranked=ranked,
            ))

        return tuple(routed), tuple(emitted_ids)

    async def plan_routes(self, cutoff, settings, search) -> tuple[tuple[RoutedPart, ...], tuple[TagId, ...]]:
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
                return self._route_parts(cutoff, (('unknown', question),), settings, search)
            if analysis.action == TurnAction.WAIT or not analysis.parts:
                return self._route_parts(cutoff, (('no_action', question),), settings, search)
            items = tuple(
                (part.intent if self.tags.has(part.intent) else 'unknown',
                 part.question or analysis.resolved_question or question)
                for part in analysis.parts
            )
            return self._route_parts(cutoff, items, settings, search)
        if is_pure_opening(question):
            parts = (IntentPart('opening', 0, len(question)),)
        else:
            try:
                async with asyncio.timeout(5):
                    parts = validate_parts(question, await self.classify(question, cutoff.history[-6:]))
            except (LLMError, ValueError, TimeoutError):
                parts = (IntentPart('unknown', 0, len(question)),)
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
        items = tuple(
            (part.intent if self.tags.has(part.intent) else 'unknown',
             part.question or analysis.resolved_question or cutoff.question)
            for part in analysis.parts
        )
        routed, intents = self._route_parts(cutoff, items, settings, search, spoken_points=spoken_points)
        return self.build_plan(routed, intents, responder=responder)

    def build_plan(
        self,
        routed: tuple[RoutedPart, ...],
        intents: tuple[TagId, ...],
        *,
        responder: Responder | None = None,
    ) -> AnswerPlan:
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
            try:
                job_responder = get_responder(item.route.response_mode) if responder is None else active
            except ValueError:
                job_responder = active
            prompt = job_responder.build_prompt(item.route.instruction, effort=item.route.effort)
            jobs.append(AnswerJob(
                item.request,
                self.model_for_prompt(prompt),
                ranked=item.ranked,
                format_id=job_responder.spec.format_id,
            ))
        return AnswerPlan(tuple(jobs), intents)

    async def prepare(self, cutoff, settings, search):
        routed, intents = await self.plan_routes(cutoff, settings, search)
        return self.build_plan(routed, intents)
