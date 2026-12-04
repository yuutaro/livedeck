"""Unified layered evaluation engine shared by headless CLI, CI, and GUI."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import monotonic_ns
from typing import Literal
from uuid import uuid4

from pydantic import Field

from . import analyzers, core, cue_card_eval, dialogue, generation, intent as intent_mod, llm, responders, search as search_mod
from .analyzers import DEFAULT_ANALYZER, build_analyzer
from .conversations import ConversationStore
from .core import Cutoff, Interview, InterviewSettings, Speaker, Utterance
from .cue_card_eval import CueCardQuality, evaluate_cue_card
from .dialogue import DialogueState, extract_spoken_points_local
from .generation import _StaticPlanner, analyze_and_generate, generate_answer, routed_model
from .intent import ROUTES, IntentPlanner, routes_from_registry
from .llm import LLMConfig, OpenAIAnswerModel
from .replay import checkpoints_for, cutoff_at, replay_turns
from .responders import DEFAULT_RESPONDER, get_responder
from .search import DocumentIndex
from .taxonomy import TagId
from .workspace import Strict, Workspace

EvalStage = Literal['retrieval', 'intent', 'answer', 'e2e']
K = 3


class EvalTurn(Strict):
    speaker: Literal['i', 'u']
    text: str = Field(min_length=1)


class SingleTurnCase(Strict):
    id: str = Field(min_length=1)
    history: list[EvalTurn] = Field(default_factory=list)
    question: str = Field(min_length=1)
    intents: list[TagId] = Field(min_length=1)
    notes: str = ''


class SingleTurnDataset(Strict):
    version: Literal[1] = 1
    name: str = Field(min_length=1)
    cases: list[SingleTurnCase] = Field(min_length=1)


class SuiteWorkspaceEntry(Strict):
    id: str = Field(min_length=1)
    workspace: str = Field(min_length=1)
    sessions: list[str] | None = None


class SuiteSingleTurnEntry(Strict):
    id: str = Field(min_length=1)
    dataset: str = Field(min_length=1)


class EvalSuite(Strict):
    version: Literal[1] = 1
    name: str = Field(min_length=1)
    workspaces: list[SuiteWorkspaceEntry] = Field(default_factory=list)
    single_turn: list[SuiteSingleTurnEntry] = Field(default_factory=list)
    gates: dict[str, dict[str, float]] = Field(default_factory=dict)


class EvalCase(Strict):
    id: str
    group: str
    source_kind: Literal['workspace', 'single_turn']
    workspace_path: str | None = None
    session_id: str | None = None
    turn_id: str | None = None
    turns: list[EvalTurn]
    question: str
    gold_intents: list[TagId]
    relevant_record_ids: list[str] | None = None
    notes: str = ''


class CaseResult(Strict):
    case_id: str
    group: str
    source_kind: Literal['workspace', 'single_turn']
    workspace_path: str | None = None
    session_id: str | None = None
    turn_id: str | None = None
    question: str
    history: list[EvalTurn] = Field(default_factory=list)
    gold_intents: list[str]
    predicted_intents: list[str] = Field(default_factory=list)
    intent_exact: bool | None = None
    used_intents_for_retrieval: list[str] = Field(default_factory=list)
    gold_record_ids: list[str] | None = None
    fixed_record_ids: list[str] | None = None
    ranked_record_ids: list[str] | None = None
    cited_record_ids: list[str] = Field(default_factory=list)
    recall_at_3: float | None = None
    precision_at_3: float | None = None
    unexpected_retrieval: bool | None = None
    answer: str = ''
    spoken_points: list[str] = Field(default_factory=list)
    cue_card: CueCardQuality | None = None
    latency_ms: int | None = None
    first_sentence_ms: int | None = None
    error: str = ''
    record_titles: dict[str, str] = Field(default_factory=dict)
    notes: str = ''


class IntentClassMetrics(Strict):
    intent: str
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    support: int


class GroupSummary(Strict):
    total: int
    failed: int
    intent_exact_match: float | None = None
    intent_count: int = 0
    intent_macro_f1: float | None = None
    unknown_fallback_rate: float | None = None
    recall_at_3: float | None = None
    precision_at_3: float | None = None
    retrieval_count: int = 0
    unexpected_retrieval: int = 0
    no_retrieval_count: int = 0
    cue_card_count: int = 0
    cue_card_structure_rate: float | None = None
    cue_card_glanceable_rate: float | None = None
    caution_required_count: int = 0
    caution_coverage_rate: float | None = None
    gold_citation_recall: float | None = None
    non_redundant_rate: float | None = None
    avg_spoken_overlap_ratio: float | None = None
    citation_clean_rate: float | None = None
    ungrounded_number_rate: float | None = None
    first_sentence_p50_ms: float | None = None
    first_sentence_p95_ms: float | None = None
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None


class RunSummary(Strict):
    total: int
    failed: int
    intent_exact_match: float | None = None
    intent_count: int = 0
    intent_macro_f1: float | None = None
    unknown_fallback_rate: float | None = None
    per_intent: dict[str, IntentClassMetrics] = Field(default_factory=dict)
    confusion: dict[str, dict[str, int]] = Field(default_factory=dict)
    recall_at_3: float | None = None
    precision_at_3: float | None = None
    retrieval_count: int = 0
    unexpected_retrieval: int = 0
    no_retrieval_count: int = 0
    cue_card_count: int = 0
    cue_card_structure_rate: float | None = None
    cue_card_glanceable_rate: float | None = None
    caution_required_count: int = 0
    caution_coverage_rate: float | None = None
    gold_citation_recall: float | None = None
    non_redundant_rate: float | None = None
    avg_spoken_overlap_ratio: float | None = None
    citation_clean_rate: float | None = None
    ungrounded_number_rate: float | None = None
    first_sentence_p50_ms: float | None = None
    first_sentence_p95_ms: float | None = None
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    by_group: dict[str, GroupSummary] = Field(default_factory=dict)


class RunReport(Strict):
    version: Literal[1] = 1
    id: str = Field(default_factory=lambda: uuid4().hex)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    stage: EvalStage
    suite: str
    git_sha: str = ''
    logic_sha256: str = ''
    classifier: str | None = None
    responder: str | None = None
    model: str | None = None
    temperature: float | None = None
    qwen_thinking_disabled: bool | None = None
    avoid_repetition: bool | None = None
    summary: RunSummary
    cases: list[CaseResult]


class CaseDiff(Strict):
    case_id: str
    group: str
    question: str
    kind: Literal['improved', 'regressed', 'changed']
    details: list[str]
    before_intents: list[str]
    after_intents: list[str]
    before_ranked: list[str] | None = None
    after_ranked: list[str] | None = None
    before_answer: str = ''
    after_answer: str = ''


class DiffReport(Strict):
    baseline_id: str
    current_id: str
    metric_deltas: dict[str, tuple[float | None, float | None, float | None]]
    improved: list[CaseDiff]
    regressed: list[CaseDiff]
    changed: list[CaseDiff]


def logic_hash() -> str:
    analyzer_files = sorted(Path(analyzers.__file__).parent.glob('*.py'))
    responder_files = sorted(Path(responders.__file__).parent.glob('*.py'))
    parts = [Path(m.__file__).read_bytes() for m in (core, dialogue, generation, intent_mod, llm, search_mod)]
    parts.extend(p.read_bytes() for p in analyzer_files)
    parts.extend(p.read_bytes() for p in responder_files)
    return sha256(b'\0'.join(parts)).hexdigest()


def current_git_sha(repo_root: Path) -> str:
    try:
        proc = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=repo_root,
                              capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=3, check=False)
        return proc.stdout.strip() if proc.returncode == 0 else ''
    except (OSError, subprocess.SubprocessError):
        return ''


def load_suite(path: Path) -> EvalSuite:
    return EvalSuite.model_validate_json(path.read_bytes())


def load_suite_cases(suite: EvalSuite, repo_root: Path, *, groups: set[str] | None = None
                     ) -> tuple[list[EvalCase], dict[str, tuple[Workspace, DocumentIndex, dict[str, str]]]]:
    """Load and validate all cases referenced by a suite without mutating source workspaces."""
    cases: list[EvalCase] = []
    workspaces: dict[str, tuple[Workspace, DocumentIndex, dict[str, str]]] = {}
    seen_ids: set[str] = set()

    for entry in suite.workspaces:
        if groups and entry.id not in groups:
            continue
        ws_root = (repo_root / entry.workspace).resolve()
        ws = Workspace(ws_root)
        config = ws.config()
        records = ws.records()
        index = ws.validate(records, config=config)
        titles = {r.id: r.title for r in records.records}
        workspaces[entry.workspace] = (ws, index, titles)
        store = ConversationStore(ws.root)
        session_ids = entry.sessions if entry.sessions is not None else store.list_ids()
        for session_id in session_ids:
            conversation = store.load(session_id)
            points = checkpoints_for(ws, conversation)
            if not points:
                continue
            for pos, turn in enumerate(conversation.turns, 1):
                point = points.get(turn.id)
                if point is None:
                    continue
                if point.relevant_record_ids is not None and not set(point.relevant_record_ids) <= titles.keys():
                    raise ValueError(f'{entry.id}/{session_id}/{turn.id}: 正解レコード ID が索引にありません。')
                case_id = f'{entry.id}/{session_id}/{turn.id}'
                if case_id in seen_ids:
                    raise ValueError(f'重複したケース ID: {case_id}')
                seen_ids.add(case_id)
                prefix = [EvalTurn(speaker=t.speaker, text=t.text) for t in conversation.turns[:pos]]
                cases.append(EvalCase(
                    id=case_id,
                    group=entry.id,
                    source_kind='workspace',
                    workspace_path=entry.workspace,
                    session_id=session_id,
                    turn_id=turn.id,
                    turns=prefix,
                    question=turn.text,
                    gold_intents=list(point.intents),
                    relevant_record_ids=None if point.relevant_record_ids is None else list(point.relevant_record_ids),
                ))

    for entry in suite.single_turn:
        if groups and entry.id not in groups:
            continue
        ds_path = (repo_root / entry.dataset).resolve()
        dataset = SingleTurnDataset.model_validate_json(ds_path.read_bytes())
        for item in dataset.cases:
            case_id = f'{entry.id}/{item.id}'
            if case_id in seen_ids:
                raise ValueError(f'重複したケース ID: {case_id}')
            seen_ids.add(case_id)
            turns = [*item.history, EvalTurn(speaker='i', text=item.question)]
            cases.append(EvalCase(
                id=case_id,
                group=entry.id,
                source_kind='single_turn',
                turns=turns,
                question=item.question,
                gold_intents=list(item.intents),
                relevant_record_ids=None,
                notes=item.notes,
            ))

    if not cases:
        raise ValueError('評価対象のケースが見つかりません。')
    return cases, workspaces


def _cutoff_from_case(case: EvalCase) -> Cutoff:
    utterances = tuple(Utterance(Speaker(t.speaker), i - 1, i, t.text) for i, t in enumerate(case.turns, 1))
    return cutoff_at(utterances, len(utterances))


def _intents_allow_search(intents: list[TagId], routes=ROUTES) -> bool:
    return any((route := routes.get(item)) is not None and bool(route.searchable) for item in intents)


def _score_retrieval(
    gold_ids: list[str] | None,
    ranked_ids: list[str] | None,
    *,
    expects_no_search: bool = True,
) -> tuple[float | None, float | None, bool | None]:
    if gold_ids is None:
        return None, None, None
    top_k = None if ranked_ids is None else list(dict.fromkeys(ranked_ids))[:K]
    expected = set(gold_ids)
    if expected:
        hits = len(expected.intersection(top_k or ()))
        return hits / len(expected), hits / K, None
    if not expects_no_search:
        return None, None, None
    return None, None, (bool(top_k) if top_k is not None else None)


def _eval_retrieval_case(case: EvalCase, ws: Workspace, index: DocumentIndex, titles: dict[str, str]) -> CaseResult:
    started = monotonic_ns()
    settings = ws.config().settings()
    routes = routes_from_registry(ws.tags())
    cutoff = _cutoff_from_case(case)
    fixed_ids: list[str] = []
    ranked_ids: list[str] = []
    for item in case.gold_intents:
        route = routes.get(item)
        if route is None:
            continue
        sub = replace(cutoff, history=()) if route.isolate_context else cutoff
        injected, ranked = index.route_sources(sub, route.fixed, route.searchable, settings.target_id)
        fixed_ids.extend(s.document_id for s in injected if s.document_id)
        ranked_ids.extend(s.document_id for s in ranked if s.document_id)
    fixed_unique = list(dict.fromkeys(fixed_ids))
    ranked_unique = list(dict.fromkeys(ranked_ids))[:K]
    recall, precision, unexpected = _score_retrieval(
        case.relevant_record_ids,
        ranked_unique,
        expects_no_search=not _intents_allow_search(case.gold_intents, routes),
    )
    used_ids = set(case.relevant_record_ids or ()) | set(fixed_unique) | set(ranked_unique)
    elapsed_ms = (monotonic_ns() - started) // 1_000_000
    return CaseResult(
        case_id=case.id,
        group=case.group,
        source_kind=case.source_kind,
        workspace_path=case.workspace_path,
        session_id=case.session_id,
        turn_id=case.turn_id,
        question=case.question,
        history=case.turns[:-1],
        gold_intents=list(case.gold_intents),
        predicted_intents=[],
        intent_exact=None,
        used_intents_for_retrieval=list(case.gold_intents),
        gold_record_ids=case.relevant_record_ids,
        fixed_record_ids=fixed_unique,
        ranked_record_ids=ranked_unique,
        recall_at_3=recall,
        precision_at_3=precision,
        unexpected_retrieval=unexpected,
        latency_ms=elapsed_ms,
        record_titles={rid: titles[rid] for rid in used_ids if rid in titles},
        notes=case.notes,
    )


async def _eval_intent_case(case: EvalCase, planner: IntentPlanner, settings: InterviewSettings) -> CaseResult:
    started = monotonic_ns()
    cutoff = _cutoff_from_case(case)
    error = ''
    predicted: list[str] = []
    try:
        plan = await planner.prepare(cutoff, settings, DocumentIndex())
        predicted = list(plan.intents)
    except Exception as exc:
        error = str(exc) or '意図判定に失敗しました。'
    elapsed_ms = (monotonic_ns() - started) // 1_000_000
    gold = list(case.gold_intents)
    exact = (set(predicted) == set(gold)) if not error else False
    return CaseResult(
        case_id=case.id,
        group=case.group,
        source_kind=case.source_kind,
        workspace_path=case.workspace_path,
        session_id=case.session_id,
        turn_id=case.turn_id,
        question=case.question,
        history=case.turns[:-1],
        gold_intents=gold,
        predicted_intents=predicted,
        intent_exact=exact,
        latency_ms=elapsed_ms,
        error=error,
        notes=case.notes,
    )


async def _eval_e2e_case(case: EvalCase, ws: Workspace, index: DocumentIndex, titles: dict[str, str],
                         model, *, state: DialogueState | None = None,
                         avoid_repetition: bool = True) -> CaseResult:
    settings = ws.config().settings()
    cutoff = _cutoff_from_case(case)
    proposal = None

    def update(value):
        nonlocal proposal
        proposal = value

    now = monotonic_ns()
    spoken_used: tuple[str, ...] = ()
    analyzer = getattr(model, 'classify', None)
    if state is not None and hasattr(analyzer, 'analyze') and hasattr(analyzer, 'spec') and isinstance(model, IntentPlanner):
        analysis, timing, error = await analyze_and_generate(
            Interview(), state, cutoff, settings, index, analyzer, model, now, now, update,
            force=True, avoid_repetition=avoid_repetition,
        )
        if analysis is not None and analysis.action.value != 'wait':
            state.apply_analysis(analysis)
        spoken_used = state.active_spoken_points() if avoid_repetition else ()
    else:
        timing, error = await generate_answer(Interview(), cutoff, settings, index, model, now, now, update)
        if avoid_repetition:
            prior_user = [t.text for t in case.turns[:-1] if t.speaker == 'u'][-2:]
            spoken_used = tuple(p for txt in prior_user for p in extract_spoken_points_local(txt))

    predicted = list(proposal.intents) if proposal else []
    ranked_raw = list(proposal.ranked_record_ids) if proposal else ([] if not error else None)
    ranked_top = None if ranked_raw is None else list(dict.fromkeys(ranked_raw))[:K]
    cited = [s.document_id for s in (proposal.citations if proposal else ())]
    fixed_ids: list[str] = []
    evidence_texts: list[str] = []
    expected_cautions: list[str] = []
    routes = routes_from_registry(ws.tags())
    for raw in predicted:
        route = routes.get(raw)
        if route:
            sub = replace(cutoff, history=()) if route.isolate_context else cutoff
            injected, ranked_srcs = index.route_sources(sub, route.fixed, route.searchable, settings.target_id)
            fixed_ids.extend(s.document_id for s in injected if s.document_id)
            for s in (*injected, *ranked_srcs):
                evidence_texts.append(s.text)
                expected_cautions.extend(getattr(s, 'cautions', ()))
    if proposal and proposal.citations:
        for s in proposal.citations:
            evidence_texts.append(s.text)
            expected_cautions.extend(getattr(s, 'cautions', ()))
    fixed_unique = list(dict.fromkeys(fixed_ids))
    gold = list(case.gold_intents)
    exact = set(predicted) == set(gold)
    recall, precision, unexpected = _score_retrieval(
        case.relevant_record_ids,
        ranked_top,
        expects_no_search=not _intents_allow_search(case.gold_intents),
    )
    used_ids = set(case.relevant_record_ids or ()) | set(fixed_unique) | set(ranked_top or ()) | set(cited)

    answer_text = proposal.text if proposal else ''
    grounding_texts = [
        settings.situation,
        settings.answer_policy,
        *(t.text for t in case.turns),
        *evidence_texts,
    ]
    prior_spoken_texts = list(spoken_used) if spoken_used else [t.text for t in case.turns[:-1] if t.speaker == 'u'][-1:]
    cue_quality = evaluate_cue_card(
        answer_text,
        intents=predicted or gold,
        grounding_texts=grounding_texts,
        prior_spoken_texts=prior_spoken_texts,
        expected_cautions=expected_cautions,
        gold_record_ids=case.relevant_record_ids or (),
        cited_record_ids=cited,
        format_id=proposal.format_id if proposal else 'cue_card',
        error=error,
    )
    return CaseResult(
        case_id=case.id,
        group=case.group,
        source_kind=case.source_kind,
        workspace_path=case.workspace_path,
        session_id=case.session_id,
        turn_id=case.turn_id,
        question=case.question,
        history=case.turns[:-1],
        gold_intents=gold,
        predicted_intents=predicted,
        intent_exact=exact,
        used_intents_for_retrieval=predicted,
        gold_record_ids=case.relevant_record_ids,
        fixed_record_ids=fixed_unique,
        ranked_record_ids=ranked_top,
        cited_record_ids=cited,
        recall_at_3=recall,
        precision_at_3=precision,
        unexpected_retrieval=unexpected,
        answer=answer_text,
        spoken_points=list(spoken_used),
        cue_card=cue_quality,
        latency_ms=timing.completion_ms if timing else None,
        first_sentence_ms=timing.first_sentence_ms if timing else None,
        error=error,
        record_titles={rid: titles[rid] for rid in used_ids if rid in titles},
        notes=case.notes,
    )


async def _eval_answer_case(
    case: EvalCase,
    ws: Workspace,
    index: DocumentIndex,
    titles: dict[str, str],
    planner: IntentPlanner,
    *,
    avoid_repetition: bool = True,
) -> CaseResult:
    """Evaluate Stage 4 Responder in isolation using gold intents + deterministic retrieval (no Hop 1 drift)."""
    settings = ws.config().settings()
    cutoff = _cutoff_from_case(case)
    spoken_used: tuple[str, ...] = ()
    if avoid_repetition:
        prior_user = [t.text for t in case.turns[:-1] if t.speaker == 'u'][-2:]
        spoken_used = tuple(p for txt in prior_user for p in extract_spoken_points_local(txt))

    items = tuple((intent, cutoff.question) for intent in case.gold_intents)
    routed, intents = planner._route_parts(cutoff, items, settings, index, spoken_points=spoken_used)
    plan = planner.build_plan(routed, intents)
    static_model = _StaticPlanner(plan, planner.responder)

    proposal = None

    def update(value):
        nonlocal proposal
        proposal = value

    now = monotonic_ns()
    timing, error = await generate_answer(Interview(), cutoff, settings, index, static_model, now, now, update)

    gold = list(case.gold_intents)
    fixed_ids: list[str] = []
    ranked_ids: list[str] = []
    evidence_texts: list[str] = []
    expected_cautions: list[str] = []
    for part in routed:
        ranked_set = {s.document_id for s in part.ranked if s.document_id}
        for s in part.request.evidence:
            evidence_texts.append(s.text)
            expected_cautions.extend(getattr(s, 'cautions', ()))
            if s.document_id and s.document_id not in ranked_set:
                fixed_ids.append(s.document_id)
        ranked_ids.extend(s.document_id for s in part.ranked if s.document_id)
    fixed_unique = list(dict.fromkeys(fixed_ids))
    ranked_top = list(dict.fromkeys(ranked_ids))[:K]
    cited = [s.document_id for s in (proposal.citations if proposal else ())]
    recall, precision, unexpected = _score_retrieval(
        case.relevant_record_ids,
        ranked_top,
        expects_no_search=not _intents_allow_search(case.gold_intents),
    )
    used_ids = set(case.relevant_record_ids or ()) | set(fixed_unique) | set(ranked_top) | set(cited)

    answer_text = proposal.text if proposal else ''
    grounding_texts = [
        settings.situation,
        settings.answer_policy,
        *(t.text for t in case.turns),
        *evidence_texts,
    ]
    prior_spoken_texts = list(spoken_used) if spoken_used else [t.text for t in case.turns[:-1] if t.speaker == 'u'][-1:]
    cue_quality = evaluate_cue_card(
        answer_text,
        intents=gold,
        grounding_texts=grounding_texts,
        prior_spoken_texts=prior_spoken_texts,
        expected_cautions=expected_cautions,
        gold_record_ids=case.relevant_record_ids or (),
        cited_record_ids=cited,
        format_id=proposal.format_id if proposal else 'cue_card',
        error=error,
    )
    return CaseResult(
        case_id=case.id,
        group=case.group,
        source_kind=case.source_kind,
        workspace_path=case.workspace_path,
        session_id=case.session_id,
        turn_id=case.turn_id,
        question=case.question,
        history=case.turns[:-1],
        gold_intents=gold,
        predicted_intents=gold,
        intent_exact=None,
        used_intents_for_retrieval=gold,
        gold_record_ids=case.relevant_record_ids,
        fixed_record_ids=fixed_unique,
        ranked_record_ids=ranked_top,
        cited_record_ids=cited,
        recall_at_3=recall,
        precision_at_3=precision,
        unexpected_retrieval=unexpected,
        answer=answer_text,
        spoken_points=list(spoken_used),
        cue_card=cue_quality,
        latency_ms=timing.completion_ms if timing else None,
        first_sentence_ms=timing.first_sentence_ms if timing else None,
        error=error,
        record_titles={rid: titles[rid] for rid in used_ids if rid in titles},
        notes=case.notes,
    )


def _percentile(values: list[int], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct))))
    return float(ordered[idx])


def _compute_intent_metrics(results: list[CaseResult]
                            ) -> tuple[dict[str, IntentClassMetrics], float | None, dict[str, dict[str, int]]]:
    scored = [r for r in results if r.intent_exact is not None]
    if not scored:
        return {}, None, {}
    labels = sorted({label for r in scored for label in (*r.gold_intents, *r.predicted_intents)})
    per_intent: dict[str, IntentClassMetrics] = {}
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in scored:
        gset = set(r.gold_intents)
        pset = set(r.predicted_intents)
        # Attribute matches directly and mismatches across unmatched labels.
        matched = gset & pset
        for m in matched:
            confusion[m][m] += 1
        unmatched_g = sorted(gset - matched)
        unmatched_p = sorted(pset - matched)
        if unmatched_g and unmatched_p:
            for g in unmatched_g:
                for p in unmatched_p:
                    confusion[g][p] += 1
        elif unmatched_g:
            for g in unmatched_g:
                confusion[g]['(missed)'] += 1
        elif unmatched_p:
            for p in unmatched_p:
                confusion['(extra)'][p] += 1

    f1_for_macro: list[float] = []
    for label in labels:
        tp = sum(label in r.gold_intents and label in r.predicted_intents for r in scored)
        fp = sum(label not in r.gold_intents and label in r.predicted_intents for r in scored)
        fn = sum(label in r.gold_intents and label not in r.predicted_intents for r in scored)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_intent[label] = IntentClassMetrics(
            intent=label, tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f1=f1, support=support,
        )
        if support > 0:
            f1_for_macro.append(f1)
    macro_f1 = mean(f1_for_macro) if f1_for_macro else None
    clean_conf = {g: dict(sorted(preds.items())) for g, preds in sorted(confusion.items())}
    return per_intent, macro_f1, clean_conf


def summarize_results(results: list[CaseResult]) -> RunSummary:
    def _group_stats(rows: list[CaseResult]) -> GroupSummary:
        intent_rows = [r for r in rows if r.intent_exact is not None]
        recalls = [r.recall_at_3 for r in rows if r.recall_at_3 is not None]
        precisions = [r.precision_at_3 for r in rows if r.precision_at_3 is not None]
        negatives = [r.unexpected_retrieval for r in rows if r.unexpected_retrieval is not None]
        latencies = [r.latency_ms for r in rows if r.latency_ms is not None]
        first_ms = [r.first_sentence_ms for r in rows if r.first_sentence_ms is not None]
        cue_rows = [r.cue_card for r in rows if r.cue_card is not None and r.cue_card.applicable]
        caution_rows = [c for c in cue_rows if c.caution_required]
        gold_cite_scores = [c.gold_citation_recall for c in cue_rows if c.gold_citation_recall is not None]
        overlap_scores = [c.spoken_overlap_ratio for c in cue_rows if c.spoken_overlap_ratio is not None]
        _, macro_f1, _ = _compute_intent_metrics(rows)
        unknown_rate = (sum('unknown' in r.predicted_intents for r in intent_rows) / len(intent_rows)
                        if intent_rows else None)
        return GroupSummary(
            total=len(rows),
            failed=sum(bool(r.error) for r in rows),
            intent_exact_match=mean(int(bool(r.intent_exact)) for r in intent_rows) if intent_rows else None,
            intent_count=len(intent_rows),
            intent_macro_f1=macro_f1,
            unknown_fallback_rate=unknown_rate,
            recall_at_3=mean(recalls) if recalls else None,
            precision_at_3=mean(precisions) if precisions else None,
            retrieval_count=len(recalls),
            unexpected_retrieval=sum(bool(x) for x in negatives),
            no_retrieval_count=len(negatives),
            cue_card_count=len(cue_rows),
            cue_card_structure_rate=(mean(int(bool(c.structure_ok)) for c in cue_rows) if cue_rows else None),
            cue_card_glanceable_rate=(mean(int(bool(c.glanceable_ok)) for c in cue_rows) if cue_rows else None),
            caution_required_count=len(caution_rows),
            caution_coverage_rate=(mean(int(bool(c.caution_covered)) for c in caution_rows) if caution_rows else None),
            gold_citation_recall=(round(mean(gold_cite_scores), 4) if gold_cite_scores else None),
            non_redundant_rate=(
                round(mean(int(o < cue_card_eval.REDUNDANCY_WARN_THRESHOLD) for o in overlap_scores), 4)
                if overlap_scores else None
            ),
            avg_spoken_overlap_ratio=(round(mean(overlap_scores), 4) if overlap_scores else None),
            citation_clean_rate=(mean(int(bool(c.citation_clean)) for c in cue_rows) if cue_rows else None),
            ungrounded_number_rate=(mean(int(bool(c.ungrounded_numbers)) for c in cue_rows) if cue_rows else None),
            first_sentence_p50_ms=_percentile(first_ms, 0.50),
            first_sentence_p95_ms=_percentile(first_ms, 0.95),
            latency_p50_ms=_percentile(latencies, 0.50),
            latency_p95_ms=_percentile(latencies, 0.95),
        )

    overall = _group_stats(results)
    per_intent, macro_f1, confusion = _compute_intent_metrics(results)
    grouped: dict[str, list[CaseResult]] = defaultdict(list)
    for row in results:
        grouped[row.group].append(row)
    by_group = {name: _group_stats(rows) for name, rows in grouped.items()}
    return RunSummary(
        total=overall.total,
        failed=overall.failed,
        intent_exact_match=overall.intent_exact_match,
        intent_count=overall.intent_count,
        intent_macro_f1=macro_f1,
        unknown_fallback_rate=overall.unknown_fallback_rate,
        per_intent=per_intent,
        confusion=confusion,
        recall_at_3=overall.recall_at_3,
        precision_at_3=overall.precision_at_3,
        retrieval_count=overall.retrieval_count,
        unexpected_retrieval=overall.unexpected_retrieval,
        no_retrieval_count=overall.no_retrieval_count,
        cue_card_count=overall.cue_card_count,
        cue_card_structure_rate=overall.cue_card_structure_rate,
        cue_card_glanceable_rate=overall.cue_card_glanceable_rate,
        caution_required_count=overall.caution_required_count,
        caution_coverage_rate=overall.caution_coverage_rate,
        gold_citation_recall=overall.gold_citation_recall,
        non_redundant_rate=overall.non_redundant_rate,
        avg_spoken_overlap_ratio=overall.avg_spoken_overlap_ratio,
        citation_clean_rate=overall.citation_clean_rate,
        ungrounded_number_rate=overall.ungrounded_number_rate,
        first_sentence_p50_ms=overall.first_sentence_p50_ms,
        first_sentence_p95_ms=overall.first_sentence_p95_ms,
        latency_p50_ms=overall.latency_p50_ms,
        latency_p95_ms=overall.latency_p95_ms,
        by_group=by_group,
    )


async def run_suite(
    suite_path: Path,
    *,
    stage: EvalStage,
    repo_root: Path,
    llm_config: LLMConfig | None = None,
    groups: set[str] | None = None,
    concurrency: int = 4,
    analyzer_name: str = DEFAULT_ANALYZER,
    responder_name: str = DEFAULT_RESPONDER,
    avoid_repetition: bool = True,
    analyzer=None,
    model_factory=routed_model,
    on_progress: Callable[[int, int, CaseResult], None] | None = None,
) -> RunReport:
    """Execute a layered evaluation suite without Qt or audio dependencies."""
    suite = load_suite(suite_path)
    cases, workspaces = load_suite_cases(suite, repo_root, groups=groups)

    if stage == 'retrieval':
        selected = [c for c in cases if c.workspace_path is not None and c.relevant_record_ids is not None]
    elif stage in ('answer', 'e2e'):
        selected = [c for c in cases if c.workspace_path is not None]
    else:
        selected = cases

    if not selected:
        raise ValueError(f'ステージ {stage} の対象ケースがありません。')

    if stage in ('answer', 'e2e') and llm_config is None and model_factory is routed_model:
        raise ValueError(f'ステージ {stage} には LLM 設定が必要です。')

    results: list[CaseResult | None] = [None] * len(selected)
    done = 0
    used_classifier: str | None = None
    used_responder: str | None = None

    def _record(idx: int, res: CaseResult) -> None:
        nonlocal done
        results[idx] = res
        done += 1
        if on_progress is not None:
            on_progress(done, len(selected), res)

    if stage == 'retrieval':
        for idx, case in enumerate(selected):
            ws, index, titles = workspaces[case.workspace_path]
            _record(idx, _eval_retrieval_case(case, ws, index, titles))
    elif stage == 'intent':
        if analyzer is not None:
            classify_obj = analyzer
            spec = getattr(analyzer, 'spec', None)
            used_classifier = spec.id if spec is not None else 'custom'
        elif model_factory is not routed_model:
            built = model_factory(llm_config)
            classify_obj = built.classify
            used_classifier = getattr(built, 'classifier_id', 'custom')
        else:
            classify_obj = build_analyzer(analyzer_name, llm_config)
            used_classifier = classify_obj.spec.id
        planner = IntentPlanner(classify_obj, lambda _prompt: None)
        sem = asyncio.Semaphore(max(1, concurrency))

        async def _worker(idx: int, case: EvalCase) -> None:
            settings = (workspaces[case.workspace_path][0].config().settings()
                        if case.workspace_path in workspaces else InterviewSettings())
            async with sem:
                res = await _eval_intent_case(case, planner, settings)
            _record(idx, res)

        await asyncio.gather(*(_worker(i, c) for i, c in enumerate(selected)))
    elif stage == 'answer':
        if model_factory is routed_model:
            responder = get_responder(responder_name)
            planner = IntentPlanner(None, lambda prompt: OpenAIAnswerModel(llm_config, prompt=prompt), responder=responder)
        else:
            built = model_factory(llm_config)
            if isinstance(built, IntentPlanner):
                planner = built
            else:
                planner = IntentPlanner(None, lambda _prompt: built, responder=get_responder(responder_name))
        used_classifier = 'gold'
        used_responder = planner.responder_id
        sem = asyncio.Semaphore(max(1, concurrency))

        async def _answer_worker(idx: int, case: EvalCase) -> None:
            ws, index, titles = workspaces[case.workspace_path]
            async with sem:
                res = await _eval_answer_case(
                    case, ws, index, titles, planner, avoid_repetition=avoid_repetition,
                )
            _record(idx, res)

        await asyncio.gather(*(_answer_worker(i, c) for i, c in enumerate(selected)))
    else:
        model = (routed_model(llm_config, analyzer_name=analyzer_name, responder_name=responder_name)
                 if model_factory is routed_model else model_factory(llm_config))
        used_classifier = getattr(model, 'classifier_id', analyzer_name)
        used_responder = getattr(model, 'responder_id', responder_name)
        use_stateful = (
            isinstance(model, IntentPlanner)
            and hasattr(getattr(model, 'classify', None), 'analyze')
            and hasattr(getattr(model, 'classify', None), 'spec')
        )
        if use_stateful:
            # Run each session sequentially to maintain DialogueState & spoken_points across turns;
            # independent sessions still run concurrently up to `concurrency`.
            by_session: dict[tuple[str | None, str | None], list[tuple[int, EvalCase]]] = defaultdict(list)
            for idx, case in enumerate(selected):
                by_session[(case.workspace_path, case.session_id)].append((idx, case))
            sem = asyncio.Semaphore(max(1, concurrency))

            async def _session_worker(items: list[tuple[int, EvalCase]]) -> None:
                async with sem:
                    state = DialogueState()
                    recorded_len = 0
                    for idx, case in items:
                        ws, index, titles = workspaces[case.workspace_path]
                        for pos in range(recorded_len, len(case.turns)):
                            t = case.turns[pos]
                            tid = f't{pos + 1:04d}'
                            state.record(tid, Utterance(Speaker(t.speaker), pos, pos + 1, t.text))
                        recorded_len = len(case.turns)
                        res = await _eval_e2e_case(
                            case, ws, index, titles, model, state=state, avoid_repetition=avoid_repetition,
                        )
                        _record(idx, res)

            await asyncio.gather(*(_session_worker(items) for items in by_session.values()))
        else:
            sem = asyncio.Semaphore(max(1, concurrency))

            async def _worker(idx: int, case: EvalCase) -> None:
                ws, index, titles = workspaces[case.workspace_path]
                async with sem:
                    res = await _eval_e2e_case(
                        case, ws, index, titles, model, avoid_repetition=avoid_repetition,
                    )
                _record(idx, res)

            await asyncio.gather(*(_worker(i, c) for i, c in enumerate(selected)))

    final_results = [r for r in results if r is not None]
    return RunReport(
        stage=stage,
        suite=suite.name,
        git_sha=current_git_sha(repo_root),
        logic_sha256=logic_hash(),
        classifier=used_classifier,
        responder=used_responder,
        model=llm_config.model if llm_config else None,
        temperature=llm_config.temperature if llm_config else None,
        qwen_thinking_disabled=llm_config.disable_qwen_thinking if llm_config else None,
        avoid_repetition=avoid_repetition if stage in ('answer', 'e2e') else None,
        summary=summarize_results(final_results),
        cases=final_results,
    )


def save_report(report: RunReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(report.model_dump_json(indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)
    return path


def load_report(path: Path) -> RunReport:
    return RunReport.model_validate_json(path.read_bytes())


def check_gates(report: RunReport, thresholds: dict[str, float]) -> list[str]:
    """Return human-readable gate violations; empty list means pass."""
    s = report.summary
    failures: list[str] = []
    min_checks = {
        'min_intent_exact_match': ('種別一致率', s.intent_exact_match),
        'min_intent_macro_f1': ('種別 Macro-F1', s.intent_macro_f1),
        'min_recall_at_3': ('Recall@3', s.recall_at_3),
        'min_precision_at_3': ('Precision@3', s.precision_at_3),
        'min_cue_card_structure_rate': ('カンペ構造遵守率', s.cue_card_structure_rate),
        'min_cue_card_glanceable_rate': ('一瞥合格率', s.cue_card_glanceable_rate),
        'min_caution_coverage_rate': ('注意・事実境界カバー率', s.caution_coverage_rate),
        'min_citation_clean_rate': ('生ID漏れなし率', s.citation_clean_rate),
    }
    max_checks = {
        'max_failed': ('失敗件数', float(s.failed)),
        'max_unexpected_retrieval': ('不要な検索件数', float(s.unexpected_retrieval)),
        'max_unknown_fallback_rate': ('unknown フォールバック率', s.unknown_fallback_rate),
        'max_ungrounded_number_rate': ('根拠外数値の出現率', s.ungrounded_number_rate),
        'max_first_sentence_p95_ms': ('初速 p95 (ms)', s.first_sentence_p95_ms),
    }
    for key, (label, actual) in min_checks.items():
        if key in thresholds:
            limit = thresholds[key]
            if actual is None or actual < limit:
                actual_str = 'N/A' if actual is None else f'{actual:.4f}'
                failures.append(f'{label}: {actual_str} < 下限 {limit:.4f}')
    for key, (label, actual) in max_checks.items():
        if key in thresholds:
            limit = thresholds[key]
            if actual is not None and actual > limit:
                failures.append(f'{label}: {actual:.4f} > 上限 {limit:.4f}')
    return failures


def compare_reports(baseline: RunReport, current: RunReport) -> DiffReport:
    metrics = (
        'intent_exact_match', 'intent_macro_f1', 'recall_at_3', 'precision_at_3',
        'unknown_fallback_rate', 'cue_card_structure_rate', 'cue_card_glanceable_rate',
        'citation_clean_rate', 'ungrounded_number_rate',
    )
    deltas: dict[str, tuple[float | None, float | None, float | None]] = {}
    for key in metrics:
        b = getattr(baseline.summary, key)
        c = getattr(current.summary, key)
        deltas[key] = (b, c, (c - b) if (b is not None and c is not None) else None)

    base_map = {row.case_id: row for row in baseline.cases}
    improved: list[CaseDiff] = []
    regressed: list[CaseDiff] = []
    changed: list[CaseDiff] = []

    for cur in current.cases:
        old = base_map.get(cur.case_id)
        if old is None:
            continue
        score_delta = 0
        details: list[str] = []
        if old.intent_exact != cur.intent_exact and old.intent_exact is not None and cur.intent_exact is not None:
            score_delta += 1 if cur.intent_exact else -1
            details.append(f'意図: {old.predicted_intents} -> {cur.predicted_intents}')
        elif old.predicted_intents != cur.predicted_intents:
            details.append(f'意図変化: {old.predicted_intents} -> {cur.predicted_intents}')
        if old.recall_at_3 is not None and cur.recall_at_3 is not None and old.recall_at_3 != cur.recall_at_3:
            score_delta += 1 if cur.recall_at_3 > old.recall_at_3 else -1
            details.append(f'Recall@3: {old.recall_at_3:.2f} -> {cur.recall_at_3:.2f}')
        if old.unexpected_retrieval is not None and cur.unexpected_retrieval is not None and old.unexpected_retrieval != cur.unexpected_retrieval:
            score_delta += -1 if cur.unexpected_retrieval else 1
            details.append(f'不要検索: {old.unexpected_retrieval} -> {cur.unexpected_retrieval}')
        if old.answer != cur.answer and (old.answer or cur.answer):
            details.append('回答テキスト変化')
        if not details:
            continue
        kind: Literal['improved', 'regressed', 'changed'] = (
            'improved' if score_delta > 0 else 'regressed' if score_delta < 0 else 'changed'
        )
        diff = CaseDiff(
            case_id=cur.case_id,
            group=cur.group,
            question=cur.question,
            kind=kind,
            details=details,
            before_intents=old.predicted_intents,
            after_intents=cur.predicted_intents,
            before_ranked=old.ranked_record_ids,
            after_ranked=cur.ranked_record_ids,
            before_answer=old.answer,
            after_answer=cur.answer,
        )
        if kind == 'improved':
            improved.append(diff)
        elif kind == 'regressed':
            regressed.append(diff)
        else:
            changed.append(diff)
    return DiffReport(baseline_id=baseline.id, current_id=current.id, metric_deltas=deltas,
                      improved=improved, regressed=regressed, changed=changed)


def _fmt_pct(value: float | None) -> str:
    return '—' if value is None else f'{value:.1%}'


def _fmt_delta(value: float | None) -> str:
    return '—' if value is None else f'{value:+.1%}'


def format_markdown(report: RunReport, diff: DiffReport | None = None,
                    gate_failures: list[str] | None = None) -> str:
    s = report.summary
    lines = [
        f'# Eval Report (`{report.stage}` · {report.suite})',
        '',
        f'- Run ID: `{report.id[:12]}` · Git: `{report.git_sha or "n/a"}` · Logic: `{report.logic_sha256[:12]}`',
        (
            f'- Classifier: `{report.classifier or "none"}` · Responder: `{report.responder or "none"}` '
            f'· Model: `{report.model or "none (offline)"}` · Qwen thinking off: `{report.qwen_thinking_disabled}`'
            + (f' · Avoid repetition: `{report.avoid_repetition}`' if report.avoid_repetition is not None else '')
            + f' · Cases: `{s.total}` (failed: `{s.failed}`)'
        ),
        '',
        '## Overall Summary',
        '',
        '| Metric | Value |',
        '| --- | --- |',
        f'| Intent Exact Match | {_fmt_pct(s.intent_exact_match)} ({s.intent_count} cases) |',
        f'| Intent Macro-F1 | {_fmt_pct(s.intent_macro_f1)} |',
        f'| Unknown Fallback Rate | {_fmt_pct(s.unknown_fallback_rate)} |',
        f'| Recall@3 | {_fmt_pct(s.recall_at_3)} ({s.retrieval_count} cases) |',
        f'| Precision@3 | {_fmt_pct(s.precision_at_3)} |',
        f'| Unexpected Retrieval | {s.unexpected_retrieval}/{s.no_retrieval_count} |',
        f'| Cue Card Structure / Glanceable | {_fmt_pct(s.cue_card_structure_rate)} / {_fmt_pct(s.cue_card_glanceable_rate)} ({s.cue_card_count} cases) |',
        f'| Caution Coverage | {_fmt_pct(s.caution_coverage_rate)} ({s.caution_required_count} cases) |',
        f'| Citation Clean / Ungrounded Numbers | {_fmt_pct(s.citation_clean_rate)} / {_fmt_pct(s.ungrounded_number_rate)} |',
        f'| First Sentence p50 / p95 | {s.first_sentence_p50_ms or 0:.0f} ms / {s.first_sentence_p95_ms or 0:.0f} ms |',
        f'| Completion Latency p50 / p95 | {s.latency_p50_ms or 0:.0f} ms / {s.latency_p95_ms or 0:.0f} ms |',
    ]

    if gate_failures is not None:
        lines.extend(['', '## Gate Result', ''])
        if not gate_failures:
            lines.append('- PASS')
        else:
            lines.extend(f'- FAIL: {item}' for item in gate_failures)

    if len(s.by_group) > 1:
        lines.extend([
            '', '## By Group', '',
            '| Group | Cases | Intent Exact | Macro-F1 | Recall@3 | Precision@3 | Unexpected | Failed |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for name, g in s.by_group.items():
            lines.append(
                f'| {name} | {g.total} | {_fmt_pct(g.intent_exact_match)} | {_fmt_pct(g.intent_macro_f1)} '
                f'| {_fmt_pct(g.recall_at_3)} | {_fmt_pct(g.precision_at_3)} '
                f'| {g.unexpected_retrieval}/{g.no_retrieval_count} | {g.failed} |'
            )

    if s.per_intent:
        lines.extend([
            '', '## Per-Intent Metrics', '',
            '| Intent | Support | Precision | Recall | F1 | TP / FP / FN |',
            '| --- | ---: | ---: | ---: | ---: | --- |',
        ])
        for name, m in s.per_intent.items():
            lines.append(
                f'| `{name}` | {m.support} | {m.precision:.1%} | {m.recall:.1%} | {m.f1:.1%} | {m.tp}/{m.fp}/{m.fn} |'
            )

    if s.confusion:
        pairs = [(g, p, cnt) for g, preds in s.confusion.items() for p, cnt in preds.items() if g != p]
        pairs.sort(key=lambda item: (-item[2], item[0], item[1]))
        if pairs:
            lines.extend(['', '## Top Confusions (Gold -> Predicted)', '', '| Gold | Predicted | Count |', '| --- | --- | ---: |'])
            for g, p, cnt in pairs[:15]:
                lines.append(f'| `{g}` | `{p}` | {cnt} |')

    if diff is not None:
        lines.extend([
            '', f'## Diff vs Baseline (`{diff.baseline_id[:12]}`)', '',
            '| Metric | Baseline | Current | Delta |',
            '| --- | ---: | ---: | ---: |',
        ])
        for key, (b, c, d) in diff.metric_deltas.items():
            if b is None and c is None:
                continue
            lines.append(f'| `{key}` | {_fmt_pct(b)} | {_fmt_pct(c)} | {_fmt_delta(d)} |')
        lines.append(f'\nImproved: **{len(diff.improved)}**, Regressed: **{len(diff.regressed)}**, Other changed: **{len(diff.changed)}**')
        for label, items in (('Regressed', diff.regressed), ('Improved', diff.improved)):
            if items:
                lines.extend(['', f'### {label}', ''])
                for item in items[:20]:
                    lines.append(f'- `{item.case_id}`: {"; ".join(item.details)}')

    mismatches = [
        r for r in report.cases
        if (r.error or r.intent_exact is False or (r.recall_at_3 is not None and r.recall_at_3 < 1.0)
            or r.unexpected_retrieval or (r.cue_card is not None and r.cue_card.has_warning))
    ]
    if mismatches:
        lines.extend(['', '## Mismatches & Warnings', ''])
        for r in mismatches[:30]:
            parts = []
            if r.intent_exact is False:
                parts.append(f'intent gold={r.gold_intents} pred={r.predicted_intents}')
            if r.recall_at_3 is not None and r.recall_at_3 < 1.0:
                parts.append(f'recall@3={r.recall_at_3:.2f} gold={r.gold_record_ids} ranked={r.ranked_record_ids}')
            if r.unexpected_retrieval:
                parts.append(f'unexpected_retrieval={r.ranked_record_ids}')
            if r.cue_card is not None and r.cue_card.has_warning:
                parts.append('cue_card: ' + '; '.join(r.cue_card.warnings))
            if r.error:
                parts.append(f'error={r.error}')
            q_short = r.question[:50] + ('…' if len(r.question) > 50 else '')
            lines.append(f'- `{r.case_id}` ({q_short}): {" | ".join(parts)}')

    return '\n'.join(lines) + '\n'
