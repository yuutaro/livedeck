"""Shared mid-stage dialogue analyzer evaluation engine (used by both CLI and developer GUI)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean
from time import monotonic_ns
from typing import Literal

from pydantic import Field

from .conversations import ConversationStore
from .core import Speaker, Utterance
from .dialogue import (
    DEFAULT_ANALYZER,
    DialogueState,
    TurnAction,
    build_analyzer,
)
from .intent import ROUTES, Intent
from .llm import LLMConfig
from .transcript_topics import TopicMeta
from .workspace import Strict, Workspace


class DialogueTurnResult(Strict):
    turn_index: int = Field(ge=1)
    turn_id: str
    text: str
    backchannel: bool
    expected_action: str
    predicted_action: str
    action_match: bool
    expected_trigger: bool
    predicted_trigger: bool
    expected_topic_group: str = ''
    expected_intents: list[str] = Field(default_factory=list)
    predicted_intents: list[str] = Field(default_factory=list)
    intent_match: bool | None = None
    topic_id: str = ''
    topic_label: str = ''
    resolved_question: str = ''
    gold_record_ids: list[str] | None = None
    ranked_record_ids: list[str] = Field(default_factory=list)
    recall_at_3: float | None = None
    latency_ms: int = Field(ge=0)
    notes: str = ''

    @property
    def is_mismatch(self) -> bool:
        return (
            not self.action_match
            or self.intent_match is False
            or (self.recall_at_3 is not None and self.recall_at_3 < 1.0)
        )


class DialogueEvalTopic(Strict):
    topic_id: str
    label: str
    intents: list[str] = Field(default_factory=list)
    utterance_ids: list[str] = Field(default_factory=list)


class DialogueEvalSummary(Strict):
    total_turns_evaluated: int = 0
    topics_created: int = 0
    action_exact_match: float = 0.0
    trigger_precision: float = 0.0
    trigger_recall: float = 0.0
    trigger_f1: float = 0.0
    trigger_tp: int = 0
    trigger_fp: int = 0
    trigger_fn: int = 0
    intent_exact_match_on_triggers: float = 0.0
    live_recall_at_3: float = 0.0
    latency_p50_ms: int = 0
    latency_p95_ms: int = 0


class DialogueEvalReport(Strict):
    version: Literal[1] = 1
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    workspace_name: str = ''
    session_id: str
    analyzer: str
    model: str = ''
    summary: DialogueEvalSummary
    topics: list[DialogueEvalTopic] = Field(default_factory=list)
    turns: list[DialogueTurnResult] = Field(default_factory=list)

    def mismatch_turn_indices(self) -> tuple[int, ...]:
        return tuple(row.turn_index for row in self.turns if row.is_mismatch)

    def to_topic_map(self, conversation) -> dict[int, TopicMeta]:
        """Build 1-based turn_index -> TopicMeta map representing the analyzer's predicted topics."""
        topic_by_turn: dict[str, TopicMeta] = {}
        for topic in self.topics:
            meta = TopicMeta(
                topic_id=topic.topic_id,
                label=topic.label,
                intents=tuple(topic.intents),
                waiting=False,
            )
            for tid in topic.utterance_ids:
                topic_by_turn[tid] = meta

        wait_ids = {row.turn_id for row in self.turns if row.predicted_action == TurnAction.WAIT.value}
        result: dict[int, TopicMeta] = {}
        last_meta = TopicMeta(topic_id='setup', label='挨拶・準備', intents=(), waiting=False)
        for idx, turn in enumerate(conversation.turns, 1):
            assigned = topic_by_turn.get(turn.id)
            if assigned is not None:
                last_meta = assigned
                result[idx] = TopicMeta(
                    topic_id=assigned.topic_id,
                    label=assigned.label,
                    intents=assigned.intents,
                    waiting=(turn.id in wait_ids),
                )
            else:
                result[idx] = TopicMeta(
                    topic_id=last_meta.topic_id,
                    label=last_meta.label,
                    intents=last_meta.intents,
                    waiting=(turn.id in wait_ids),
                )
        return result


def save_dialogue_report(path: Path, report: DialogueEvalReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2) + '\n', encoding='utf-8')


def load_dialogue_report(path: Path) -> DialogueEvalReport:
    return DialogueEvalReport.model_validate_json(path.read_bytes())


async def evaluate_dialogue_session(
    workspace_dir: Path,
    checkpoints_path: Path,
    *,
    analyzer_id: str = DEFAULT_ANALYZER,
    llm_config: LLMConfig | None = None,
    on_progress: Callable[[int, int, DialogueTurnResult, DialogueState], None] | None = None,
) -> DialogueEvalReport:
    ws = Workspace(workspace_dir)
    config = ws.config()
    settings = config.settings()
    index = ws.validate(ws.records(), config=config)
    catalog = index.catalog() if hasattr(index, 'catalog') else ()

    cp_doc = json.loads(checkpoints_path.read_text(encoding='utf-8'))
    session_id = cp_doc['session_id']
    cp_by_turn = {row['turn_id']: row for row in cp_doc['checkpoints']}

    conv = ConversationStore(ws.root).load(session_id)
    analyzer = build_analyzer(analyzer_id, llm_config)
    state = DialogueState()

    total_eval = sum(1 for t in conv.turns if t.id in cp_by_turn)
    results: list[DialogueTurnResult] = []
    latencies_ms: list[int] = []

    for idx_t, turn in enumerate(conv.turns, 1):
        utt = Utterance(Speaker(turn.speaker), idx_t - 1, idx_t, turn.text)
        rec = state.record(turn.id, utt)
        cp = cp_by_turn.get(turn.id)
        if cp is None:
            continue

        started = monotonic_ns()
        analysis = await analyzer.analyze(state, settings, catalog=catalog)
        elapsed_ms = (monotonic_ns() - started) // 1_000_000
        latencies_ms.append(elapsed_ms)
        topic = state.apply_analysis(analysis)

        exp_action = str(cp['expected_action'])
        exp_intents = list(cp.get('expected_intents') or ())
        pred_action = analysis.action.value
        pred_intents = list(analysis.intents)

        gold_records = cp.get('relevant_record_ids')
        recall_at_3: float | None = None
        ranked_ids: list[str] = []
        if gold_records:
            cutoff = state.cutoff_for_active_topic()
            if cutoff is not None and analysis.action != TurnAction.WAIT:
                ranked_accum: list[str] = []
                for intent_id in pred_intents:
                    try:
                        route = ROUTES.get(Intent(intent_id))
                    except ValueError:
                        route = None
                    if route and route.searchable:
                        _, ranked = index.route_sources(cutoff, route.fixed, route.searchable, settings.target_id)
                        ranked_accum.extend(s.document_id for s in ranked if s.document_id)
                ranked_ids = list(dict.fromkeys(ranked_accum))[:3]
                hits = len(set(gold_records) & set(ranked_ids))
                recall_at_3 = hits / len(gold_records)
            else:
                recall_at_3 = 0.0

        row = DialogueTurnResult(
            turn_index=idx_t,
            turn_id=turn.id,
            text=turn.text,
            backchannel=rec.backchannel,
            expected_action=exp_action,
            predicted_action=pred_action,
            action_match=(exp_action == pred_action),
            expected_trigger=(exp_action != 'wait'),
            predicted_trigger=(pred_action != 'wait'),
            expected_topic_group=str(cp.get('topic_group') or ''),
            expected_intents=exp_intents,
            predicted_intents=pred_intents,
            intent_match=(exp_intents == pred_intents) if exp_action != 'wait' else None,
            topic_id=topic.topic_id if topic is not None else '',
            topic_label=analysis.topic_label or (topic.label if topic is not None else ''),
            resolved_question=analysis.resolved_question,
            gold_record_ids=list(gold_records) if gold_records is not None else None,
            ranked_record_ids=ranked_ids,
            recall_at_3=recall_at_3,
            latency_ms=elapsed_ms,
            notes=str(cp.get('notes') or ''),
        )
        results.append(row)
        if on_progress is not None:
            on_progress(len(results), total_eval, row, state)

    tp = sum(1 for r in results if r.expected_trigger and r.predicted_trigger)
    fp = sum(1 for r in results if not r.expected_trigger and r.predicted_trigger)
    fn = sum(1 for r in results if r.expected_trigger and not r.predicted_trigger)
    trig_p = tp / (tp + fp) if (tp + fp) else 0.0
    trig_r = tp / (tp + fn) if (tp + fn) else 0.0
    trig_f1 = 2 * trig_p * trig_r / (trig_p + trig_r) if (trig_p + trig_r) else 0.0

    action_acc = mean(1.0 if r.action_match else 0.0 for r in results) if results else 0.0
    intent_scores = [1.0 if r.intent_match else 0.0 for r in results if r.intent_match is not None]
    intent_acc = mean(intent_scores) if intent_scores else 0.0
    recall_scores = [r.recall_at_3 for r in results if r.recall_at_3 is not None]
    live_recall = mean(recall_scores) if recall_scores else 0.0

    lat_sorted = sorted(latencies_ms)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))] if lat_sorted else 0

    topics = [
        DialogueEvalTopic(
            topic_id=t.topic_id,
            label=t.label,
            intents=list(t.intents),
            utterance_ids=list(t.utterance_ids),
        )
        for t in state.topics
    ]
    summary = DialogueEvalSummary(
        total_turns_evaluated=len(results),
        topics_created=len(topics),
        action_exact_match=round(action_acc, 4),
        trigger_precision=round(trig_p, 4),
        trigger_recall=round(trig_r, 4),
        trigger_f1=round(trig_f1, 4),
        trigger_tp=tp,
        trigger_fp=fp,
        trigger_fn=fn,
        intent_exact_match_on_triggers=round(intent_acc, 4),
        live_recall_at_3=round(live_recall, 4),
        latency_p50_ms=p50,
        latency_p95_ms=p95,
    )
    return DialogueEvalReport(
        workspace_name=config.name,
        session_id=session_id,
        analyzer=analyzer_id,
        model=llm_config.model if llm_config is not None else '',
        summary=summary,
        topics=topics,
        turns=results,
    )
