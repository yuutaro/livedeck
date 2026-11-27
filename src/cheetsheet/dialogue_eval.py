"""Shared mid-stage dialogue analyzer evaluation engine (used by both CLI and developer GUI)."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean
from time import monotonic_ns
from typing import Literal

from pydantic import Field

from .analyzers import invoke_analyzer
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
from .title_similarity import (
    DEFAULT_TITLE_SIMILARITY_EVALUATORS,
    TitlePair,
    TitleSimilarityEvaluation,
    run_title_similarity_evaluators,
)
from .transcript_topics import TopicMeta, _TOPIC_GROUP_LABELS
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
    expected_topic_label: str = ''
    expected_intents: list[str] = Field(default_factory=list)
    predicted_intents: list[str] = Field(default_factory=list)
    intent_match: bool | None = None
    topic_id: str = ''
    topic_label: str = ''
    topic_leaked: bool = False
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
            or self.topic_leaked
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
    expected_topics_count: int = 0
    action_exact_match: float = 0.0
    trigger_precision: float = 0.0
    trigger_recall: float = 0.0
    trigger_f1: float = 0.0
    trigger_tp: int = 0
    trigger_fp: int = 0
    trigger_fn: int = 0
    intent_exact_match_on_triggers: float = 0.0
    live_recall_at_3: float = 0.0
    topic_bcubed_precision: float = 0.0
    topic_bcubed_recall: float = 0.0
    topic_bcubed_f1: float = 0.0
    topic_boundary_precision: float = 0.0
    topic_boundary_recall: float = 0.0
    topic_boundary_f1: float = 0.0
    topic_leak_count: int = 0
    title_similarity: dict[str, float] = Field(default_factory=dict)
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
    title_evaluations: dict[str, TitleSimilarityEvaluation] = Field(default_factory=dict)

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
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(report.model_dump_json(indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def load_dialogue_report(path: Path) -> DialogueEvalReport:
    return DialogueEvalReport.model_validate_json(path.read_bytes())


def _is_answer_trigger(action: str, intents: Sequence[str]) -> bool:
    """Return True when a turn should trigger answer generation (non-wait with a non-no_action intent)."""
    return action != TurnAction.WAIT.value and any(i != 'no_action' for i in intents)


def _resolve_expected_topic_labels(cp_doc: dict) -> dict[str, str]:
    labels = dict(_TOPIC_GROUP_LABELS)
    raw = cp_doc.get('topic_labels')
    if isinstance(raw, dict):
        for k, v in raw.items():
            ks, vs = str(k).strip(), str(v).strip()
            if ks and vs:
                labels[ks] = vs
    return labels


def compute_topic_segmentation_metrics(
    turns: Sequence[DialogueTurnResult],
    topics: Sequence[DialogueEvalTopic],
) -> tuple[dict[str, float | int], set[str]]:
    """Compute B-cubed clustering F1, topic boundary F1, and wait-turn leak detection.

    Returns (metrics_dict, leaked_turn_ids).
    """
    final_topic_by_turn: dict[str, str] = {}
    for topic in topics:
        for tid in topic.utterance_ids:
            final_topic_by_turn[tid] = topic.topic_id

    labeled = [r for r in turns if r.expected_topic_group]
    if not labeled:
        return (
            {
                'expected_topics_count': 0,
                'topic_bcubed_precision': 0.0,
                'topic_bcubed_recall': 0.0,
                'topic_bcubed_f1': 0.0,
                'topic_boundary_precision': 0.0,
                'topic_boundary_recall': 0.0,
                'topic_boundary_f1': 0.0,
                'topic_leak_count': 0,
            },
            set(),
        )

    gold_groups: dict[str, set[str]] = defaultdict(set)
    pred_groups: dict[str, set[str]] = defaultdict(set)
    assigned_pred: list[str] = []

    last_pred = 'setup'
    for r in labeled:
        pid = final_topic_by_turn.get(r.turn_id)
        if pid is None:
            pid = r.topic_id or last_pred
        else:
            last_pred = pid
        assigned_pred.append(pid)
        gold_groups[r.expected_topic_group].add(r.turn_id)
        pred_groups[pid].add(r.turn_id)

    prec_sum = 0.0
    rec_sum = 0.0
    for r, pid in zip(labeled, assigned_pred):
        gset = gold_groups[r.expected_topic_group]
        pset = pred_groups[pid]
        inter = len(gset & pset)
        prec_sum += inter / len(pset)
        rec_sum += inter / len(gset)
    n = len(labeled)
    bc_p = prec_sum / n
    bc_r = rec_sum / n
    bc_f1 = (2.0 * bc_p * bc_r / (bc_p + bc_r)) if (bc_p + bc_r) else 0.0

    # Topic boundary F1 across sequential evaluated turns
    gold_bounds = {
        i for i in range(1, n)
        if labeled[i].expected_topic_group != labeled[i - 1].expected_topic_group
    }
    pred_bounds = {
        i for i in range(1, n)
        if assigned_pred[i] != assigned_pred[i - 1]
    }
    b_hits = len(gold_bounds & pred_bounds)
    b_p = (b_hits / len(pred_bounds)) if pred_bounds else (1.0 if not gold_bounds else 0.0)
    b_r = (b_hits / len(gold_bounds)) if gold_bounds else (1.0 if not pred_bounds else 0.0)
    b_f1 = (2.0 * b_p * b_r / (b_p + b_r)) if (b_p + b_r) else 0.0

    # Detect topic leaks: a non-trigger turn (wait or no_action) belonging to the previous topic_group
    # that got absorbed into the following topic_group's predicted topic_id.
    leaked_ids: set[str] = set()
    for i in range(1, n - 1):
        cur = labeled[i]
        prev_r = labeled[i - 1]
        next_r = labeled[i + 1]
        if (
            not cur.expected_trigger
            and cur.expected_topic_group == prev_r.expected_topic_group
            and next_r.expected_topic_group != cur.expected_topic_group
            and assigned_pred[i] != assigned_pred[i - 1]
            and assigned_pred[i] == assigned_pred[i + 1]
        ):
            leaked_ids.add(cur.turn_id)

    return (
        {
            'expected_topics_count': len(gold_groups),
            'topic_bcubed_precision': round(bc_p, 4),
            'topic_bcubed_recall': round(bc_r, 4),
            'topic_bcubed_f1': round(bc_f1, 4),
            'topic_boundary_precision': round(b_p, 4),
            'topic_boundary_recall': round(b_r, 4),
            'topic_boundary_f1': round(b_f1, 4),
            'topic_leak_count': len(leaked_ids),
        },
        leaked_ids,
    )


def build_title_pairs(
    turns: Sequence[DialogueTurnResult],
    topics: Sequence[DialogueEvalTopic],
    expected_labels: dict[str, str],
) -> list[TitlePair]:
    """Align each ground-truth topic_group to its dominant predicted topic for title similarity scoring."""
    topic_by_id = {t.topic_id: t for t in topics}
    final_topic_by_turn: dict[str, str] = {}
    for t in topics:
        for tid in t.utterance_ids:
            final_topic_by_turn[tid] = t.topic_id

    group_order: list[str] = []
    group_pred_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for r in turns:
        grp = r.expected_topic_group
        if not grp or grp == 'setup':
            continue
        if grp not in group_pred_counts:
            group_order.append(grp)
        pid = final_topic_by_turn.get(r.turn_id) or r.topic_id
        if pid:
            group_pred_counts[grp][pid] += 1

    pairs: list[TitlePair] = []
    for grp in group_order:
        exp_title = expected_labels.get(grp, grp)
        counts = group_pred_counts[grp]
        if counts:
            best_pid, _ = counts.most_common(1)[0]
            pred_topic = topic_by_id.get(best_pid)
            pred_title = pred_topic.label if pred_topic is not None else ''
        else:
            best_pid = ''
            pred_title = ''
        pairs.append(TitlePair(
            topic_group=grp,
            expected_title=exp_title,
            predicted_topic_id=best_pid,
            predicted_title=pred_title,
        ))
    return pairs


async def rescore_dialogue_report(
    report: DialogueEvalReport,
    *,
    expected_labels: dict[str, str] | None = None,
    title_evaluators: Sequence[str] = DEFAULT_TITLE_SIMILARITY_EVALUATORS,
    repo_root: Path | None = None,
    title_eval_options: dict[str, dict[str, object]] | None = None,
) -> DialogueEvalReport:
    """Recompute topic segmentation metrics and title similarity evaluations on an existing report."""
    labels = dict(_TOPIC_GROUP_LABELS)
    if expected_labels:
        labels.update(expected_labels)

    final_topic_by_turn: dict[str, DialogueEvalTopic] = {}
    for topic in report.topics:
        for tid in topic.utterance_ids:
            final_topic_by_turn[tid] = topic

    seg_metrics, leaked_ids = compute_topic_segmentation_metrics(report.turns, report.topics)
    updated_turns: list[DialogueTurnResult] = []
    for r in report.turns:
        assigned = final_topic_by_turn.get(r.turn_id)
        updated_turns.append(r.model_copy(update={
            'expected_topic_label': r.expected_topic_label or labels.get(r.expected_topic_group, r.expected_topic_group),
            'topic_id': assigned.topic_id if assigned is not None else r.topic_id,
            'topic_label': assigned.label if assigned is not None else r.topic_label,
            'topic_leaked': r.turn_id in leaked_ids,
        }))

    pairs = build_title_pairs(updated_turns, report.topics, labels)
    title_evals = await run_title_similarity_evaluators(
        title_evaluators,
        pairs,
        repo_root=repo_root,
        options_by_id=title_eval_options,
    )
    title_sim_summary = {
        eid: ev.mean_score
        for eid, ev in title_evals.items()
        if ev.mean_score is not None
    }
    updated_summary = report.summary.model_copy(update={
        **seg_metrics,
        'title_similarity': title_sim_summary,
    })
    return report.model_copy(update={
        'summary': updated_summary,
        'turns': updated_turns,
        'title_evaluations': title_evals,
    })


async def evaluate_dialogue_session(
    workspace_dir: Path,
    checkpoints_path: Path,
    *,
    analyzer_id: str = DEFAULT_ANALYZER,
    llm_config: LLMConfig | None = None,
    title_evaluators: Sequence[str] = DEFAULT_TITLE_SIMILARITY_EVALUATORS,
    repo_root: Path | None = None,
    title_eval_options: dict[str, dict[str, object]] | None = None,
    on_progress: Callable[[int, int, DialogueTurnResult, DialogueState], None] | None = None,
) -> DialogueEvalReport:
    ws = Workspace(workspace_dir)
    config = ws.config()
    settings = config.settings()
    records = ws.records()
    index = ws.validate(records, config=config)
    catalog = index.catalog() if hasattr(index, 'catalog') else ()
    glossary = index.glossary_hints() if hasattr(index, 'glossary_hints') else ()

    cp_doc = json.loads(checkpoints_path.read_text(encoding='utf-8'))
    session_id = cp_doc['session_id']
    cp_by_turn = {row['turn_id']: row for row in cp_doc['checkpoints']}
    expected_labels = _resolve_expected_topic_labels(cp_doc)

    conv = ConversationStore(ws.root).load(session_id)
    analyzer = build_analyzer(analyzer_id, llm_config)
    products = index.product_readings()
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
        analysis = await invoke_analyzer(analyzer, state, settings, catalog=catalog, glossary=glossary, products=products)
        elapsed_ms = (monotonic_ns() - started) // 1_000_000
        latencies_ms.append(elapsed_ms)
        topic = state.apply_analysis(analysis)

        exp_action = str(cp['expected_action'])
        exp_intents = list(cp.get('expected_intents') or ())
        exp_group = str(cp.get('topic_group') or '')
        pred_action = analysis.action.value
        pred_intents = list(analysis.intents)

        gold_records = cp.get('relevant_record_ids')
        recall_at_3: float | None = None
        ranked_ids: list[str] = []
        if gold_records:
            cutoff = state.cutoff_for_active_topic()
            if cutoff is not None and _is_answer_trigger(pred_action, pred_intents):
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
            expected_trigger=_is_answer_trigger(exp_action, exp_intents),
            predicted_trigger=_is_answer_trigger(pred_action, pred_intents),
            expected_topic_group=exp_group,
            expected_topic_label=expected_labels.get(exp_group, exp_group),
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
    base_report = DialogueEvalReport(
        workspace_name=workspace_dir.name,
        session_id=session_id,
        analyzer=analyzer_id,
        model=llm_config.model if llm_config is not None else '',
        summary=DialogueEvalSummary(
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
        ),
        topics=topics,
        turns=results,
    )
    return await rescore_dialogue_report(
        base_report,
        expected_labels=expected_labels,
        title_evaluators=title_evaluators,
        repo_root=repo_root,
        title_eval_options=title_eval_options,
    )
