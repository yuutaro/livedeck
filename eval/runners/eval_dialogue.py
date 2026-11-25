"""Evaluate mid-stage dialogue state analyzer on live-style utterance streams."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from statistics import mean
import sys
from time import monotonic_ns

from cheetsheet.conversations import ConversationStore
from cheetsheet.core import Speaker, Utterance
from cheetsheet.dialogue import (
    DEFAULT_ANALYZER,
    DialogueState,
    TurnAction,
    build_analyzer,
    get_analyzer_spec,
    list_analyzers,
)
from cheetsheet.intent import ROUTES, Intent
from cheetsheet.llm import LLMConfig
from cheetsheet.workspace import Workspace


async def evaluate_live_session(
    workspace_dir: Path,
    checkpoints_path: Path,
    *,
    analyzer_id: str,
    llm_config: LLMConfig | None = None,
) -> dict:
    ws = Workspace(workspace_dir)
    config = ws.config()
    settings = config.settings()
    index = ws.validate(ws.records(), config=config)

    cp_doc = json.loads(checkpoints_path.read_text(encoding='utf-8'))
    session_id = cp_doc['session_id']
    cp_by_turn = {row['turn_id']: row for row in cp_doc['checkpoints']}

    conv = ConversationStore(ws.root).load(session_id)
    analyzer = build_analyzer(analyzer_id, llm_config)
    state = DialogueState()

    results = []
    latencies_ms: list[int] = []
    for idx_t, turn in enumerate(conv.turns, 1):
        utt = Utterance(Speaker(turn.speaker), idx_t - 1, idx_t, turn.text)
        rec = state.record(turn.id, utt)
        cp = cp_by_turn.get(turn.id)
        if cp is None:
            continue

        started = monotonic_ns()
        analysis = await analyzer.analyze(state, settings)
        elapsed_ms = (monotonic_ns() - started) // 1_000_000
        latencies_ms.append(elapsed_ms)
        state.apply_analysis(analysis)

        exp_action = cp['expected_action']
        exp_intents = list(cp['expected_intents'])
        pred_action = analysis.action.value
        pred_intents = list(analysis.intents)

        # Evaluate retrieval on active TopicSegment when expected to retrieve records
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

        results.append({
            'turn_id': turn.id,
            'text': turn.text,
            'backchannel': rec.backchannel,
            'expected_action': exp_action,
            'predicted_action': pred_action,
            'action_match': exp_action == pred_action,
            'expected_trigger': exp_action != 'wait',
            'predicted_trigger': pred_action != 'wait',
            'expected_intents': exp_intents,
            'predicted_intents': pred_intents,
            'intent_match': (exp_intents == pred_intents) if exp_action != 'wait' else None,
            'topic_label': analysis.topic_label,
            'resolved_question': analysis.resolved_question,
            'gold_record_ids': gold_records,
            'ranked_record_ids': ranked_ids,
            'recall_at_3': recall_at_3,
            'latency_ms': elapsed_ms,
            'notes': cp.get('notes', ''),
        })

    tp = sum(1 for r in results if r['expected_trigger'] and r['predicted_trigger'])
    fp = sum(1 for r in results if not r['expected_trigger'] and r['predicted_trigger'])
    fn = sum(1 for r in results if r['expected_trigger'] and not r['predicted_trigger'])
    trig_p = tp / (tp + fp) if (tp + fp) else 0.0
    trig_r = tp / (tp + fn) if (tp + fn) else 0.0
    trig_f1 = 2 * trig_p * trig_r / (trig_p + trig_r) if (trig_p + trig_r) else 0.0

    action_acc = mean(1.0 if r['action_match'] else 0.0 for r in results) if results else 0.0
    intent_scores = [1.0 if r['intent_match'] else 0.0 for r in results if r['intent_match'] is not None]
    intent_acc = mean(intent_scores) if intent_scores else 0.0
    recall_scores = [r['recall_at_3'] for r in results if r['recall_at_3'] is not None]
    live_recall = mean(recall_scores) if recall_scores else 0.0

    lat_sorted = sorted(latencies_ms)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))] if lat_sorted else 0

    return {
        'session_id': session_id,
        'analyzer': analyzer_id,
        'total_turns_evaluated': len(results),
        'topics_created': len(state.topics),
        'summary': {
            'action_exact_match': round(action_acc, 4),
            'trigger_precision': round(trig_p, 4),
            'trigger_recall': round(trig_r, 4),
            'trigger_f1': round(trig_f1, 4),
            'trigger_tp': tp,
            'trigger_fp': fp,
            'trigger_fn': fn,
            'intent_exact_match_on_triggers': round(intent_acc, 4),
            'live_recall_at_3': round(live_recall, 4),
            'latency_p50_ms': p50,
            'latency_p95_ms': p95,
        },
        'mismatches': [
            r for r in results
            if (not r['action_match']) or (r['intent_match'] is False) or (r['recall_at_3'] is not None and r['recall_at_3'] < 1.0)
        ],
        'results': results,
    }


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=repo_root / 'examples/workspaces/niihama-beverage')
    parser.add_argument('--checkpoints', type=Path,
                        default=repo_root / 'examples/workspaces/niihama-beverage/dialogue_checkpoints.json')
    parser.add_argument('--analyzer', default='heuristic_offline',
                        help=f'Analyzer ID (default: heuristic_offline; LLM default: {DEFAULT_ANALYZER})')
    parser.add_argument('--list-analyzers', action='store_true')
    parser.add_argument('--base-url')
    parser.add_argument('--model')
    parser.add_argument('--disable-qwen-thinking', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)

    if args.list_analyzers:
        for spec in list_analyzers():
            tag = 'LLM' if spec.requires_llm else 'offline'
            print(f'{spec.id}\t[{tag}]\t{spec.label} — {spec.description}')
        return 0

    spec = get_analyzer_spec(args.analyzer)
    llm_config: LLMConfig | None = None
    if spec.requires_llm:
        if not args.base_url or not args.model:
            parser.error(f'--analyzer {args.analyzer} requires --base-url and --model')
        llm_config = LLMConfig(
            args.base_url,
            args.model,
            api_key=os.getenv('OPENAI_API_KEY', ''),
            disable_qwen_thinking=args.disable_qwen_thinking,
        )

    report = asyncio.run(evaluate_live_session(
        args.workspace,
        args.checkpoints,
        analyzer_id=args.analyzer,
        llm_config=llm_config,
    ))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    s = report['summary']
    print(f"# Dialogue State Eval ({report['session_id']} · {report['analyzer']})")
    print(f"- Evaluated turns: {report['total_turns_evaluated']} · Topics created: {report['topics_created']}")
    print(f"- Action Exact Match: {s['action_exact_match']:.1%}")
    print(f"- Trigger P / R / F1: {s['trigger_precision']:.1%} / {s['trigger_recall']:.1%} / {s['trigger_f1']:.1%} "
          f"(TP={s['trigger_tp']}, FP={s['trigger_fp']}, FN={s['trigger_fn']})")
    print(f"- Intent Exact (on trigger turns): {s['intent_exact_match_on_triggers']:.1%}")
    print(f"- Live Retrieval Recall@3: {s['live_recall_at_3']:.1%}")
    print(f"- Latency p50 / p95: {s['latency_p50_ms']} ms / {s['latency_p95_ms']} ms")
    if report['mismatches']:
        print(f"\n## Mismatches ({len(report['mismatches'])})")
        for m in report['mismatches']:
            print(f"- {m['turn_id']}: action={m['predicted_action']} (exp {m['expected_action']}), "
                  f"intents={m['predicted_intents']} (exp {m['expected_intents']}), "
                  f"recall@3={m['recall_at_3']} | {m['text'][:42]}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
