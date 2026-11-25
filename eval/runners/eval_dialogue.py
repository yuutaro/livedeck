"""CLI runner for mid-stage dialogue state analyzer evaluation (shares cheetsheet.dialogue_eval)."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import sys

from cheetsheet.dialogue import DEFAULT_ANALYZER, get_analyzer_spec, list_analyzers
from cheetsheet.dialogue_eval import evaluate_dialogue_session, save_dialogue_report
from cheetsheet.llm import LLMConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Evaluate mid-stage dialogue analyzer on live utterance streams.')
    parser.add_argument('--workspace', default='examples/workspaces/niihama-beverage')
    parser.add_argument('--checkpoints', default='examples/workspaces/niihama-beverage/dialogue_checkpoints.json')
    parser.add_argument('--analyzer', default=DEFAULT_ANALYZER, choices=[a.id for a in list_analyzers()])
    parser.add_argument('--base-url', default=os.getenv('LDC_LLM_BASE_URL', 'http://127.0.0.1:8000/v1'))
    parser.add_argument('--model', default=os.getenv('LDC_LLM_MODEL', 'nvidia/Qwen3.6-35B-A3B-NVFP4'))
    parser.add_argument('--api-key', default=os.getenv('OPENAI_API_KEY', ''))
    parser.add_argument('--disable-qwen-thinking', action='store_true', default=True)
    parser.add_argument('--save', type=Path, default=None, help='Save full JSON report to path.')
    args = parser.parse_args(argv)

    spec = get_analyzer_spec(args.analyzer)
    llm_config = None
    if spec.requires_llm:
        llm_config = LLMConfig(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            disable_qwen_thinking=args.disable_qwen_thinking,
        )

    report = asyncio.run(evaluate_dialogue_session(
        Path(args.workspace),
        Path(args.checkpoints),
        analyzer_id=args.analyzer,
        llm_config=llm_config,
    ))
    s = report.summary
    mismatches = [r for r in report.turns if r.is_mismatch]
    print(f'=== Dialogue Analyzer Evaluation: {report.analyzer} on {report.session_id} ===')
    print(f'Evaluated turns : {s.total_turns_evaluated} (topics created: {s.topics_created})')
    print(f'Action Exact    : {s.action_exact_match * 100:.1f}%')
    print(f'Trigger P/R/F1  : {s.trigger_precision * 100:.1f}% / {s.trigger_recall * 100:.1f}% / {s.trigger_f1 * 100:.1f}% '
          f'(TP={s.trigger_tp}, FP={s.trigger_fp}, FN={s.trigger_fn})')
    print(f'Intent Exact    : {s.intent_exact_match_on_triggers * 100:.1f}% (on trigger turns)')
    print(f'Live Recall@3   : {s.live_recall_at_3 * 100:.1f}%')
    print(f'Latency p50/p95 : {s.latency_p50_ms} ms / {s.latency_p95_ms} ms')
    if mismatches:
        print(f'\n--- Mismatches ({len(mismatches)}) ---')
        for m in mismatches:
            print(f'  [{m.turn_id}] exp={m.expected_action}/{m.expected_intents} '
                  f'pred={m.predicted_action}/{m.predicted_intents} '
                  f'recall={m.recall_at_3} | {m.text[:48]}')
    if args.save is not None:
        save_dialogue_report(args.save, report)
        print(f'\nSaved report to {args.save}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
