"""CLI runner for mid-stage dialogue state analyzer evaluation (shares cheetsheet.dialogue_eval)."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import sys

from cheetsheet.dialogue import DEFAULT_ANALYZER, get_analyzer_spec, list_analyzers
from cheetsheet.dialogue_eval import (
    evaluate_dialogue_session,
    load_dialogue_report,
    rescore_dialogue_report,
    save_dialogue_report,
)
from cheetsheet.dialogue_results import (
    default_dialogue_results_dir,
    format_dialogue_leaderboard_markdown,
    load_all_dialogue_scores,
    upsert_dialogue_score,
)
from cheetsheet.llm import LLMConfig
from cheetsheet.title_similarity import (
    DEFAULT_TITLE_SIMILARITY_EVALUATORS,
    list_title_similarity_evaluators,
    primary_title_similarity_score,
)


def _parse_title_evals(raw: str) -> tuple[str, ...]:
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() == 'none':
        return ()
    return tuple(part.strip() for part in cleaned.split(',') if part.strip())


def build_parser(repo_root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Evaluate mid-stage dialogue analyzers on live utterance streams.')
    parser.add_argument('--workspace', default='examples/workspaces/niihama-beverage')
    parser.add_argument('--checkpoints', default='examples/workspaces/niihama-beverage/dialogue_checkpoints.json')
    parser.add_argument(
        '--analyzer',
        nargs='+',
        default=[DEFAULT_ANALYZER],
        help='One or more analyzer IDs to evaluate (e.g. --analyzer llm_stateful_v1 heuristic_offline)',
    )
    parser.add_argument('--list-analyzers', action='store_true', help='List registered analyzers and exit.')
    parser.add_argument('--list-title-evals', action='store_true', help='List registered title similarity evaluators and exit.')
    parser.add_argument(
        '--title-eval',
        default=','.join(DEFAULT_TITLE_SIMILARITY_EVALUATORS),
        help='Comma-separated title similarity evaluator IDs, or "none" to skip.',
    )
    parser.add_argument('--base-url', default=os.getenv('LDC_LLM_BASE_URL', 'http://127.0.0.1:8000/v1'))
    parser.add_argument('--model', default=os.getenv('LDC_LLM_MODEL', 'nvidia/Qwen3.6-35B-A3B-NVFP4'))
    parser.add_argument('--api-key', default=os.getenv('OPENAI_API_KEY', ''))
    parser.add_argument('--disable-qwen-thinking', action='store_true', default=True)
    parser.add_argument('--save', type=Path, default=None, help='Save full JSON report to path (single analyzer) or directory.')
    parser.add_argument('--results-dir', type=Path, default=default_dialogue_results_dir(repo_root))
    parser.add_argument('--no-record-score', action='store_true', help='Skip writing lightweight score JSON under --results-dir.')
    parser.add_argument('--situation', default='', help='Optional interview situation tag (e.g. new_grad_sales).')
    parser.add_argument('--runner', default=None)
    parser.add_argument('--host', default=None)
    parser.add_argument('--import-report', type=Path, default=None,
                        help='Rescore an existing DialogueEvalReport JSON (topic/title metrics) and record to --results-dir.')
    parser.add_argument('--leaderboard', action='store_true', help='Print cross-session dialogue analyzer leaderboard Markdown.')
    parser.add_argument('--common-only', action='store_true', help='With --leaderboard, aggregate only common sessions.')
    return parser


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = build_parser(repo_root)
    args = parser.parse_args(argv)

    if args.list_analyzers or args.list_title_evals:
        if args.list_analyzers:
            for spec in list_analyzers():
                print(f'{spec.id}\t{spec.label} — {spec.description}')
        if args.list_title_evals:
            for spec in list_title_similarity_evaluators():
                print(f'{spec.id}\t[{spec.kind}] {spec.label} — {spec.description}')
        return 0

    title_evals = _parse_title_evals(args.title_eval)

    if args.import_report is not None:
        raw_report = load_dialogue_report(args.import_report)
        report = asyncio.run(rescore_dialogue_report(
            raw_report,
            title_evaluators=title_evals,
            repo_root=repo_root,
        ))
        ws_id = Path(args.workspace).name if args.workspace else report.workspace_name
        record, score_path = upsert_dialogue_score(
            report,
            args.results_dir,
            repo_root=repo_root,
            workspace_id=ws_id,
            situation=args.situation,
            runner=args.runner,
            host=args.host,
            updated_at=report.created_at,
        )
        print(f'Recorded dialogue score [{record.record_id}]: {score_path}', file=sys.stderr)
        if args.leaderboard:
            records = load_all_dialogue_scores(args.results_dir)
            print(format_dialogue_leaderboard_markdown(records, common_sessions_only=args.common_only), end='')
        return 0

    if args.leaderboard and '--analyzer' not in (argv or sys.argv[1:]):
        records = load_all_dialogue_scores(args.results_dir)
        print(format_dialogue_leaderboard_markdown(records, common_sessions_only=args.common_only), end='')
        return 0

    analyzer_ids = list(dict.fromkeys(args.analyzer))
    ws_path = Path(args.workspace)
    cp_path = Path(args.checkpoints)

    for aid in analyzer_ids:
        spec = get_analyzer_spec(aid)
        llm_config = None
        if spec.requires_llm:
            llm_config = LLMConfig(
                base_url=args.base_url,
                model=args.model,
                api_key=args.api_key,
                disable_qwen_thinking=args.disable_qwen_thinking,
            )
        report = asyncio.run(evaluate_dialogue_session(
            ws_path,
            cp_path,
            analyzer_id=aid,
            llm_config=llm_config,
            title_evaluators=title_evals,
            repo_root=repo_root,
        ))
        s = report.summary
        primary_title = primary_title_similarity_score(s.title_similarity)
        title_str = f'{primary_title[1] * 100:.1f}% ({primary_title[0]})' if primary_title else '—'
        mismatches = [r for r in report.turns if r.is_mismatch]
        print(f'=== Dialogue Analyzer Evaluation: {report.analyzer} on {report.session_id} ===')
        print(f'Evaluated turns : {s.total_turns_evaluated} (topics created: {s.topics_created} / expected: {s.expected_topics_count})')
        print(f'Action Exact    : {s.action_exact_match * 100:.1f}%')
        print(f'Trigger P/R/F1  : {s.trigger_precision * 100:.1f}% / {s.trigger_recall * 100:.1f}% / {s.trigger_f1 * 100:.1f}% '
              f'(TP={s.trigger_tp}, FP={s.trigger_fp}, FN={s.trigger_fn})')
        print(f'Intent Exact    : {s.intent_exact_match_on_triggers * 100:.1f}% (on trigger turns)')
        print(f'Live Recall@3   : {s.live_recall_at_3 * 100:.1f}%')
        print(f'Topic B-cubed   : {s.topic_bcubed_f1 * 100:.1f}% (P={s.topic_bcubed_precision * 100:.1f}%, R={s.topic_bcubed_recall * 100:.1f}%)')
        print(f'Topic Boundary  : {s.topic_boundary_f1 * 100:.1f}% (Leak={s.topic_leak_count})')
        print(f'Title Similarity: {title_str}')
        print(f'Latency p50/p95 : {s.latency_p50_ms} ms / {s.latency_p95_ms} ms')
        if mismatches:
            print(f'\n--- Mismatches ({len(mismatches)}) ---')
            for m in mismatches:
                leak_tag = ' [LEAK]' if m.topic_leaked else ''
                print(f'  [{m.turn_id}]{leak_tag} exp={m.expected_action}/{m.expected_intents} '
                      f'pred={m.predicted_action}/{m.predicted_intents} '
                      f'topic={m.topic_id}({m.topic_label}) | {m.text[:44]}')
        if args.save is not None:
            target = (args.save / f'{aid}.json') if (len(analyzer_ids) > 1 or args.save.is_dir()) else args.save
            save_dialogue_report(target, report)
            print(f'Saved report to {target}')
        if not args.no_record_score:
            record, score_path = upsert_dialogue_score(
                report,
                args.results_dir,
                repo_root=repo_root,
                workspace_id=ws_path.name,
                situation=args.situation,
                runner=args.runner,
                host=args.host,
            )
            print(f'Recorded dialogue score [{record.record_id}]: {score_path}', file=sys.stderr)

    if args.leaderboard:
        records = load_all_dialogue_scores(args.results_dir)
        print()
        print(format_dialogue_leaderboard_markdown(records, common_sessions_only=args.common_only), end='')
    return 0


if __name__ == '__main__':
    sys.exit(main())
