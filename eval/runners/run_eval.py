"""Unified headless evaluation CLI for retrieval, intent classification, and E2E suites."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

from cheetsheet.analyzers import DEFAULT_ANALYZER, get_analyzer_spec, list_analyzers
from cheetsheet.answer_results import (
    DEFAULT_ANSWER_RESULTS_DIR,
    format_answer_leaderboard_markdown,
    load_all_answer_scores,
    upsert_answer_score,
)
from cheetsheet.eval_engine import (
    check_gates,
    compare_reports,
    format_markdown,
    load_report,
    load_suite,
    run_suite,
    save_report,
)
from cheetsheet.llm import LLMConfig
from cheetsheet.responders import DEFAULT_RESPONDER, list_responders


def default_output_path(repo_root: Path, stage: str, suite_name: str, classifier: str | None,
                        responder: str | None, model: str | None) -> Path:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    clf = (classifier or 'none').replace('/', '_')
    rsp = f'-{responder}' if responder else ''
    tag = (model or 'offline').replace('/', '_').replace(':', '_')
    return repo_root / 'artifacts' / 'eval' / 'runs' / f'{stamp}-{suite_name}-{stage}-{clf}{rsp}-{tag}.json'


def build_parser(repo_root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, default=repo_root / 'eval/suites/default.json',
                        help='Suite JSON path (default: eval/suites/default.json)')
    parser.add_argument('--stage', choices=('retrieval', 'intent', 'answer', 'e2e'),
                        help='Evaluation layer to execute')
    parser.add_argument('--analyzer', default=DEFAULT_ANALYZER,
                        help=f'Mid-stage analyzer ID (default: {DEFAULT_ANALYZER})')
    parser.add_argument('--responder', default=DEFAULT_RESPONDER,
                        help=f'Answer responder strategy ID for e2e (default: {DEFAULT_RESPONDER})')
    parser.add_argument('--list-analyzers', action='store_true',
                        help='List registered mid-stage analyzers and exit')
    parser.add_argument('--list-responders', action='store_true',
                        help='List registered answer responders and exit')
    parser.add_argument('--group', action='append', dest='groups',
                        help='Filter to specific workspace/dataset group ID (repeatable)')
    parser.add_argument('--base-url', help='OpenAI-compatible API base URL (required for LLM stages)')
    parser.add_argument('--model', help='Model ID (required for LLM stages)')
    parser.add_argument('--disable-qwen-thinking', action='store_true')
    parser.add_argument('--no-avoid-repetition', action='store_true',
                        help='Disable injecting prior spoken_points into the e2e answer prompt')
    parser.add_argument('--temperature', type=float)
    parser.add_argument('--concurrency', type=int, default=4,
                        help='Max concurrent LLM requests for intent/e2e (default: 4)')
    parser.add_argument('--output', type=Path, help='Output RunReport JSON path')
    parser.add_argument('--no-save', action='store_true', help='Do not persist RunReport JSON')
    parser.add_argument('--results-dir', type=Path, default=repo_root / DEFAULT_ANSWER_RESULTS_DIR,
                        help='Git-tracked lightweight Stage 4 score directory (default: eval/results/answer)')
    parser.add_argument('--no-record-score', action='store_true',
                        help='Do not write lightweight score JSON to --results-dir for answer/e2e stages')
    parser.add_argument('--import-report', type=Path,
                        help='Import an existing answer/e2e RunReport JSON into --results-dir and exit')
    parser.add_argument('--leaderboard', action='store_true',
                        help='Print Stage 4 cross-run Markdown leaderboard from --results-dir')
    parser.add_argument('--runner', default='', help='Runner label stored in lightweight score JSON')
    parser.add_argument('--compare', type=Path, help='Baseline RunReport JSON to diff against')
    parser.add_argument('--markdown', type=Path, help='Write Markdown summary report to this path')
    parser.add_argument('--json-summary', action='store_true', help='Print JSON summary instead of Markdown to stdout')
    parser.add_argument('--gate', action='store_true',
                        help='Enforce gate thresholds defined in suite.gates[stage]')
    parser.add_argument('--quiet', action='store_true', help='Suppress per-case progress output on stderr')
    return parser


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = build_parser(repo_root)
    args = parser.parse_args(argv)

    if args.list_analyzers or args.list_responders:
        if args.list_analyzers:
            for spec in list_analyzers():
                llm_tag = 'LLM' if spec.requires_llm else 'offline'
                print(f'{spec.id}\t[{llm_tag}]\t{spec.label} — {spec.description}')
        if args.list_responders:
            for spec in list_responders():
                print(f'{spec.id}\t[{spec.format_id}]\t{spec.label} — {spec.description}')
        return 0

    if args.import_report is not None:
        imported = load_report(args.import_report)
        rec, score_path = upsert_answer_score(imported, args.results_dir, runner=args.runner)
        print(f'Recorded Stage 4 score [{rec.record_id}]: {score_path}', file=sys.stderr)
        if args.leaderboard:
            print(format_answer_leaderboard_markdown(load_all_answer_scores(args.results_dir)), end='')
        return 0

    if args.leaderboard and not args.stage:
        print(format_answer_leaderboard_markdown(load_all_answer_scores(args.results_dir)), end='')
        return 0

    if not args.stage:
        parser.error('--stage is required unless --list-analyzers / --list-responders / --import-report / --leaderboard is passed')

    llm_config: LLMConfig | None = None
    needs_llm = args.stage in ('answer', 'e2e')
    if args.stage == 'intent':
        try:
            needs_llm = get_analyzer_spec(args.analyzer).requires_llm
        except ValueError as exc:
            parser.exit(2, f'{exc}\n')

    if needs_llm:
        if not args.base_url or not args.model:
            parser.error(f'--stage {args.stage} with analyzer {args.analyzer} requires --base-url and --model')
        llm_config = LLMConfig(
            args.base_url,
            args.model,
            api_key=os.getenv('OPENAI_API_KEY', ''),
            disable_qwen_thinking=args.disable_qwen_thinking,
            temperature=args.temperature,
        )
    elif args.base_url and args.model:
        llm_config = LLMConfig(
            args.base_url,
            args.model,
            api_key=os.getenv('OPENAI_API_KEY', ''),
            disable_qwen_thinking=args.disable_qwen_thinking,
            temperature=args.temperature,
        )

    suite_path = args.suite if args.suite.is_absolute() else (repo_root / args.suite)
    groups = set(args.groups) if args.groups else None

    def on_progress(done: int, total: int, result) -> None:
        if args.quiet:
            return
        status = 'ERR' if result.error else ('NG' if result.intent_exact is False else 'OK')
        print(f'[{done}/{total}] {status} {result.case_id}', file=sys.stderr)

    try:
        suite = load_suite(suite_path)
        report = asyncio.run(run_suite(
            suite_path,
            stage=args.stage,
            repo_root=repo_root,
            llm_config=llm_config,
            groups=groups,
            concurrency=args.concurrency,
            analyzer_name=args.analyzer,
            responder_name=args.responder,
            avoid_repetition=not args.no_avoid_repetition,
            on_progress=on_progress,
        ))
    except (ValueError, OSError) as exc:
        parser.exit(2, f'{exc}\n')

    saved_path: Path | None = None
    if not args.no_save:
        out_path = args.output or default_output_path(
            repo_root, args.stage, suite.name, report.classifier, report.responder,
            llm_config.model if llm_config else None,
        )
        saved_path = save_report(report, out_path)

    if not args.no_record_score and args.stage in ('answer', 'e2e'):
        rec, score_path = upsert_answer_score(report, args.results_dir, runner=args.runner)
        if not args.quiet:
            print(f'Recorded Stage 4 score [{rec.record_id}]: {score_path}', file=sys.stderr)

    diff = None
    if args.compare:
        diff = compare_reports(load_report(args.compare), report)

    gate_failures: list[str] | None = None
    if args.gate:
        thresholds = suite.gates.get(args.stage, {})
        gate_failures = check_gates(report, thresholds)

    markdown = format_markdown(report, diff=diff, gate_failures=gate_failures)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(markdown, encoding='utf-8')

    if args.json_summary:
        payload = {
            'run_id': report.id,
            'stage': report.stage,
            'suite': report.suite,
            'output_path': str(saved_path) if saved_path else None,
            'summary': report.summary.model_dump(mode='json'),
            'gate_failures': gate_failures,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(markdown)
        if saved_path:
            print(f'Saved report: {saved_path}', file=sys.stderr)
        if args.leaderboard:
            print(format_answer_leaderboard_markdown(load_all_answer_scores(args.results_dir)), end='')

    if gate_failures:
        return 1
    return 1 if (not args.gate and report.summary.failed > 0) else 0


if __name__ == '__main__':
    raise SystemExit(main())
