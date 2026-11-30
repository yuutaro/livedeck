"""Headless CLI runner for independent Stage 1.5 TranscriptRefiner evaluation.

Example:
  PYTHONPATH=.:src .venv/bin/python eval/runners/eval_refiner.py \
    --stt-report artifacts/eval/stt/bench-qwen3_1.7b-soft_pause.json \
    --workspace examples/workspaces/niihama-beverage \
    --refiner passthrough merge_bubbles_v1 llm_refiner_v1 \
    --llm-url http://localhost:8000/v1 --llm-model Qwen/Qwen3-30B-A3B-Instruct-2507
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from cheetsheet.llm import LLMConfig  # noqa: E402
from cheetsheet.refiner_eval import (  # noqa: E402
    evaluate_refiner_on_stt_report, load_stt_report, save_refiner_report,
)
from cheetsheet.refiner_results import (  # noqa: E402
    default_results_dir, load_refiner_score_records, record_from_report,
    render_refiner_leaderboard_markdown, save_refiner_score_record,
)
from cheetsheet.refiners import DEFAULT_REFINER, get_refiner_spec, list_refiners  # noqa: E402


async def _run_all(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir) if args.results_dir else default_results_dir(REPO_ROOT)

    if args.leaderboard and not args.stt_report:
        records = load_refiner_score_records(results_dir)
        print(render_refiner_leaderboard_markdown(records))
        return 0

    if not args.stt_report:
        print('Error: --stt-report is required unless --leaderboard is specified.', file=sys.stderr)
        return 2

    stt_report = load_stt_report(Path(args.stt_report))
    ws_dir = Path(args.workspace) if args.workspace else None
    if ws_dir is None and stt_report.workspace_name:
        cand = REPO_ROOT / 'examples' / 'workspaces' / stt_report.workspace_name
        if cand.is_dir():
            ws_dir = cand

    llm_url = args.llm_url or os.environ.get('CHEETSHEET_LLM_URL', '')
    llm_model = args.llm_model or os.environ.get('CHEETSHEET_LLM_MODEL', '')
    llm_key = args.llm_api_key or os.environ.get('CHEETSHEET_LLM_API_KEY', '')
    llm_cfg = (
        LLMConfig(llm_url, llm_model, llm_key, disable_qwen_thinking=not args.enable_thinking)
        if llm_url and llm_model
        else None
    )

    refiner_ids = args.refiner or [DEFAULT_REFINER]
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / 'artifacts' / 'eval' / 'refiner')

    for rid in refiner_ids:
        spec = get_refiner_spec(rid)
        if spec.requires_llm and llm_cfg is None:
            print(f'[SKIP] {rid}: requires --llm-url and --llm-model (or CHEETSHEET_LLM_URL / CHEETSHEET_LLM_MODEL).')
            continue
        print(f'==> Evaluating refiner: {rid} ...', flush=True)
        report = await evaluate_refiner_on_stt_report(
            stt_report,
            refiner_id=rid,
            llm_config=llm_cfg,
            workspace_dir=ws_dir,
        )
        out_path = save_refiner_report(report, out_dir / f'bench-{rid}.json')
        s = report.summary
        print(
            f'    CER: {s.raw_cer:.2%} -> {s.refined_cer:.2%} ({s.cer_delta:+.2%}) | '
            f'ProperNoun: {s.raw_proper_noun_recall:.1%} -> {s.refined_proper_noun_recall:.1%} | '
            f'Frag: {s.raw_fragmentation:.2f} -> {s.refined_fragmentation:.2f} | '
            f'BoundaryF1: {s.boundary_f1:.1%} | OverMerge: {s.over_merge_count} | '
            f'FabWarn: {s.fabrication_warning_count} | p50/p95: {s.latency_p50_ms:.0f}/{s.latency_p95_ms:.0f} ms'
        )
        print(f'    Saved detail report: {out_path}')
        if not args.no_save_score:
            rec = record_from_report(report, repo_root=REPO_ROOT)
            rec_path = save_refiner_score_record(rec, results_dir)
            print(f'    Saved score record:  {rec_path}')

    print()
    print(render_refiner_leaderboard_markdown(load_refiner_score_records(results_dir)))
    return 0


def main() -> int:
    available = [s.id for s in list_refiners()]
    parser = argparse.ArgumentParser(description='Stage 1.5 TranscriptRefiner benchmark runner')
    parser.add_argument('--stt-report', default='', help='Path to saved STTEvalReport JSON (e.g. bench-qwen3_1.7b-soft_pause.json)')
    parser.add_argument('--workspace', default='', help='Workspace directory for glossary/aliases')
    parser.add_argument('--refiner', nargs='+', choices=available, help='Refiner IDs to evaluate')
    parser.add_argument('--llm-url', default='', help='OpenAI-compatible base URL for LLM refiners')
    parser.add_argument('--llm-model', default='', help='LLM model ID for LLM refiners')
    parser.add_argument('--llm-api-key', default='', help='Optional API key')
    parser.add_argument('--enable-thinking', action='store_true', help='Enable Qwen thinking mode')
    parser.add_argument('--out-dir', default='', help='Directory to write detailed RefinerEvalReport JSONs')
    parser.add_argument('--results-dir', default='', help='Directory to save lightweight leaderboard records')
    parser.add_argument('--no-save-score', action='store_true', help='Do not write to eval/results/refiner/')
    parser.add_argument('--leaderboard', action='store_true', help='Print current leaderboard from eval/results/refiner/')
    args = parser.parse_args()
    return asyncio.run(_run_all(args))


if __name__ == '__main__':
    raise SystemExit(main())
